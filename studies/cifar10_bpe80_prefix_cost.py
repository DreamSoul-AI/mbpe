"""Measure fitted BPE-80 rank prefixes under the discrete-flow budget."""

import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_discrete_fm_budget as flow
from cifar10_bpe_fit_exposure import encode, guard, table
from cifar10_fm_compute import CompleteBudget, convolution_terms
from cifar10_fm_cost_ledger import FROZEN, batches, read, sha


PARENT = Path('tmp/2026-12-02-cifar-bpe-fit80/verified')
RULES = (0,256,512,1024)
TARGET = 2**38


def prefix_document(original, count):
    model = original['model']
    words = {token for token in model['vocab'] if len(token)==1}
    if words!={chr(256+i) for i in range(256)} or model['type']!='BPE':
        raise ValueError('Unexpected frozen BPE alphabet')
    merges = model['merges'][:count]
    for left,right in merges:
        if left not in words or right not in words or left+right in words:
            raise ValueError('Non-closed or repeated BPE merge')
        words.add(left+right)
    if len(merges)!=count:
        raise ValueError('Too few frozen rules')
    vocab = {token:index for token,index in model['vocab'].items() if token in words}
    if len(vocab)!=256+count or set(vocab.values())!=set(range(256+count)):
        raise ValueError('Rank prefix does not preserve contiguous native IDs')
    doc = deepcopy(original)
    doc['model'].update(vocab=vocab,merges=merges)
    return doc


def prefix_rows(original, count, fit, path):
    doc = prefix_document(original,count)
    with path.open('x',encoding='utf-8') as handle:
        json.dump(doc,handle,ensure_ascii=False)
    return encode(table(path),fit)


def bill(model, width):
    layers = (model.input,model.body,model.head)
    shapes = [([2,layer.in_channels,width],[2,layer.out_channels,width]) for layer in layers]
    terms = convolution_terms(shapes,[tuple(layer.weight.shape) for layer in layers])
    return {key:sum(parts.values()) for key,parts in terms.items()}


def probe(model, rows, pair, classes):
    width = max(len(rows[i]) for i in pair)
    target = torch.full((2,width),-100)
    for slot,index in enumerate(pair):
        target[slot,:len(rows[index])] = torch.from_numpy(rows[index]).long()
    active = target!=-100
    with FlopCounterMode(display=False) as counter:
        scores = model(target.masked_fill(~active,0),torch.zeros(2),active)
        F.cross_entropy(scores,target).backward()
    if list(scores.shape)!=[2,classes,width] or counter.get_total_flops()!=sum(bill(model,width).values()):
        raise ValueError('Actual endpoint shape or convolution work differs')
    return {'head_shape':list(scores.shape),'registered_flop':counter.get_total_flops()}


def account(rows, rules):
    classes = 256+rules
    torch.manual_seed(flow.SEED)
    model = flow.pilot.Endpoint(classes)
    lengths = list(map(len,rows))
    schedule = batches(flow.SEED,len(rows))
    fixed = list(islice(schedule,243))
    parts = {key:0 for key in ('input','body','head')}
    active,paid = 0,0
    for a,b in fixed:
        width = max(lengths[a],lengths[b])
        active += lengths[a]+lengths[b]
        paid += 2*width
        for key,value in bill(model,width).items():
            parts[key] += value
    ledger = CompleteBudget(TARGET)
    stop_active,stop_paid = 0,0
    for a,b in batches(flow.SEED,len(rows)):
        width = max(lengths[a],lengths[b])
        work = sum(bill(model,width).values())
        if not ledger.fits_closer(work):
            break
        ledger.commit(work)
        stop_active += lengths[a]+lengths[b]
        stop_paid += 2*width
    ledger.check()
    return {'classes':classes,'image_tokens':sum(lengths),'lengths':lengths,
        'active_classes':int(np.unique(np.concatenate(rows)).size),'fixed_updates':243,'active':active,'paid':paid,
        'layer_flop':parts,'conv_flop':sum(parts.values()),'equal_flop':ledger.total,'equal_updates':ledger.steps,
        'equal_image_exposures':2*ledger.steps,'equal_active':stop_active,'equal_paid':stop_paid,
        'probe':probe(model,rows,fixed[0],classes)}


def run(out):
    prior = read(PARENT/'report.json')
    frozen = read(FROZEN)
    fit,_,roles = flow.roles.image_roles(load_diagnostic=False)
    guard(fit,roles['fit'],frozen)
    source = PARENT/'fit80-bpe.json'
    if sha(source)!=prior['fit80_sha256'] or roles['fit']!=prior['fit_identity']:
        raise ValueError('Frozen parent differs')
    model = read(source)
    try:
        prefix_document({**model,'model':{**model['model'],'merges':[['invalid','invalid']]}},1)
    except ValueError:
        pass
    else:
        raise AssertionError('Bad rule dependency accepted')
    result,streams = {},{}
    for count in RULES:
        clock = perf_counter()
        rows = list(fit) if not count else prefix_rows(model,count,fit,out/f'prefix-{count}.json')
        encoded = perf_counter()-clock
        ids = np.concatenate(rows).astype('<u2')
        streams[f'ids_{count}'] = ids
        streams[f'lengths_{count}'] = np.asarray(list(map(len,rows)),dtype='<u4')
        result[str(count)] = {**account(rows,count),'payload_sha256':sha256(ids.tobytes()).hexdigest(),
                              'preparation_wall_s':encoded}
    full = result['1024']
    reference = read(Path('tmp/2026-12-02-cifar-bpe-fit80-flow38/verified/protocol.json'))['position_plan']
    assert full['payload_sha256']==prior['fit80_id_payload_sha256']
    assert full['fixed_updates']==reference['steps'] and (full['paid'],full['conv_flop'])==(
        reference['paid'],reference['training_conv_flop'])
    assert full['equal_updates']==243 and full['equal_flop']==274523041728
    folds = []
    for index,fold in enumerate(prior['folds']):
        keep,test = (fold[key] for key in ('fit_indices','hold_indices'))
        assert len(keep)==60 and len(test)==20 and set(keep).isdisjoint(test)
        path = PARENT/f'fold-{index}-bpe.json'
        assert sha(path)==fold['vocabulary_sha256']
        row = {'hold':test,'fit':keep,'tokens':{}}
        for count in RULES:
            rows = list(fit[test]) if not count else prefix_rows(read(path),count,fit[test],out/f'fold-{index}-{count}.json')
            lengths = list(map(len,rows))
            if count==1024:
                assert lengths==fold['fit60_lengths']
            row['tokens'][str(count)] = sum(lengths)
        folds.append(row)
    assert sorted(i for row in folds for i in row['hold'])==list(range(80))
    raw = result['0']
    candidates = [i for i in (256,512) if raw['paid']-result[str(i)]['paid']>=.5*(raw['paid']-full['paid'])
                  and result[str(i)]['conv_flop']<=.75*full['conv_flop']
                  and all(fold['tokens'][str(i)]<fold['tokens']['0'] for fold in folds)]
    chosen = min(candidates,key=lambda n:result[str(n)]['conv_flop'],default=None)
    np.savez(out/'streams.npz',**streams)
    report = {'fit':roles['fit'],'parent_sha256':sha(source),'streams_sha256':sha(out/'streams.npz'),
              'schedule_seed':flow.SEED,'target_flop':TARGET,'invalid_dependency_rejected':True,
              'arms':result,'folds':folds,'candidate':chosen,'trained':False,'reference_loaded':False}
    flow.roles.source.write_result(out/'report.json',report)
    print({i:[x['image_tokens'],x['paid'],x['conv_flop'],x['equal_updates']] for i,x in result.items()},
          'candidate',chosen,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
