"""Compare frozen and matched-fit frequency BPE for the CIFAR flow protocol."""

import argparse
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import psutil
from tokenizers import Tokenizer, __version__
import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

import cifar10_bpe_discrete_fm as pilot
import cifar10_generation_controls as generation
from cifar10_fm_cost_ledger import FROZEN, batches, cost, read, sha, stop
from cifar10_lossless_vq_bpe import BUDGET, BYTE_CLASSES, fit_vocab
from rust_bpe_bytes import pack_text


PRIOR = Path('tmp/2026-12-02-cifar-bpe-cost')
POWERS = (36,38,40)


def table(path):
    tokenizer = Tokenizer.from_file(str(path))
    native = tokenizer.get_vocab()
    words = [None]*len(native)
    for token,index in native.items():
        words[index] = bytes(ord(char)-256 for char in token)
    order = sorted(range(len(words)), key=lambda i:(len(words[i])!=1,words[i][0] if len(words[i])==1 else i))
    shared = [words[index] for index in order]
    source = read(path)['model']
    merges = source['merges']
    if (shared[:BYTE_CLASSES]!=[bytes([i]) for i in range(BYTE_CLASSES)] or len(set(shared))!=len(shared)
            or source['type']!='BPE' or len(merges)>BUDGET or len(shared)!=BYTE_CLASSES+len(merges)):
        raise ValueError('Vocabulary violates base-byte or merge budget contract')
    return tokenizer,shared,np.asarray(order),merges


def encode(loaded, fit):
    tokenizer,words,order,_ = loaded
    remap = np.argsort(order)
    rows = [remap[tokenizer.encode(text,add_special_tokens=False).ids] for text in pack_text(fit,BYTE_CLASSES)]
    for row,raw in zip(rows,fit,strict=True):
        np.testing.assert_array_equal(pilot.pixel_rows(words,row),raw)
    return rows


def fit_table(rows, path):
    if path.exists():
        raise FileExistsError(path)
    wall,cpu = perf_counter(),process_time()
    fit_vocab(rows,path)
    return {'wall_s':perf_counter()-wall,'cpu_s':process_time()-cpu,'images':len(rows),'bytes':int(rows.size)}


def count_positions(rows, schedule, kind):
    active,padded = 0,0
    totals = {name:0 for name in ('input','body','head')}
    widths,batch_counts = [],[]
    for a,b in schedule:
        x,y = rows[a],rows[b]
        width = max(len(x),len(y))
        clipped = len(x)+len(y)
        active += clipped
        padded += 2*width
        widths.append(width)
        batch_counts.append(int(np.unique(np.concatenate((x,y))).size))
        _,parts = cost(kind,width)
        for name in totals:
            totals[name] += sum(parts[name].values())
    return {'steps':len(schedule),'active':active,'paid':padded,'padding':padded-active,'width_range':[min(widths),max(widths)],
        'batch_active_classes_mean':float(np.mean(batch_counts)),'batch_active_classes_range':[min(batch_counts),max(batch_counts)],
        'training_conv_flop':sum(totals.values()),'training_conv_flop_by_layer':totals}


def endpoint_probe(rows, first, kind):
    classes = 256 if kind=='raw' else 1280
    width = max(len(rows[i]) for i in first)
    targets = torch.full((2,width),-100)
    for j,i in enumerate(first):
        targets[j,:len(rows[i])] = torch.from_numpy(rows[i]).long()
    active = targets!=-100
    tokens = targets.masked_fill(~active,0)
    torch.manual_seed(291203)
    network = pilot.Endpoint(classes)
    time = torch.zeros(2,dtype=torch.float32)
    with FlopCounterMode(display=False) as counter:
        logits = network(tokens,time,active)
        F.cross_entropy(logits,targets).backward()
    counts = {str(op):num for op,num in counter.get_flop_counts()['Global'].items()}
    convolution = sum(num for op,num in counts.items() if 'convolution' in op)
    _,parts = cost(kind,width)
    assert tuple(logits.shape)==(2,classes,width)
    assert convolution==sum(sum(v.values()) for v in parts.values())
    return {'head_shape':list(logits.shape),'convolution_flop':convolution,
        'head_flop':sum(parts['head'].values()),'registered_ops':counts}


def streams_summary(rows, words):
    active = np.unique(np.concatenate(rows))
    words_active = [words[i] for i in active]
    return {'vocab_size':len(words),'active_classes':len(active),'active_base':sum(len(w)==1 for w in words_active),
            'active_merges':sum(len(w)>1 for w in words_active),
            'whole_fit_token_count':sum(map(len,rows)),'token_length_range':[min(map(len,rows)),max(map(len,rows))]}


def guard(fit, identity, frozen):
    if identity!=frozen['roles']['fit'] or len(set(identity))!=80 or fit.dtype!=np.uint8 or fit.shape!=(80,3072):
        raise ValueError('Input does not match frozen 80 RGB rows')


def run(out):
    frozen = read(FROZEN)
    fit,_,roles = generation.image_roles(load_diagnostic=False)
    identity = roles['fit']
    guard(fit,identity,frozen)
    try:
        guard(fit,identity[::-1],frozen)
    except ValueError:
        pass
    else:
        raise ValueError('Incorrect fit identity order accepted')
    old_path = generation.vocab_source.DIRECT
    old_sha = sha(old_path)
    assert old_sha==generation.vocab_source.DIRECT_SHA==frozen['vocabulary_sha256']
    old = table(old_path)
    assert [w.hex() for w in old[1]]==frozen['words_hex'] and old[2].tolist()==frozen['shared_to_native']
    old_rows = encode(old,fit)
    old_lengths = list(map(len,old_rows))
    assert old_lengths==frozen['fit_bpe_lengths']
    old_digest = sha256(np.concatenate(old_rows).astype('<u2').tobytes()).hexdigest()
    assert old_digest==read(PRIOR/'run3'/'report.json')['preparation']['binding']['id_bytes']
    protocol = {'fit_identity':identity,'old_sha256':old_sha,'frozen_sha256':sha(FROZEN),'batch':2,'seed':frozen['seed'],
                'classes':[256,1280,1280],'merge_cap':BUDGET,'scan':'RGB 2x2','formal_reference_loaded':False}
    generation.source.write_result(out/'protocol.json',protocol)
    new_path = out/'fit80-bpe.json'
    runtime = fit_table(fit,new_path)
    new = table(new_path)
    # Both dense flow heads retain the fixed, existing physical class envelope.
    new_rows = encode(new,fit)
    new_lengths = list(map(len,new_rows))
    np.savez(out/'streams.npz',old_ids=np.concatenate(old_rows).astype('<u2'),
        fit80_ids=np.concatenate(new_rows).astype('<u2'),old_lengths=np.asarray(old_lengths,dtype='<u4'),
        fit80_lengths=np.asarray(new_lengths,dtype='<u4'))
    rows = {'raw':list(fit),'old':old_rows,'fit80':new_rows}
    kind = {'raw':'raw','old':'bpe','fit80':'bpe'}
    archive = read(PRIOR/'budget-replay.json')
    same_updates,stops = {},{}
    for power in POWERS:
        key = str(power)
        count = archive['runs'][key]['bpe']['steps']
        schedule = list(islice(batches(protocol['seed'],80),count))
        same_updates[key] = {name:count_positions(values,schedule,kind[name]) for name,values in rows.items()}
        exact = same_updates[key]['old']
        prior = archive['bpe_billed_widths'][key]
        assert (exact['active'],exact['paid'],exact['training_conv_flop'])==(
            prior['active_token_positions'],prior['charged_token_positions'],archive['runs'][key]['bpe']['generator_flop'])
        stops[key] = {name:stop(kind[name],2**power,protocol['seed'],list(map(len,values))) for name,values in rows.items()}
    probe = {name:endpoint_probe(values,schedule[0],kind[name]) for name,values in rows.items()}
    folds = []
    for i in range(4):
        mask = np.arange(80)%8//2==i
        test_indices = np.flatnonzero(mask)
        train_indices = np.flatnonzero(~mask)
        assert (len(train_indices),len(test_indices))==(60,20)
        name = out/f'fold-{i}-bpe.json'
        clock = fit_table(fit[train_indices],name)
        comparable = encode(table(name),fit[test_indices])
        use = list(map(len,comparable))
        folds.append({'fit_indices':train_indices.tolist(),'hold_indices':test_indices.tolist(),
            'old_lengths':[old_lengths[i] for i in test_indices],'fit60_lengths':use,'vocabulary_sha256':sha(name),
            'train_cost':clock})
    old_pairs = {tuple(pair) for pair in old[3]}
    new_pairs = {tuple(pair) for pair in new[3]}
    assert sha(old_path)==old_sha
    report = {**protocol,'fit80_sha256':sha(new_path),'fit80_words': [word.hex() for word in new[1]],
        'fit80_shared_to_native':new[2].tolist(),'fit80_merge_count':len(new[3]),'shared_merge_pairs':len(old_pairs&new_pairs),
        'old_sha_after':sha(old_path),'old_id_payload_sha256':old_digest,'fit80_id_payload_sha256':
        sha256(np.concatenate(new_rows).astype('<u2').tobytes()).hexdigest(),
        'streams_sha256':sha(out/'streams.npz'),'train_cost':runtime,'tokenizers_version':__version__,
        'positions':same_updates,'stops':stops,'head_probe':probe,'folds':folds,
        'vocabulary':{'old':streams_summary(old_rows,old[1]),'fit80':streams_summary(new_rows,new[1])},
        'wrong_fit_order_rejected':True,'gpu_used':False}
    generation.source.write_result(out/'report.json',report)
    print({'vocabulary':report['vocabulary'],'fit80_rules':len(new[3]),'train_cost':runtime,
           'shared_merge_pairs':report['shared_merge_pairs'],'third_paid':{name:r['paid'] for name,r in same_updates['40'].items()}},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    generation.source.history.configure_cpu()
    run(args.run)
