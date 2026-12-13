"""Count the cost of bounded CIFAR B2 regrouping on frozen RGB streams."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import psutil

import cifar10_discrete_fm_budget as flow
from cifar10_bpe80_prefix_cost import bill, probe, TARGET
from cifar10_bpe_fit_exposure import encode, guard, table
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_cost_ledger import FROZEN, read, sha


PREVIOUS = Path('tmp/2026-12-02-cifar-bpe80-prefix/run')
EPOCHS, BLOCK = 6,8


def group(order, lengths, mode):
    rows = list(map(int,order))
    if mode=='ideal':
        ranked = sorted(rows,key=lengths.__getitem__)
        return list(zip(ranked[::2],ranked[1::2],strict=True))
    result = []
    for offset in range(0,len(rows),BLOCK):
        block = rows[offset:offset+BLOCK]
        if mode=='original':
            result.extend(zip(block[::2],block[1::2],strict=True))
        else:
            left = sorted(range(0,len(block),2),key=lambda i:(lengths[block[i]],i))
            right = sorted(range(1,len(block),2),key=lambda i:(lengths[block[i]],i))
            pairing = dict(zip(left,right,strict=True))
            result.extend((block[i],block[pairing[i]]) for i in range(0,len(block),2))
    flat = [row for pair in result for row in pair]
    assert set(flat)==set(rows) and len(flat)==len(rows)
    if mode=='local':
        old_slot = {row:index for index,row in enumerate(rows)}
        for index,row in enumerate(flat):
            assert index//BLOCK==old_slot[row]//BLOCK and abs(index-old_slot[row])<=6
            assert index%2==old_slot[row]%2 and (index%2==1 or index==old_slot[row])
    return result


def pair_stats(pairs, labels):
    flat = [idx for pair in pairs for idx in pair]
    pairs_by_labels = Counter(tuple(sorted((labels[a],labels[b]))) for a,b in pairs)
    return {'same_class_pairs':sum(labels[a]==labels[b] for a,b in pairs),
            'same_class_successive_slots':sum(labels[a]==labels[b] for a,b in zip(flat,flat[1:])),
            'label_pair_counts':{f'{a},{b}':value for (a,b),value in pairs_by_labels.items()}}


def epoch_orders():
    rng = np.random.default_rng(flow.SEED)
    while True:
        yield rng.permutation(80)


def measure(rows, labels, classes, mode):
    model = flow.pilot.Endpoint(classes)
    lengths = list(map(len,rows))
    orders = epoch_orders()
    ledger = CompleteBudget(TARGET)
    stopped = False
    fixed,active,paid = [],0,0
    steps_paid,new = 0,0
    parts = {key:0 for key in ('input','body','head')}
    for epoch,order in enumerate(orders):
        if epoch>=EPOCHS and stopped:
            break
        pairs = group(order,lengths,mode)
        if epoch<EPOCHS:
            fixed.extend(pairs)
        for a,b in pairs:
            width = max(lengths[a],lengths[b])
            layer = bill(model,width)
            work = sum(layer.values())
            if epoch<EPOCHS:
                active += lengths[a]+lengths[b]
                paid += 2*width
                for key,value in layer.items():
                    parts[key] += value
            if not stopped:
                if ledger.fits_closer(work):
                    ledger.commit(work)
                    steps_paid += 2*width
                    new += lengths[a]+lengths[b]
                else:
                    stopped = True
    assert len(fixed)==240 and active==sum(lengths)*EPOCHS
    ledger.check()
    return {'paid':paid,'active':active,'padding':paid-active,'flop':sum(parts.values()),'layer_flop':parts,
            'equal_updates':ledger.steps,'equal_flop':ledger.total,'equal_active':new,'equal_paid':steps_paid,
            'pairs':fixed,'labels':pair_stats(fixed,labels),
            'cpu_probe':probe(model,rows,fixed[0],classes) if mode!='ideal' else None}


def run(out):
    prior = read(PREVIOUS/'report.json')
    fit,_,roles = flow.roles.image_roles(load_diagnostic=False)
    guard(fit,roles['fit'],read(FROZEN))
    assert roles['fit']==prior['fit'] and sha(PREVIOUS/'streams.npz')==prior['streams_sha256']
    labels = np.repeat(np.arange(10),8).tolist()  # image_roles emits eight rows per class in order.
    arms = {}
    with np.load(PREVIOUS/'streams.npz',allow_pickle=False) as archive:
        for count in (0,512,1024):
            lengths = archive[f'lengths_{count}']
            rows = np.split(archive[f'ids_{count}'],np.cumsum(lengths)[:-1])
            assert lengths.tolist()==prior['arms'][str(count)]['lengths']
            words = table(PREVIOUS/f'prefix-{count}.json')[1] if count else [bytes([i]) for i in range(256)]
            for row,raw in zip(rows,fit,strict=True):
                np.testing.assert_array_equal(flow.pilot.pixel_rows(words,row),raw)
            arm = {mode:measure(rows,labels,len(words),mode) for mode in ('original','local','ideal')}
            assert arm['ideal']['paid']<=arm['local']['paid']<=arm['original']['paid']
            old,new = ([idx for pair in arm[mode]['pairs'] for idx in pair] for mode in ('original','local'))
            old_pairs,new_pairs = (arm[mode]['labels']['label_pair_counts'] for mode in ('original','local'))
            arm['order'] = {'moved_slots':sum(a!=b for a,b in zip(old,new,strict=True)),
                            'slot_count':len(old),'max_slot_displacement':max(abs(old[i:i+80].index(j)-new[i:i+80].index(j))
                                                   for i in range(0,len(old),80) for j in range(80)),
                            'label_pair_tv':sum(abs(old_pairs.get(k,0)-new_pairs.get(k,0))
                                                for k in old_pairs.keys()|new_pairs.keys())/(2*240)}
            arms[str(count)] = arm
    folds = []
    for index,row in enumerate(prior['folds']):
        keep,hold = map(set,(row['fit'],row['hold']))
        assert len(keep)==60 and len(hold)==20 and not keep&hold
        held = sorted(hold)
        rows = encode(table(PREVIOUS/f'fold-{index}-512.json'),fit[held])
        lengths = dict(zip(held,map(len,rows),strict=True))
        assert sum(lengths.values())==row['tokens']['512']
        orders = [[idx for idx in order if idx in hold] for _,order in zip(range(EPOCHS),epoch_orders())]
        paid = {mode:sum(2*max(lengths[a],lengths[b]) for order in orders
                          for a,b in group(order,lengths,mode)) for mode in ('original','local','ideal')}
        folds.append({'hold':held,**paid})
    raw = arms['0']['original']['flop']
    old,local,opt = (arms['512'][key] for key in ('original','local','ideal'))
    lower_head = raw-opt['layer_flop']['input']-opt['layer_flop']['body']
    stop = {'local_flop_reduction':1-local['flop']/old['flop'],'ideal_flop_reduction':1-opt['flop']/old['flop'],
            'ideal_head_required_reduction':1-lower_head/opt['layer_flop']['head'],
            'ideal_head_flop_ceiling_to_match_raw':lower_head,
            'equivalent_dense_head_class_ceiling':lower_head*768//opt['layer_flop']['head'],
            'same_class_pair_rate_delta':(local['labels']['same_class_pairs']-old['labels']['same_class_pairs'])/240}
    stop['candidate'] = (stop['local_flop_reduction']>=.05 and abs(stop['same_class_pair_rate_delta'])<=.05
                         and all(fold['local']<=fold['original'] for fold in folds))
    flow.roles.source.write_result(out/'report.json',{'arms':arms,'folds':folds,'decision':stop,
        'fit':roles['fit'],'parent_report_sha256':sha(PREVIOUS/'report.json'),'trained':False,'reference_loaded':False})
    print(stop,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
