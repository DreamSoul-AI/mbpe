"""Replay captured GPU shapes and project the next stop without loading images."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from cifar10_fm_compute import CompleteBudget, convolution_terms


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run(root, previous, profiler):
    protocol = read(root/'protocol.json')
    fit = read(previous)
    assert protocol['identity']['fit']==fit['roles']['fit']
    report = read(root/'report.json')
    result = {}
    for name, arm in report.items():
        classes = 256 if name=='raw' else 1280
        lengths = [3072]*len(fit['fit_bpe_lengths']) if name=='raw' else fit['fit_bpe_lengths']
        kernels = [(24,13,3),(24,24,3),(classes,24,1)]
        result[name] = {}
        for power in (36,38):
            ledger = CompleteBudget(2**power)
            rng = np.random.default_rng(protocol['seed'])
            batch = protocol['batch']
            epochs = (rng.permutation(len(lengths)).reshape(-1,batch) for _ in itertools.count())
            slots = valid = scores = 0
            for i, indices in enumerate(itertools.chain.from_iterable(epochs)):
                selected = [lengths[k] for k in indices]
                width = max(selected)
                shapes = [([batch,c,width],[batch,o,width]) for o,c,_ in kernels]
                terms = convolution_terms(shapes,kernels)
                totals = {key:sum(v.values()) for key,v in terms.items()}
                work = sum(totals.values())
                if not ledger.fits_closer(work):
                    rejected = ledger.total+work
                    break
                if power==36:
                    saved = arm['updates'][i]
                    assert saved['fit_indices']==indices.tolist() and saved['active_lengths']==selected
                    assert saved['conv_shapes']==[list(pair) for pair in shapes]
                    assert saved['conv_train_flop']==totals and saved['logit_values']==batch*classes*width
                    check = profiler[name].get(str(i))
                    if check:
                        for stage in ('forward','backward'):
                            actual = sum(check['dispatch_counted_flop'][stage].values())
                            predicted = sum(row['forward'] for row in terms.values())
                            assert actual==predicted*(1 if stage=='forward' else 2)
                ledger.commit(work)
                slots += batch*width
                valid += sum(selected)
                scores += batch*width*classes
            ledger.check()
            if power==36:
                assert ledger.steps==arm['steps'] and ledger.total==arm['training_flop']
            result[name][str(power)] = {'steps':ledger.steps,'image_exposures':ledger.steps*batch,
                'flop':ledger.total,'following_update_total':rejected,'position_slots':slots,
                'active_positions':valid,'logit_elements':scores,'actual_replay':power==36}
    for power in ('36','38'):
        assert abs(result['raw'][power]['flop']-result['bpe'][power]['flop']) <= .05*(2**int(power))
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    value = run(Path('tmp/2026-12-01-cifar-fm-full/dense-gpu'),
                Path('tmp/2026-12-01-cifar-bpe-fm/verified/protocol.json'),
                read(Path('tmp/2026-12-01-cifar-fm-budget/audit/dispatch_counter.json')))
    with args.output.open('x',encoding='utf-8') as handle:
        json.dump(value,handle,indent=2)
    print(json.dumps(value,indent=2))
