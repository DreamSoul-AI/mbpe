"""Compare rank and minimum parsing under the same frozen 512-rule codecs."""

import argparse
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cifar10_bpe80_prefix_cost import account, PARENT
from cifar10_bpe_fit_exposure import encode, guard, table
from cifar10_bpe_usage_study import minimum_parser, minimum_size
import cifar10_discrete_fm_budget as flow
from cifar10_fm_cost_ledger import FROZEN, batches, read, sha
from rust_bpe_bytes import pack_text


PRIOR = Path('tmp/2026-12-02-cifar-bpe80-prefix')


def compare(path, fit):
    codec = table(path)
    words = codec[1]
    assert len(words)==768 and len(codec[3])==512
    start = perf_counter()
    ranked = encode(codec,fit)
    rank_s = perf_counter()-start
    word_text = [word.decode('latin1').translate({i:256+i for i in range(256)}) for word in words]
    parser = minimum_parser(word_text)
    texts = pack_text(fit,256)
    start = perf_counter()
    shortest = [np.asarray(x.ids) for x in parser.encode_batch(texts,add_special_tokens=False)]
    minimum_s = perf_counter()-start
    # The Rust implementation resolves equal-cost paths in the fixed vocabulary order.
    repeat = parser.encode_batch(texts,add_special_tokens=False)
    lexicon = set(words)
    lookup = [set() for _ in range(256)]
    for word in words:
        lookup[word[0]].add(len(word))
    for original,rank,opt,again in zip(fit,ranked,shortest,repeat,strict=True):
        assert opt.tolist()==again.ids and np.all((0<=opt)&(opt<len(words)))
        np.testing.assert_array_equal(flow.pilot.pixel_rows(words,opt),original)
        assert len(opt)==minimum_size(bytes(original),lexicon,lookup)<=len(rank)
    return ranked,shortest,{'rank_with_decode_s':rank_s,'rust_minimum_encode_s':minimum_s}


def store(streams, key, rows):
    ids = np.concatenate(rows).astype('<u2')
    streams[f'{key}_ids'] = ids
    streams[f'{key}_lengths'] = np.asarray(list(map(len,rows)),dtype='<u4')
    return sha256(ids.tobytes()).hexdigest()


def run(out):
    source = PRIOR/'run'
    audit = read(PRIOR/'audit'/'independent.json')
    base = read(source/'report.json')
    fit,_,roles = flow.roles.image_roles(load_diagnostic=False)
    guard(fit,roles['fit'],read(FROZEN))
    assert roles['fit']==base['fit'] and sha(source/'streams.npz')==base['streams_sha256']
    assert audit['generated_streams_exact'] and audit['candidate']==512
    path = source/'prefix-512.json'
    ranked,minimum,timing = compare(path,fit)
    streams = {}
    assert store(streams,'rank',ranked)==base['arms']['512']['payload_sha256']
    store(streams,'minimum',minimum)
    same = account(minimum,512)
    old,full = (base['arms'][str(n)] for n in (512,1024))
    schedule = list(islice(batches(flow.SEED,80),243))
    main_deltas = np.asarray(list(map(len,ranked)))-np.asarray(list(map(len,minimum)))
    folds = []
    nominal = read(PARENT/'report.json')['folds']
    for i,entry in enumerate(base['folds']):
        keep,held = (entry[key] for key in ('fit','hold'))
        assert keep==nominal[i]['fit_indices'] and held==nominal[i]['hold_indices'] and len(held)==20
        assert set(keep).isdisjoint(held)
        fold_path = source/f'fold-{i}-512.json'
        rank,opt,cost = compare(fold_path,fit[held])
        store(streams,f'fold_{i}_rank',rank)
        store(streams,f'fold_{i}_minimum',opt)
        rank_length,opt_length = (dict(zip(held,map(len,rows))) for rows in (rank,opt))
        relevant = [(a,b) for a,b in schedule if a in rank_length and b in rank_length]
        assert relevant and sum(rank_length.values())==entry['tokens']['512']
        folds.append({'fit':keep,'hold':held,'rank':sum(rank_length.values()),'minimum':sum(opt_length.values()),
                      'full':entry['tokens']['1024'],'matched_batches':len(relevant),
                      'projected_rank_paid':sum(2*max(rank_length[a],rank_length[b]) for a,b in relevant),
                      'projected_minimum_paid':sum(2*max(opt_length[a],opt_length[b]) for a,b in relevant),
                      'vocabulary_sha256':sha(fold_path),'timing':cost})
    assert sorted(idx for fold in folds for idx in fold['hold'])==list(range(80))
    gain = sum(row['rank']-row['minimum'] for row in folds)
    gap = sum(row['rank']-row['full'] for row in folds)
    paid_gain,paid_gap = old['paid']-same['paid'],old['paid']-full['paid']
    decision = all(row['minimum']<row['rank'] for row in folds) and 4*gain>=gap and 4*paid_gain>=paid_gap
    np.savez(out/'streams.npz',**streams)
    report = {'main':{'rank':old,'minimum':same,'full':full,'timing':timing,
                      'shorter_images':int(np.count_nonzero(main_deltas)),
                      'changed_images':sum(not np.array_equal(a,b) for a,b in zip(ranked,minimum,strict=True)),
                      'paid_gap':paid_gap,'paid_gain':paid_gain},
              'fit':roles['fit'],'parent_report_sha256':sha(source/'report.json'),'vocabulary_sha256':sha(path),
              'streams_sha256':sha(out/'streams.npz'),'folds':folds,'fold_gain':gain,'fold_gap':gap,
              'candidate':decision,'dp_all_exact':True,'trained':False,'reference_loaded':False}
    flow.roles.source.write_result(out/'report.json',report)
    print({'active':(old['image_tokens'],same['image_tokens']),'paid':(old['paid'],same['paid']),
           'recover_main_paid':paid_gain/paid_gap,'recover_fold':gain/gap,'candidate':decision},flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    args = parser.parse_args()
    psutil.Process().cpu_affinity([args.cpu])
    flow.roles.source.history.configure_cpu()
    run(args.run)
