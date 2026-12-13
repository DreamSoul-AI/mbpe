"""Choose literal pixel pairs with a frozen byte-flow denoising intervention."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer, models

from cifar10_bpe_discrete_fm import Endpoint, pixels, transition
from cifar10_fm_compute import CompleteBudget, convolution_terms
from cifar10_fm_cost_ledger import batches, read, sha
from cifar10_fm_length_template import save
from rust_bpe_bytes import decode_rows, pack_text


ROOT = Path('tmp/2026-12-12-cifar-denoise-merges')
SOURCE = Path('tmp/2026-12-08-cifar-med-byte-flow/run-r01')
AUTHORITY = Path('tmp/2026-12-10-cifar-med-bpe-budget/run-r01/inputs-lock.json')
SEED = 291203
TIMES = (.25, .5, .75)
REPEATS, SIZE, RULES = 4, 3072, 64
ARMS = ('freq', 'signal')
KERNELS = [(24, 13, 3), (24, 24, 3), (320, 24, 1)]


def inputs(role):
    source = read(SOURCE/'protocol.json')
    authority = read(AUTHORITY)
    assert not source['formal_data_read'] and not authority['formal_read']
    assert source['fit'] == authority['fit'] and source['reference'] == authority['ref']
    assert len(set(source['fit'] + source['reference'])) == 100
    path = SOURCE/'inputs.npz'
    assert sha(path) == source['sources'][str(path)]
    with np.load(path, allow_pickle=False) as packet:
        if role == 0:
            rows = packet['raw_fit']
        else:
            rgb = packet['reference']
            rows = rgb.reshape(-1,16,2,16,2,3).transpose(0,1,3,2,4,5).reshape(-1,SIZE)
    names = source['fit' if role == 0 else 'reference']
    assert rows.dtype == np.uint8 and rows.shape == (len(names), SIZE)
    assert [sha256(pixels(row).tobytes()).hexdigest() for row in rows] == names
    return rows, names


def teacher(seed):
    asset = read(AUTHORITY)['known'][f'36-{seed}-raw']
    path = Path(asset['path'])
    assert sha(path) == asset['checkpoint_sha256']
    state = torch.load(path, weights_only=True, map_location='cpu')
    assert state['device'] == 'cpu' and state['seed'] == seed
    assert len(state['trace']) == asset['steps'] == 212 and state['total'] == asset['work'] == 68835999744
    for step, pair in zip(state['trace'], batches(seed, 80)):
        assert list(step['fit_indices']) == pair and step['active_lengths'] == [SIZE, SIZE]
    model = Endpoint(256).eval()
    model.load_state_dict(state['model'])
    assert model.input.kernel_size == model.body.kernel_size == (3,) and model.head.kernel_size == (1,)
    return model, asset


def intervention(clean, noise, background, targets):
    preceding = targets - 1
    states = background.expand(3, -1).clone()
    states[:,targets] = noise[targets]
    states[0,preceding] = noise[preceding]
    states[1,preceding] = clean[preceding]
    states[2,preceding] = clean[(preceding + 1536) % SIZE]
    return states


@torch.inference_mode()
def measure(out, label, role, seed):
    rows, identities = inputs(role)
    model, asset = teacher(seed)
    started = perf_counter()
    loss = np.empty((len(rows), REPEATS, 3, 3, SIZE-1), np.float32)
    draws = np.empty((len(rows), REPEATS, SIZE), np.uint8)
    examples = {}
    calls = 0
    checks = 0
    active = torch.ones((3, SIZE), dtype=torch.bool)
    lanes = [torch.arange(start, SIZE, 5) for start in range(1, 6)]
    assert torch.equal(torch.cat(lanes).sort().values, torch.arange(1, SIZE))
    for i, row in enumerate(rows):
        clean = torch.from_numpy(row).long()
        for repeat in range(REPEATS):
            noise_seed = 612120000 + 1000*role + 10*i + repeat
            rng = torch.Generator().manual_seed(noise_seed)
            noise = torch.randint(256, (1, SIZE), generator=rng)[0]
            draws[i,repeat] = noise.numpy()
            for t, clock in enumerate(TIMES):
                rng.manual_seed(noise_seed)
                background = transition(clean[None], torch.tensor([clock]), 256, rng)[0]
                times = torch.full((3,), clock)
                for lane, targets in enumerate(lanes):
                    states = intervention(clean, noise, background, targets)
                    logits = model(states, times, active)
                    calls += 1
                    scores = logits.transpose(1,2)[:,targets,:]
                    nll = -scores.log_softmax(-1).gather(-1, clean[targets][None,:,None].expand(3,-1,1))
                    loss[i,repeat,t][:,targets.numpy()-1] = nll.squeeze(-1).numpy()
                    if i == repeat == 0:
                        j = (0 if lane == 0 else -1) if lane < 2 else len(targets)//2
                        b = int(targets[j])
                        isolated = intervention(clean, noise, background, torch.tensor([b]))
                        assert torch.equal(isolated[:,b], noise[b].expand(3))
                        single = model(isolated, times, active)[:,:,b]
                        torch.testing.assert_close(single, scores[:,j], atol=0, rtol=0)
                        checks += 1
                        examples[f't{t}-b{b}'] = single.numpy()
        if (i+1)%10 == 0:
            print(label, i+1, 'images', round(perf_counter()-started, 2), flush=True)
    assert np.isfinite(loss).all() and calls == len(rows)*REPEATS*3*5
    elapsed = perf_counter()-started
    path = out/f'{label}.npz'
    with path.open('xb') as fp:
        np.savez_compressed(fp, rows=rows, noise=draws, loss=loss, **examples)
    work = 2 * 3 * SIZE * (13*24*3 + 24*24*3 + 24*256)
    save(out/f'{label}.json', dict(identities=identities, role=role, seed=seed, teacher=asset,
         seconds=elapsed, calls_B3=calls, extra_single_target_B3=checks, flop_main=work*calls,
         flop_checks=work*checks, sha256=sha(path), protocol=sha(ROOT/'protocol.md')))
    return rows, loss, draws


def gains(loss):
    return loss[:,:,:,0].astype(np.float64) - loss[:,:,:,1], loss[:,:,:,0].astype(np.float64) - loss[:,:,:,2]


def pair_ids(rows):
    return 256*rows[:,:-1].astype(np.int32) + rows[:,1:]


def select(rows, loss):
    pairs = pair_ids(rows)
    frequencies = np.bincount(pairs.ravel(), minlength=65536)
    support = np.zeros(65536, int)
    for row in pairs:
        support[np.unique(row)] += 1
    real, shifted = gains(loss)
    totals = [np.bincount(pairs.ravel(), weights=x.mean((1,2)).ravel(), minlength=65536)
              for x in (real, shifted)]
    candidates = np.flatnonzero((frequencies >= 8) & (support >= 4))
    assert len(candidates) >= RULES
    order = sorted(candidates.tolist(), key=lambda k:(-frequencies[k], k))
    best = set(sorted(order, key=lambda k:-totals[0][k])[:RULES])
    rules = dict(freq=order[:RULES], signal=[k for k in order if k in best])
    return rules, dict(count=frequencies, support=support, gain=totals[0], shift=totals[1], pool=candidates)


def tokenizer(rules):
    alphabet = [chr(256+i) for i in range(256)]
    pairs = [(alphabet[k//256], alphabet[k%256]) for k in rules]
    vocabulary = alphabet + [a+b for a,b in pairs]
    assert len(set(vocabulary)) == 320
    return Tokenizer(models.BPE(vocab={s:i for i,s in enumerate(vocabulary)}, merges=pairs))


def tokenize(rows, rules, book):
    encoded = [p.ids for p in book.encode_batch(pack_text(rows, 256), add_special_tokens=False)]
    np.testing.assert_array_equal(decode_rows(book, encoded, SIZE, 256), rows)
    used = np.zeros((len(rows),SIZE-1), bool)
    for i, ids in enumerate(encoded):
        cursor = 0
        for token in ids:
            if token < 256:
                assert rows[i,cursor] == token
                cursor += 1
            else:
                pair = rules[token-256]
                assert rows[i,cursor:cursor+2].tolist() == [pair//256,pair%256]
                used[i,cursor] = True
                cursor += 2
        assert cursor == SIZE and used[i].sum() == SIZE-len(ids)
    return encoded, used


def terms(width):
    shapes = [([2,i,width],[2,o,width]) for o,i,_ in KERNELS]
    return {k:sum(v.values()) for k,v in convolution_terms(shapes,KERNELS).items()}


def ledger(ids):
    lengths = list(map(len, ids))
    panel = []
    for index, pair in zip(range(len(ids)//2), batches(SEED,len(ids))):
        width = max(lengths[k] for k in pair)
        panel.append(dict(index=index,pair=pair,paid=2*width,terms=terms(width)))
    result = dict(lengths=lengths, pairs=panel, valid=sum(lengths), paid=sum(r['paid'] for r in panel),
                  panel_flop=sum(sum(r['terms'].values()) for r in panel),
                  head_flop=sum(r['terms']['head'] for r in panel))
    if len(ids)==80:
        budget = CompleteBudget(2**36)
        paid = 0
        for a,b in batches(SEED,80):
            width = max(lengths[a],lengths[b])
            work = sum(terms(width).values())
            if not budget.fits_closer(work):
                break
            paid += 2*width
            budget.commit(work)
        budget.check()
        result.update(updates=budget.steps, training=budget.total, paid_train=paid)
    return result


def parse_panel(out, label, rows, rules):
    result = {}
    for arm in ARMS:
        path = out/f'{arm}.json'
        book = Tokenizer.from_file(str(path))
        ids, used = tokenize(rows, rules[arm], book)
        if label == 'fit':
            assert len(np.unique(pair_ids(rows)[used])) == RULES
        record = out/f'{label}-{arm}.npz'
        with record.open('xb') as fp:
            np.savez_compressed(fp, ids=np.concatenate(ids).astype('<u2'), used=used, lengths=list(map(len,ids)))
        result[arm] = ledger(ids) | dict(table_sha256=sha(path), sha256=sha(record))
    return result


def fit(out):
    rows, loss, _ = measure(out, 'fit', 0, SEED)
    rules, table = select(rows, loss)
    np.savez_compressed(out/'counts.npz', **table)
    for arm in ARMS:
        tokenizer(rules[arm]).save(str(out/f'{arm}.json'))
    result = parse_panel(out, 'fit', rows, rules)
    save(out/'fit-lock.json', dict(rules=rules, cost=result, protocol=sha(ROOT/'protocol.md'),
         candidates=len(table['pool']), overlap=len(set(rules['freq']) & set(rules['signal'])),
         fit=sha(out/'fit.npz'), counts=sha(out/'counts.npz')))
    print('fit frozen', {k:(v['paid'],v['updates']) for k,v in result.items()})


def locked(out):
    lock = read(out/'fit-lock.json')
    assert lock['protocol'] == sha(ROOT/'protocol.md') and lock['fit'] == sha(out/'fit.npz')
    for arm in ARMS:
        assert sha(out/f'{arm}.json') == lock['cost'][arm]['table_sha256']
    return lock


def interval(values):
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    indices = np.random.default_rng(291203047).integers(0,n,(9999,n))
    return dict(mean=float(values.mean()), ci95=np.quantile(values[indices].mean(1), [.025,.975]).tolist(),
                by_image=values.tolist())


def paired(loss, masks):
    observed, shifted = gains(loss)
    summary = {}
    for key, mask in masks.items():
        actual = (observed * mask[:,None,None]).sum(-1)/SIZE
        negative = (shifted * mask[:,None,None]).sum(-1)/SIZE
        summary[key] = dict(actual=interval(actual.mean((1,2))), shift=interval(negative.mean((1,2))),
                            net=interval((actual-negative).mean((1,2))),
                            by_time=actual.mean((0,1)).tolist(), by_repeat=actual.mean((0,2)).tolist(),
                            by_time_net=(actual-negative).mean((0,1)).tolist(),
                            hits_by_image=mask.sum(1).tolist())
    return summary


def masks_for(out, label):
    masks = {}
    for key in ARMS:
        with np.load(out/f'{label}-{key}.npz') as p:
            masks[key] = p['used']
    masks['delta'] = masks['signal'].astype(int)-masks['freq']
    return masks


def evaluate(out, phase):
    lock = locked(out)
    if phase == 'controls':
        controls(out, lock)
        return
    rows, loss, noise = measure(out, 'dev', 1, SEED)
    cost = parse_panel(out, 'dev', rows, lock['rules'])
    result = {}
    gate = {}
    for label, bill in [('fit',lock['cost']),('dev',cost)]:
        with np.load(out/f'{label}.npz') as p:
            result[label] = paired(p['loss'], masks_for(out,label))
        gate[label+'_coverage'] = all(1-bill[k]['valid']/(SIZE*len(bill[k]['lengths'])) >= .01 for k in ARMS)
        gate[label+'_paid'] = bill['signal']['paid'] <= 1.005*bill['freq']['paid']
    fit_cost = lock['cost']
    gate['updates'] = fit_cost['signal']['updates'] >= .99*fit_cost['freq']['updates']
    contrast = result['dev']['delta']
    gate['source_gain'] = contrast['actual']['mean'] >= .0001 and contrast['actual']['ci95'][0] > 0
    gate['times'] = sum(x>0 for x in contrast['by_time']) >= 2
    gate['shift'] = result['dev']['signal']['net']['ci95'][0] > 0
    save(out/'gate.json',dict(fit_lock=sha(out/'fit-lock.json'), dev_hash=sha(out/'dev.npz'),
         result=result, cost=cost, gate=gate, advance=all(gate.values())))
    print(gate, contrast['actual']['mean'], contrast['actual']['ci95'], flush=True)


def frequency_match(table, rows, loss):
    """Concordance among different types with equal fit count at one scan phase."""
    pairs = pair_ids(rows)
    actual = gains(loss)[0].mean((1,2))
    counts = table['count']
    allowed = np.zeros_like(counts, dtype=bool)
    allowed[table['pool']] = True
    records = []
    for phase in range(12):
        select_phase = np.arange(1,SIZE)%12 == phase
        ids = pairs[:,select_phase].ravel()
        seen = np.bincount(ids,minlength=65536)
        values = np.bincount(ids,weights=actual[:,select_phase].ravel(),minlength=65536)
        match = np.flatnonzero(allowed & (seen > 0))
        for count in np.unique(counts[match]):
            group = match[counts[match] == count]
            if len(group) < 2:
                continue
            left, right = np.triu_indices(len(group),1)
            a, b = group[left], group[right]
            first = table['gain'][a] - table['gain'][b]
            second = values[a]/seen[a] - values[b]/seen[b]
            sign = np.sign(first)*np.sign(second)
            repeated = (a % 257 == 0).astype(int) + (b % 257 == 0)
            for category in (0,1,2):
                selected = sign[repeated == category]
                if len(selected):
                    records.append([phase,int(count),category,int((selected>0).sum()),
                                    int((selected<0).sum()),int((selected==0).sum())])
    tally = np.array(records, dtype=int)
    result = {}
    for key, selected in [('all',tally),('both_same',tally[tally[:,2]==2]),
                          ('both_unlike',tally[tally[:,2]==0]),('mixed',tally[tally[:,2]==1])]:
        positive, negative, ties = selected[:,3:].sum(0).tolist()
        result[key] = dict(positive=positive,negative=negative,ties=ties,
                           concordance=positive/(positive+negative) if positive+negative else None)
    return dict(groups=records, results=result)


def exposure(rows, loss, noise, masks):
    gain = gains(loss)[0]
    signed = gain * masks['delta'][:,None,None]
    index = np.arange(1,SIZE)
    equal = rows[:,:-1] == rows[:,1:]
    miss = noise != rows[:,None]
    keep = miss[:,:,:-1] & miss[:,:,1:]
    split = dict(same_pixel=index%3!=0, same_block=(index%3==0)&(index%12!=0),
                 block_edge=index%12==0, same_value=equal, different_value=~equal)
    result = {}
    for name, selector in split.items():
        result[name] = dict(hits={k:int((masks[k]&selector).sum()) for k in ARMS},
                            delta=interval((signed.mean((1,2))*selector).sum(1)/SIZE))
    result['no_hits'] = interval((signed*keep[:,:,None]).sum(-1).mean((1,2))/SIZE)
    result['accidental_B'] = int((~miss[:,:,1:]).sum())
    result['accidental_A'] = int((~miss[:,:,:-1]).sum())
    result['draws'] = int(keep.size)
    result['leave_one_image'] = []
    result['leave_one_class'] = []
    by_image = signed.mean((1,2)).sum(1)/SIZE
    for i in range(len(rows)):
        result['leave_one_image'].append(float(np.delete(by_image,i).mean()))
    for j in range(10):
        result['leave_one_class'].append(float(np.delete(by_image,[2*j,2*j+1]).mean()))
    return result


def controls(out, lock):
    assert not read(out/'primary-score.json')['threshold_met']
    probe = Path('tmp/2026-12-11-cifar-semantic-probe/run-r01')
    assets = read(probe/'qualification.json')
    assert sha(probe/'probe-inputs.npz') == assets['feature_archive_sha256']
    with np.load(probe/'probe-inputs.npz') as labels:
        np.testing.assert_array_equal(labels['fit_labels'],np.repeat(np.arange(10),8))
        np.testing.assert_array_equal(labels['development_labels'],np.repeat(np.arange(10),2))
    with np.load(out/'fit.npz') as data:
        rows, loss = data['rows'], data['loss']
    folds = []
    for fold in range(4):
        test = np.arange(len(rows))%4 == fold
        rules, _ = select(rows[~test],loss[~test])
        use = {k:tokenize(rows[test],rules[k],tokenizer(rules[k]))[1] for k in ARMS}
        use['delta'] = use['signal'].astype(int)-use['freq']
        delta = paired(loss[test],use)['delta']
        folds.append(dict(test=np.flatnonzero(test).tolist(), rules=rules, delta=delta,
             common_full={k:len(set(rules[k]) & set(lock['rules'][k])) for k in ARMS}))
    masks = masks_for(out,'dev')
    output = {}
    with np.load(out/'counts.npz') as table, np.load(out/'dev.npz') as source:
        for label,role,seed in [('dev',1,SEED),('other_noise',2,SEED),('other_teacher',1,SEED+1)]:
            if label=='dev':
                rows, loss, noise = source['rows'],source['loss'],source['noise']
            else:
                rows, loss, noise = measure(out,label,role,seed)
                np.testing.assert_array_equal(source['rows'],rows)
                assert np.array_equal(source['noise'],noise) == (role==1)
            output[label] = dict(panel=paired(loss,masks), matched=frequency_match(table,rows,loss),
                                 exposure=exposure(rows,loss,noise,masks))
            print(label,output[label]['matched']['results'],flush=True)
    save(out/'controls.json',dict(analysis=output,folds=folds,protocol=sha(ROOT/'controls.md')))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('phase', choices=('fit','dev','controls'))
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    if psutil.virtual_memory().available < 4*1024**3:
        raise RuntimeError('Insufficient CPU memory')
    if args.phase == 'fit':
        fit(args.out)
    else:
        evaluate(args.out, args.phase)


if __name__ == '__main__':
    main()
