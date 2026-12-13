"""Paired row/Hilbert CPU generation, byte-level readback and factorial scores."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw

import cifar10_fm_hilbert as study
import cifar10_fm_endpoint_conditional as exact
import cifar10_fm_thumbnail as meter
import cifar10_fm_common_bands as bands
from cifar10_fm_five_budget_quality import ASSET, frequencies, kernel, mmd, sampled_effect
from cifar10_fm_sample_shards import generate
from cifar10_fm_hilbert import ARMS, SEEDS, bit, locked, read, save, sha
from rust_bpe_bytes import decode_rows


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def expand(name,book,ids):
    raw = np.frombuffer(b''.join(book[1][i] for i in ids),np.uint8)
    assert raw.shape==(3072,)
    if book[0] is not None:
        np.testing.assert_array_equal(decode_rows(book[0],[book[2][ids]],3072,256)[0],raw)
    rgb = study.inverse(raw,name)[0].copy()
    np.testing.assert_array_equal(study.scan(rgb,name)[0],raw)
    return rgb


def fresh(model,book,key):
    words = book[1]
    widths = np.array(list(map(len,words)))
    timing = {}
    def endpoint(scores,free,item,times):
        tick = perf_counter()
        logp,groups,lens,_ = exact.prepare(scores,widths,len(free))
        extra = 3072-len(free)*int(lens[0])
        dp = exact.suffix(groups,lens-lens[0],extra)
        ids = exact.exact_sample(logp,widths-lens[0],dp,extra,item['constraint_seed'])
        times['constraint_s'] = perf_counter()-tick
        tick = perf_counter()
        rgb = expand('hilbert',book,ids)
        times['decode_s'] = perf_counter()-tick
        return dict(failure=None,free_bytes=int(widths[free].sum()),score_sha256=digest(scores),
                    negative_log_mass=float(-dp[0,extra]),dp_bytes=dp.nbytes),ids,free,rgb
    def raw_fn(free,item,times):
        tick = perf_counter()
        rgb = expand('hilbert',book,free)
        times['decode_s'] = perf_counter()-tick
        return dict(failure=None,free_bytes=len(free)),free,free,rgb
    args = {'endpoint':endpoint} if len(words)>256 else {'raw_endpoint':raw_fn}
    record,hooks,weights = bit.forward_meter(model)
    try:
        status,ids,free,rgb = generate(model,words,None,[key],timings=timing,**args)[0]
    finally:
        for hook in hooks:
            hook.remove()
    if status['failure'] is not None:
        raise ValueError(status['failure'])
    assert len(record)==48 and len(ids)==key['bpe_length']
    work = sum(x['forward'] for j in range(0,48,3)
               for x in meter.convolution_terms(record[j:j+3],weights).values())
    return status | dict(timing=timing,forward=work),ids,free,rgb


def archived(seed,kind,i):
    _,path,panel = study.old_paths(seed,kind)
    old = panel['rows'][i]
    with np.load(path) as package:
        ids,free = package[f'ids_{i:02d}'],package[f'free_{i:02d}']
        prefix = 'bpe' if kind=='bpe' else 'rgb'
        rgb = package[f'{prefix}_{i:02d}']
    assert digest(rgb)==old['exact_sha256' if kind=='bpe' else 'rgb_sha256']
    return old | dict(origin=str(path)),ids,free,rgb


@torch.inference_mode()
def sample(out,seed):
    meta = locked(out)
    images = out/'images'
    images.mkdir(exist_ok=True)
    result = {}
    successes = 0
    for arm in ARMS:
        name,kind = arm.split('_')
        prefix = f'{seed}-{arm}'
        train = read(out/(prefix+'.json'))
        assert train['lock']==sha(out/'lock.json') and train['sha256']==sha(Path(train['path']))
        if kind=='bpe':
            book = study.vocab.table(out/(name+'.json'))
            assert meta['words'][name]==[w.hex() for w in book[1]]
        else:
            book = None,[bytes([i]) for i in range(256)]
        if name=='hilbert':
            model = study.prior.NATIVE_ENDPOINT(len(book[1]))
            model.load_state_dict(torch.load(train['path'],map_location='cpu',weights_only=True)['model'])
            model.eval()
        members,all_rgb,bundle = [],[],{}
        for i,key in enumerate(meta['roster'][arm]):
            try:
                status,ids,free,rgb = archived(seed,kind,i) if name=='row' else fresh(model,book,key)
                assert status['failure'] is None and len(ids)==len(free)==key['bpe_length']
                assert all(status.get(k,v)==v for k,v in key.items())
                assert min(ids)>=0 and max(ids)<len(book[1]) and min(free)>=0 and max(free)<len(book[1])
                assert sum(len(book[1][t]) for t in free)==status['free_bytes']
                if kind=='raw':
                    np.testing.assert_array_equal(ids,free)
                else:
                    assert np.isfinite(status['negative_log_mass'])
                np.testing.assert_array_equal(expand(name,book,ids),rgb)
                expected = 16*2*len(ids)*(936+1728+24*len(book[1]))
                assert status.get('forward',expected)==expected
                image = images/f'{prefix}-{i:02d}.png'
                Image.fromarray(rgb).save(image)
                with Image.open(image) as check:
                    np.testing.assert_array_equal(np.array(check),rgb)
                members.append(key | status | dict(forward=expected,rgb_sha256=digest(rgb),
                    png_sha256=sha(image),ids_sha256=digest(ids),free_sha256=digest(free)))
                bundle[f'ids_{i:02d}'],bundle[f'free_{i:02d}'] = ids,free
                all_rgb.append(rgb)
                successes += 1
            except (ValueError,AssertionError,RuntimeError,IndexError,FloatingPointError) as exc:
                members.append(key | dict(failure=repr(exc)))
        path = out/f'{prefix}-samples.npz'
        with path.open('xb') as fp:
            np.savez_compressed(fp,**bundle,rgb=np.array(all_rgb))
        result[arm] = dict(attempts=12,successes=len(all_rgb),sha256=sha(path),rows=members,
                           checkpoint=train['sha256'],reused=name=='row')
        print(seed,arm,len(all_rgb),sum(v.get('forward',0) for v in members),flush=True)
    save(out/f'{seed}-panel.json',dict(successes=successes,cells=result,lock=sha(out/'lock.json')))
    if successes!=48:
        raise ValueError('Incomplete panel, no replacements')


CONTRASTS = {'scan_raw':(-1,0,1,0),'scan_bpe':(0,-1,0,1),
             'row_gap':(-1,1,0,0),'hilbert_gap':(0,0,-1,1),'interaction':(1,-1,-1,1)}


def statistics(values,ref,labels):
    rng = np.random.default_rng(291203047)
    rw = frequencies(rng,labels,1999)
    gw = frequencies(rng,np.zeros(12),1999)
    point,draws,loo = [],[],[]
    for arm in ARMS:
        x = values[arm]
        point.append(mmd(x,ref))
        draws.append(sampled_effect(kernel(x,x),kernel(x,ref),gw,rw))
        loo.append([mmd(np.delete(x,i,0),ref) for i in range(12)]+
                   [mmd(x,ref[labels!=i]) for i in range(10)])
    return np.array(point),np.array(draws),np.array(loo)


def summarize(entry):
    point,draws,loo = entry
    contrasts = {}
    for name,coef in CONTRASTS.items():
        c = np.asarray(coef)
        effect = float(c@point)
        by_delete = c@loo
        contrasts[name] = dict(effect=effect,basic95=(2*effect-np.quantile(c@draws,[.975,.025])).tolist(),
                               leave_id=by_delete[:12].tolist(),leave_class=by_delete[12:].tolist())
    return dict(scores=dict(zip(ARMS,point.tolist())),contrasts=contrasts)


def collect(out,seed,arm,cell,board):
    archive = out/f'{seed}-{arm}-samples.npz'
    assert cell['successes']==cell['attempts']==12 and cell['sha256']==sha(archive)
    with np.load(archive) as stored:
        rgb = stored['rgb']
    for i,row in enumerate(cell['rows']):
        path = out/'images'/f'{seed}-{arm}-{i:02d}.png'
        assert row['failure'] is None and row['png_sha256']==sha(path)
        assert row['rgb_sha256']==digest(rgb[i])
        with Image.open(path) as image:
            np.testing.assert_array_equal(np.asarray(image),rgb[i])
            x = 155+82*i
            y = 32+88*(SEEDS.index(seed)*4+ARMS.index(arm))
            draw = ImageDraw.Draw(board)
            draw.text((x+26,6),str(i),fill='black')
            draw.text((5,y+28),f'{seed} {arm}',fill='black')
            board.paste(image.resize((80,80),Image.Resampling.NEAREST),(x,y))
    assert rgb.shape==(12,32,32,3)
    return rgb


@torch.inference_mode()
def score(out):
    lock = locked(out)
    _,ref,labels,roles = bit.truth()
    assert lock['dev']==roles['seen_diagnostic'] and lock['labels']==labels.tolist()
    assert all(sha(ASSET/k)==h for k,h in read(study.OLD/'inputs-lock.json')['feature_assets'].items())
    bands.controls()
    radius = read(bit.QC/'qualification.json')['coverage']['radius']
    model,processor = meter.model_assets()
    board = Image.new('RGB',(1144,736),'white')
    panels = {'ref':bands.split(ref)}
    for seed in SEEDS:
        manifest = read(out/f'{seed}-panel.json')
        assert manifest['lock']==sha(out/'lock.json') and manifest['successes']==48
        for arm in ARMS:
            cell = manifest['cells'][arm]
            assert cell['checkpoint']==read(out/f'{seed}-{arm}.json')['sha256']
            for row,key in zip(cell['rows'],lock['roster'][arm],strict=True):
                assert all(row[k]==v for k,v in key.items())
            panels[f'{seed}_{arm}'] = bands.split(collect(out,seed,arm,cell,board))
    board.save(out/'paired.png')
    arrays = {'labels':labels}
    results,coverage = {},{}
    for view in ('rgb','low','detail'):
        f = {k:meter.features(p[view],model,processor) for k,p in panels.items()}
        arrays.update({k+'_'+view:v for k,v in f.items()})
        if view=='rgb':
            with np.load(bit.QC/'controls.npz') as qc:
                np.testing.assert_array_equal(f['ref'],qc['true_ref_cls'])
            with np.load(study.OLD/'features.npz') as old:
                for seed in SEEDS:
                    for kind in ('raw','bpe'):
                        np.testing.assert_allclose(f[f'{seed}_row_{kind}'],old[f'36_{seed}_{kind}'],atol=2e-5,rtol=0)
            coverage = {k:meter.cover(v,f['ref'],radius) for k,v in f.items() if k!='ref'}
        entries = [statistics({a:f[f'{seed}_{a}'] for a in ARMS},f['ref'],labels) for seed in SEEDS]
        result = {str(seed):summarize(row) for seed,row in zip(SEEDS,entries,strict=True)}
        result['average'] = summarize([np.mean(pair,axis=0) for pair in zip(*entries,strict=True)])
        results[view] = result
        print(view, result['average']['scores'],result['average']['contrasts']['interaction']['effect'],flush=True)
    main = results['rgb']
    decision = dict(
        interaction=all(main[str(s)]['contrasts']['interaction']['effect']<=-.1 for s in SEEDS),
        upper=main['average']['contrasts']['interaction']['basic95'][1]<0,
        own=all(main[str(s)]['contrasts']['scan_bpe']['effect']<0 for s in SEEDS),
        coverage=all(coverage[f'{s}_hilbert_bpe']['covered']>=coverage[f'{s}_row_bpe']['covered'] for s in SEEDS))
    np.savez_compressed(out/'features.npz',**arrays)
    save(out/'report.json',dict(results=results,coverage=coverage,radius=radius,thresholds=decision,
         advance=all(decision.values()),lock=sha(out/'lock.json'),features=sha(out/'features.npz'),
         samples={str(s):sha(out/f'{s}-panel.json') for s in SEEDS},formal_read=False))


if __name__=='__main__':
    folder,phase = study.setup()
    if phase in ('sample291203','sample291204'):
        sample(folder,int(phase[6:]))
    elif phase=='score':
        score(folder)
    else:
        raise ValueError(phase)
