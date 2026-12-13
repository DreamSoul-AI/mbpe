"""Offline, clamped CPU diagnostic. The production generator has no dependency on this module."""
from pathlib import Path
from time import perf_counter
import json
import sys

import numpy as np
from PIL import Image
import torch

import cifar10_fm_hole_qualification as old
import cifar10_fm_exact_dispatch as rust
from cifar10_fm_hole_qualification import (archive, budget, digest, guard, PILOT,
                                            read, row, save, setup, sha)
from rust_bpe_bytes import decode_rows

PRIOR = Path('tmp/2026-12-13-cifar-hole-qualification/run-r01')
BOX = {'square':(12,20,12,20), 'wide':(14,18,8,24)}
VARIANTS = ('original','zero','white','flip')


def public_mask(box):
    a,b,c,d = BOX[box]
    m = np.zeros((32,32,3),bool)
    m[a:b,c:d] = True
    return row(m)


def cuts_of(mask):
    if mask.dtype!=bool or mask.shape!=(3072,) or mask.sum()!=192:
        raise ValueError('geometry')
    return np.r_[0,np.where(mask[:-1]!=mask[1:])[0]+1,3072]


def nslots(widths,n,length):
    if not 0 < n <= length:
        raise ValueError('short length')
    support = {0}
    for _ in range(n):
        support = {i+w for i in support for w in widths if i+w<=length}
    return length in support


def verify_assets():
    guard()
    a = read(PRIOR/'eligibility.json')
    assert sha(Path(old.native.__file__))==a['production_sha'] and sha(Path(PILOT.__file__))==a['pilot_sha']
    assert sha(Path(old.__file__))==read(PRIOR/'controls.json')['source']
    f = read(rust.ROOT/'run-r01/frozen.json')['assets']
    for p in (Path(rust.__file__),rust.DLL,Path(rust.exact.__file__)):
        assert sha(p)==f[str(p)]
    assert PILOT.STEPS==16
    return old.locked()


def fit_plan(folder):
    lock,book = verify_assets()
    fitted = budget.LOW/'inputs.npz'
    with np.load(fitted,allow_pickle=False) as data:
        rows = data['raw_fit']
    assert rows.shape==(80,3072) and rows.dtype==np.uint8
    assert [digest(PILOT.pixels(x)) for x in rows]==lock['fit']
    lengths = np.asarray(list(map(len,book[1])))
    plans,arrays = {},{}
    for box in BOX:
        mask = public_mask(box)
        cuts = cuts_of(mask)
        L, = set(int(j-i) for i,j in zip(cuts,cuts[1:]) if mask[i])
        tick = perf_counter()
        pieces = rows.reshape(-1,L)
        text = old.pack_text(pieces,256)
        enc = book[0].encode_batch(text,add_special_tokens=False)
        tokens = [e.ids for e in enc]
        np.testing.assert_array_equal(decode_rows(book[0],tokens,L,256),pieces)
        sizes = np.array(list(map(len,tokens)),np.int64)
        mean_round = (2*int(sizes.sum())+len(sizes))//(2*len(sizes))
        feasible = nslots(set(lengths.tolist()),mean_round,L)
        plans[str(L)] = dict(length=L,fragments=len(pieces),sum=int(sizes.sum()),mean=sizes.mean().item(),
                             requested=mean_round,slots=mean_round if feasible else L,fallback=not feasible,
                             fit_s=perf_counter()-tick)
        arrays[box] = sizes.reshape(80,-1)
    archive(folder/'fit.npz',arrays)
    save(folder/'fit.json',dict(plan=plans,counts=sha(folder/'fit.npz'),fit_hashes=lock['fit'],
         source=str(fitted),codebook=sha(budget.WORDS),protocol=sha(folder.parent/'protocol.md'),
         dll=sha(rust.DLL),torch=torch.__version__,numpy=np.__version__,python=sys.version))
    print(plans)


def layout(visible,mask,book,arm,plan):
    cuts = cuts_of(mask)
    if visible.dtype!=np.uint8 or visible.shape!=(2880,) or arm not in ('raw','bpe'):
        raise ValueError('visible bytes or arm')
    chunks,select = [],[]
    at = 0
    for i,j in zip(cuts,cuts[1:]):
        width = int(j-i)
        if mask[i]:
            n = width if arm=='raw' else plan[str(width)]['slots']
            segment = np.zeros(n,dtype=np.int64)
        else:
            segment = old.encode(book,visible[at:at+width],arm)
            at += width
        chunks.append(segment)
        select.append(np.full(len(segment),mask[i],bool))
    assert at==len(visible)
    return cuts,np.array(list(map(len,chunks))),np.concatenate(chunks),np.concatenate(select)


def unpack(ids,parts,cuts,mask,words,known_only=False):
    # Never use pinned RGB as an output buffer. No token may run into the next segment.
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or np.any((ids<0)|(ids>=len(words))):
        raise ValueError('invalid token')
    if not np.array_equal(cuts_of(mask),cuts):
        raise ValueError('crossing boundary')
    if len(cuts)!=len(parts)+1 or (parts<=0).any() or sum(parts)!=len(ids):
        raise ValueError('truncated')
    raw = bytearray()
    at = 0
    for n,i,j in zip(parts,cuts[:-1],cuts[1:],strict=True):
        if not (known_only and mask[i]):
            data = b''.join(words[k] for k in ids[at:at+n])
            if len(data)!=j-i:
                raise ValueError('crossing boundary')
            raw.extend(data)
        at += n
    return np.frombuffer(raw,np.uint8)


def draw_gap(dispatch,logits,widths,length,seed):
    if not 0<len(logits)<=length:
        raise ValueError('short length')
    logp,group,lens,_ = rust.exact.prepare(logits,widths,len(logits))
    if lens[0]!=1:
        raise ValueError('no literal')
    extra = length-len(logits)
    dp,used = dispatch.suffix(group,lens-1,extra)
    if not used:
        raise RuntimeError('Rust path required')
    sampled = rust.exact.exact_sample(logp,widths-1,dp,extra,int(seed))
    if widths[sampled].sum()!=length:
        raise ValueError('gap length')
    return sampled,float(dp[0,-1]),dp.nbytes


def rejects(dispatch,book):
    table = book[1]
    names = {}
    def check(name,fn,match):
        try:
            fn()
        except ValueError as exc:
            assert match in str(exc)
            names[name]=str(exc)
            return
        raise AssertionError(name)
    widths = np.array([1,3])
    check('short',lambda:draw_gap(dispatch,np.zeros((3,2)),widths,2,1),'short')
    check('empty_row',lambda:draw_gap(dispatch,np.full((2,2),-np.inf),widths,2,1),'empty')
    check('zero_support',lambda:draw_gap(dispatch,np.zeros((2,2)),widths,3,1),'zero mass')
    check('no_finite_path',lambda:draw_gap(dispatch,np.array([[-np.inf,0.]]),widths,1,1),'zero mass')
    mask = public_mask('square')
    cuts = cuts_of(mask)
    ids = np.zeros(3072,np.int64)
    parts = np.diff(cuts)
    check('truncated',lambda:unpack(ids[:-1],parts,cuts,mask,table),'truncated')
    check('illegal',lambda:unpack(ids-1,parts,cuts,mask,table),'invalid')
    # A two-byte token straddles the first cut but the global length remains 3072.
    crossing = ids[:-1].copy()
    crossing[cuts[1]-1] = next(i for i,w in enumerate(table) if len(w)==2)
    reduced = parts.copy()
    reduced[1] -= 1
    assert sum(len(table[i]) for i in crossing)==3072
    check('straddle',lambda:unpack(crossing,reduced,cuts,mask,table),'crossing')
    check('wrong_geometry',lambda:unpack(ids,parts,cuts+1,mask,table),'crossing')
    # Literal-only plan remains usable, including a one-byte toy run.
    lengths = np.array(list(map(len,table)))
    for n in (1,48,96):
        seq,_,_ = draw_gap(dispatch,np.zeros((n,len(table))),lengths,n,23)
        assert (seq<256).all()
    return names


def generate(visible,mask,book,arm,plan,model,dispatch,flow_seed,constraint_seed,repeat):
    """No target, old total length, photo ID, or teacher features enter this interface."""
    guard()
    start = perf_counter()
    cuts,parts,fixed,mutable = layout(visible,mask,book,arm,plan)
    classes = model.head.out_channels
    assert classes==(256 if arm=='raw' else 1280)
    words = book[1][:classes]
    widths = np.asarray(list(map(len,words)),np.int64)
    m,n = int(mutable.sum()),len(fixed)
    allowed = torch.from_numpy(mutable)
    pin = torch.from_numpy(fixed)
    seed = flow_seed+10000*repeat
    rng = torch.Generator().manual_seed(seed)
    state = pin.clone()
    state[allowed] = torch.randint(classes,(m,),generator=rng)
    active = torch.ones((1,n),dtype=torch.bool)
    states = [state.numpy().copy()]
    rng_states = [rng.get_state().numpy()]
    masks,hashes,paid,known_hash = [],[],[],[]
    z,dp_seeds,sizes = [],[],[]
    def measure(layer,args,out):
        assert args[0].shape[2]==n and out.shape==(1,layer.out_channels,n)
        paid.append(2*n*layer.weight.numel())
    def pinned():
        if not torch.equal(state[~allowed],pin[~allowed]):
            raise AssertionError('observations changed before clamping')
        state[~allowed] = pin[~allowed]
        data = unpack(state.numpy(),parts,cuts,mask,words,known_only=True)
        np.testing.assert_array_equal(data,visible)
        known_hash.append(digest(data))
    hooks = [layer.register_forward_hook(measure) for layer in (model.input,model.body,model.head)]
    forward = sample = dp_time = 0.
    times = torch.arange(16,dtype=torch.float32)/16
    ready = perf_counter()
    try:
        pinned()
        for step in range(16):
            tick = perf_counter()
            scores = model(state[None],times[step:step+1],active)[0].T
            forward += perf_counter()-tick
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite logits')
            hashes.append(digest(scores.numpy()))
            tick = perf_counter()
            refresh = torch.zeros(n,dtype=torch.bool)
            refresh[allowed] = torch.rand(m,generator=rng)<1/(16-step)
            masks.append(refresh.numpy().copy())
            if step==15:
                assert torch.equal(refresh,allowed)
                last = scores[allowed].numpy().copy()
            if step==15 and arm=='bpe':
                at = 0
                for k,(i,j) in enumerate(zip(cuts,cuts[1:])):
                    if mask[i]:
                        count = int(parts[k])
                        key = int(np.random.SeedSequence([constraint_seed,repeat,len(z)]).generate_state(1)[0])
                        point = perf_counter()
                        ids,logz,space = draw_gap(dispatch,last[at:at+count],widths,int(j-i),key)
                        dp_time += perf_counter()-point
                        state[allowed.nonzero().ravel()[at:at+count]] = torch.from_numpy(ids)
                        dp_seeds.append(key)
                        sizes.append(space)
                        z.append(logz)
                        at += count
                assert at==m and len(z)==len(set(dp_seeds))
            elif refresh.any():
                state[refresh] = torch.multinomial(scores[refresh].softmax(1),1,generator=rng).ravel()
            sample += perf_counter()-tick
            pinned()
            states.append(state.numpy().copy())
            rng_states.append(rng.get_state().numpy())
    finally:
        for hook in hooks:
            hook.remove()
    assert len(paid)==48
    conv = np.asarray(paid).reshape(16,3)
    np.testing.assert_array_equal(conv,np.tile(list(old.counts(model,n).values()),(16,1)))
    check = perf_counter()
    seq = state.numpy()
    raw = unpack(seq,parts,cuts,mask,words)
    if arm=='bpe':
        np.testing.assert_array_equal(decode_rows(book[0],[book[2][seq]],3072,256)[0],raw)
    else:
        z = [0.0]*int(mask[cuts[:-1]].sum())
    rgb = PILOT.pixels(raw).copy()
    np.testing.assert_array_equal(row(rgb),raw)
    np.testing.assert_array_equal(row(rgb)[~mask],visible)
    end = perf_counter()
    states = np.stack(states)
    trace = dict(visible=visible,mask=mask,cuts=cuts,parts=parts,mutable=mutable,
                 states=states,refresh=np.stack(masks),t=times.numpy(),rng=np.stack(rng_states),
                 conv=conv,rgb=rgb,last=last,scores_sha=np.array(hashes),seed=np.array(seed),
                 dp_seed=np.array(dp_seeds,np.int64),logz=np.array(z),active=active.numpy(),
                 known_sha=np.array(known_hash),expanded=np.stack([widths[states[:,mutable]].sum(1)]).ravel())
    account = dict(arm=arm,flow_seed=seed,constraint_seed=constraint_seed,repeat=repeat,classes=classes,
                   slots=n,known=n-m,unknown=m,parts=parts.tolist(),positions=16*n,nfe=16,
                   refresh=trace['refresh'].sum(1).tolist(),updates=int(trace['refresh'].sum()),
                   changed=int((states[1:]!=states[:-1]).sum()),last_draws=m,flop=int(conv.sum()),
                   head=int(conv[:,2].sum()),dp_cells=sum(sizes)//8,dp_seeds=dp_seeds,logz=z,
                   known_mismatch=0,bytes=len(raw),rgb_sha=digest(rgb),
                   timing_s=dict(prepare=ready-start,model=forward,draw_excluding_dp=sample-dp_time,
                                 exact_endpoint=dp_time,decode= end-check,total_with_checks=end-start))
    return trace,account


def interpolation(visible,box):
    mask = public_mask(box)
    raw = np.zeros(3072,np.uint8)
    raw[~mask] = visible
    rgb = PILOT.pixels(raw).astype(np.int64)
    a,b,c,d = BOX[box]
    gap = d-c+1
    for j in range(1,gap):
        rgb[a:b,c-1+j] = ((gap-j)*rgb[a:b,c-1]+j*rgb[a:b,d]+gap//2)//gap
    rgb = rgb.astype(np.uint8)
    np.testing.assert_array_equal(row(rgb)[~mask],visible)
    return rgb


def write_png(path,rgb):
    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
    with path.open('xb') as f:
        Image.fromarray(rgb).save(f,format='PNG')
    with Image.open(path) as f:
        assert f.mode=='RGB'
        np.testing.assert_array_equal(np.asarray(f),rgb,strict=True)


def photo(lock,i):
    assert i in (0,2,4,6)
    with Image.open(old.PHOTOS/f'reference_0-{i:02d}.png') as f:
        assert f.mode=='RGB'
        arr = np.asarray(f).copy()
    assert arr.shape==(32,32,3) and digest(arr)==lock['ref'][i]
    np.testing.assert_array_equal(PILOT.pixels(row(arr)),arr)
    return arr


def request(folder,name,visible,mask,book,arm,plan,model,dispatch,identity,repeat=0):
    # Deliberately strip the archived unconditional number of slots.
    try:
        trace,cost = generate(visible,mask,book,arm,plan,model,dispatch,
                              identity['flow_seed'],identity['constraint_seed'],repeat)
        archive(folder/(name+'.npz'),trace)
        write_png(folder/(name+'.png'),trace['rgb'])
        cost.update(identity=identity['identity'],npz_sha=sha(folder/(name+'.npz')),failure=None)
        save(folder/(name+'.json'),cost)
        print(name,cost['flop'],cost['updates'],flush=True)
        return trace,cost
    except Exception as exc:
        save(folder/(name+'-failed.json'),dict(identity=identity['identity'],failure=repr(exc)))
        raise


def regression(lock,book,models):
    prior = read(PRIOR/'eligibility.json')
    assert sha(PRIOR/'native.npz')==prior['tensors']
    checks = {}
    with np.load(PRIOR/'native.npz') as before:
        for arm,model in models.items():
            words = book[1][:model.head.out_channels]
            keys = lock['identities'][:2]
            reach = PILOT.reachability(np.array(list(map(len,words))),max(k['bpe_length'] for k in keys)) if arm=='bpe' else None
            for i,key in enumerate(keys):
                tag = f'{arm}_{i}'
                states = []
                hook = model.register_forward_pre_hook(lambda _,a:states.append(a[0][0].numpy().copy()))
                extra = {}
                endpoint = budget.bpe_endpoint(words,book,reach,key,extra) if arm=='bpe' else None
                try:
                    status,ids,_,rgb = old.native.generate(model,words,None,[key],timings={},endpoint=endpoint)[0]
                finally:
                    hook.remove()
                assert status['failure'] is None
                np.testing.assert_array_equal(states,before[tag+'_states'])
                outputs = {'raw':(ids,rgb)} if arm=='raw' else {
                    'exact':(ids,rgb),'reach':(extra['reach_ids'],extra['reach_rgb'])}
                for name,(tokens,img) in outputs.items():
                    idx = tag+'_'+name
                    np.testing.assert_array_equal(tokens,before[idx+'_ids'])
                    np.testing.assert_array_equal(img,before[idx+'_rgb'])
                    checks[idx] = dict(tokens=digest(tokens),rgb=digest(img),states=digest(np.stack(states)))
    return checks


def qualify(folder,lock,book,plan,models,dispatch):
    examples = []
    failures = rejects(dispatch,book)
    controls = regression(lock,book,models)
    save(folder/'preflight.json',dict(rejections=failures,literal=[1,48,96],regression=controls))
    mask = public_mask('square')
    for i in (0,2):
        rgb = photo(lock,i)
        write_png(folder/f'interpolation-{i}.png',interpolation(row(rgb)[~mask],'square'))
        for arm,model in models.items():
            for variant in VARIANTS:
                altered = rgb.copy()
                if variant=='flip':
                    altered[11,12,0] ^= 1
                if variant in ('zero','white'):
                    altered[12:20,12:20] = 0 if variant=='zero' else 255
                visible = row(altered)[~mask].copy()
                trace,cost = request(folder,f'{arm}-{i}-{variant}',visible,mask,book,arm,plan,
                                     model,dispatch,lock['identities'][i//2])
                if variant=='original':
                    original = trace
                    examples.append(dict(index=i,photo=digest(rgb),cost=cost))
                elif variant=='flip':
                    assert not np.array_equal(original['states'][0],trace['states'][0])
                    assert trace['scores_sha'][0]!=original['scores_sha'][0]
                else:
                    assert trace.keys()==original.keys()
                    for k in trace:
                        np.testing.assert_array_equal(trace[k],original[k],strict=True)
    assert len(examples)==4 and all(x['cost']['known_mismatch']==0 for x in examples)
    return dict(passed=4,total=4,replays=16,requests=examples,preflight=sha(folder/'preflight.json'))


def metrics(rgb,truth,mask):
    diff = row(rgb)[mask].astype(np.int32)-row(truth)[mask].astype(np.int32)
    assert diff.shape==(192,)
    return dict(absolute=int(np.abs(diff).sum()),squared=int((diff**2).sum()),denominator=192,
                mae=float(np.abs(diff).mean()),rmse=float(np.sqrt(np.mean(diff**2))))


def matching(work):
    for b in range(1,11):
        r = (2*b*work['bpe']+work['raw'])//(2*work['raw'])
        if 1<=r<=40 and 50*abs(work['raw']*r-work['bpe']*b)<=work['bpe']*b:
            return {'raw':r,'bpe':b}
    return None


def work_plan(visible,mask,book,plan,models):
    work = {}
    for arm,model in models.items():
        _,_,x,_ = layout(visible,mask,book,arm,plan)
        work[arm] = int(16*sum(old.counts(model,len(x)).values()))
    return dict(work=work,counts=matching(work))


def evaluate(folder,lock,book,plan,models,dispatch,phase):
    root = folder.parent
    box = 'wide' if phase=='wide' else 'square'
    mask = public_mask(box)
    plans = {}
    for i in (4,6):
        visible = row(photo(lock,i))[~mask].copy()
        plans[str(i)] = work_plan(visible,mask,book,plan,models)
    save(folder/'work.json',plans)
    if phase=='matched':
        assert read(root/'square/work.json')==plans
        prior = read(root/'square/results.json')
        assert prior['source']==sha(Path(__file__)) and prior['failed']==0
    summary = {}
    for i in (4,6):
        key = str(i)
        truth = photo(lock,i)
        visible = row(truth)[~mask].copy()
        anchor = interpolation(visible,box)
        if phase!='matched':
            write_png(folder/f'interpolation-{i}.png',anchor)
        group = dict(image_hash=digest(truth),visible_hash=digest(visible),mask_sha=digest(mask),
                     interpolation=metrics(anchor,truth,mask))
        counts = plans[key]['counts'] if phase=='matched' else {'raw':1,'bpe':1}
        if counts is None:
            summary[key] = dict(status='no budget match',plan=plans[key])
            continue
        for arm,model in models.items():
            trials = []
            for repeat in range(counts[arm]):
                name = f'{arm}-{i}-'+('original' if repeat==0 else f'r{repeat:02d}')
                if repeat==0 and phase=='matched':
                    cost = read(root/'square'/(name+'.json'))
                    file = root/'square'/(name+'.npz')
                    assert sha(file)==cost['npz_sha']
                    with np.load(file) as data:
                        rgb = data['rgb']
                    assert digest(rgb)==cost['rgb_sha']
                    assert cost['npz_sha']==prior['summary'][key][arm]['trials'][0]['npz']
                else:
                    trace,cost = request(folder,name,visible,mask,book,arm,plan,
                                         model,dispatch,lock['identities'][i//2],repeat)
                    rgb = trace['rgb']
                assert cost['flop']==plans[key]['work'][arm]
                np.testing.assert_array_equal(row(rgb)[~mask],visible)
                trials.append(dict(name=name,work=cost['flop'],calls=cost['nfe'],npz=cost['npz_sha'],
                                   slots=cost['slots'],updates=cost['updates'],**metrics(rgb,truth,mask)))
            group[arm] = dict(trials=trials,count=len(trials),work=sum(t['work'] for t in trials),
                              calls=sum(t['calls'] for t in trials),
                              mae=sum(t['absolute'] for t in trials)/(len(trials)*192))
        group['bpe_minus_raw'] = group['bpe']['mae']-group['raw']['mae']
        group['bpe_minus_anchor'] = group['bpe']['mae']-group['interpolation']['mae']
        group['work_ratio'] = group['raw']['work']/group['bpe']['work']
        if phase=='matched':
            assert abs(group['work_ratio']-1)<=.02
        group['passes'] = group['bpe_minus_raw']<0 and group['bpe_minus_anchor']<0
        summary[key] = group
    return dict(summary=summary,phase=phase,box=BOX[box],failed=0,
                both_pass=all(s.get('passes',False) for s in summary.values()),
                total=sum(s[a]['count'] for s in summary.values() for a in models if a in s))


def launch(root,phase):
    lock,book = verify_assets()
    fit = read(root/'fit.json')
    assert fit['counts']==sha(root/'fit.npz') and fit['protocol']==sha(root.parent/'protocol.md')
    assert fit['fit_hashes']==lock['fit'] and fit['codebook']==sha(budget.WORDS)
    assert fit['dll']==sha(rust.DLL)
    dispatch = rust.Dispatch()
    models,meta = {},{}
    for arm in ('raw','bpe'):
        models[arm],meta[arm] = old.load_arm(arm,lock)
    folder = root/phase
    folder.mkdir(exist_ok=False)
    if phase=='gate':
        results = qualify(folder,lock,book,fit['plan'],models,dispatch)
    elif phase in ('square','wide','matched'):
        gate = read(root/'gate'/'results.json')
        assert gate['passed']==gate['total']==4 and gate['fit']==sha(root/'fit.json')
        assert gate['weights']==meta
        results = evaluate(folder,lock,book,fit['plan'],models,dispatch,phase)
    else:
        raise ValueError('phase')
    save(folder/'results.json',dict(**results,weights=meta,fit=sha(root/'fit.json'),source=sha(Path(__file__))))
    print('complete',phase,flush=True)


if __name__=='__main__':
    with torch.inference_mode():
        out,phase = setup()
        if phase=='fit':
            fit_plan(out)
        else:
            launch(out,phase)
