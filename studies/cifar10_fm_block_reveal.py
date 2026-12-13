"""Public 4x4 reveal clock with matched scatter and a 256-class sparse head."""
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F

import cifar10_fm_visible_mask as base
from cifar10_fm_visible_mask import (SIZE, MASK, PAD, TRUNK, HEAD, scan, inverse, setup,
    read, sha, save, guard, archive, write_rows, detached, pack_text)

OLD = Path('tmp/2026-12-13-cifar-visible-mask/run-r01')
MODES = ('block','scatter')
ARMS = ('runs','bpe')
COUNT = 192


def make_clock(i, p):
    n = (64,1024)[p]
    order = np.random.default_rng([131214,i,p]).permutation(n)
    rank = (np.argsort(order)//(n//16)).astype(np.uint8)
    side = (8,32)[p]
    pixels = rank.reshape(side,side).repeat(32//side,0).repeat(32//side,1)
    return scan(np.repeat(pixels[:,:,None],3,axis=2),'row')[0]


def prepare(out):
    data = base.load_inputs(OLD)
    prior = read(OLD/'binding.json')
    assert not prior['formal'] and read(OLD/'probe.json')['weights']==sha(OLD/'weights.npz')
    clock = np.array([[make_clock(i,p) for i in range(100)] for p in range(2)])
    assert clock.shape==(2,100,SIZE)
    assert all(np.array_equal(np.bincount(c),np.full(16,COUNT)) for c in clock.reshape(-1,SIZE))
    assert np.all(np.ptp(clock.reshape(2,100,1024,3),axis=-1)==0)
    blocks = inverse(clock[0],'row').reshape(100,8,4,8,4,3)
    assert not np.ptp(blocks,axis=(2,4,5)).any()
    archive(out/'clock.npz',dict(clock=clock,pairs=data['pairs']))
    save(out/'lock.json',dict(protocol=sha(out.parent/'protocol.md'),clock=sha(out/'clock.npz'),
        old_sources={name:sha(OLD/name) for name in ('inputs.npz','binding.json','report.json','weights.npz')},
        helper=sha(Path(base.__file__)),dictionary=prior['dictionary'],fit=prior['fit'],dev=prior['dev'],
        torch=torch.__version__,numpy=np.__version__,formal=False,optimizer_steps=0))
    print(clock.shape,data['pairs'][40:46],flush=True)


def retrieve(out):
    lock = read(out/'lock.json')
    assert sha(Path(base.__file__))==lock['helper'] and sha(out.parent/'protocol.md')==lock['protocol']
    assert all(sha(OLD/n)==v for n,v in lock['old_sources'].items())
    assert sha(out/'clock.npz')==lock['clock']
    with np.load(out/'clock.npz') as z:
        return z['clock'],z['pairs']


class TimedCodec(base.Codec):
    def pack(self, visible, seen, arm):
        """Hot path omits the reference decoder check. The audit compares both paths."""
        if (visible.dtype!=np.uint8 or seen.dtype!=bool or seen.shape!=(SIZE,)
                or visible.shape!=(int(seen.sum()),) or arm not in ARMS):
            raise ValueError('Invalid visible payload')
        if arm=='runs' or not len(visible):
            return self.encode(visible,seen,arm)
        cuts = base.runs(seen)
        left = cuts[:-1]
        mask_runs = left[~seen[left]]
        begin = left[seen[left]]
        lengths = np.diff(cuts)[seen[left]]
        joined = pack_text(visible[None],256)[0]
        offsets = np.r_[0,lengths.cumsum()]
        segments = [joined[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
        pieces = self.rust.encode_batch(segments,add_special_tokens=False)
        ids = self.remap[np.concatenate([e.ids for e in pieces])]
        widths = self.length[ids]
        counts = np.array([len(e) for e in pieces])
        if not np.array_equal(np.add.reduceat(widths,np.r_[0,counts.cumsum()[:-1]]),lengths):
            raise ValueError('Crossed a boundary')
        starts = np.r_[0,widths.cumsum()[:-1]] + np.repeat(begin-offsets[:-1],counts)
        merged = np.sort(np.r_[mask_runs,starts])
        grid = np.full(SIZE,MASK,dtype=np.int64)
        grid[starts] = ids
        return np.column_stack((grid[merged],merged,np.diff(np.r_[merged,SIZE]))).astype(np.int16)


def advance(public, clock, step, values):
    if (public.dtype!=np.int16 or public.shape!=clock.shape or values.dtype!=np.uint8
            or values.shape!=(len(public),COUNT) or not np.array_equal(public>=0,clock<step)
            or not np.all((clock==step).sum(1)==COUNT)):
        raise ValueError('Invalid step or leaked future')
    public[clock==step] = values.flatten()
    if not np.array_equal(public>=0,clock<=step):
        raise ValueError('Wrong write set')


def streams(out):
    clock,pairs = retrieve(out)
    data = base.load_inputs(OLD)
    codec = TimedCodec()
    records,parts = [],[]
    offsets = np.empty((2,16,100,2,2),np.int64)
    pos = 0
    pair_of = np.argsort(pairs.ravel())//2
    for p,mode in enumerate(MODES):
        for a,arm in enumerate(ARMS):
            public = np.full((100,SIZE),-1,np.int16)
            for step in range(16):
                guard()
                for i,row in enumerate(data['rows']):
                    seen = clock[p,i]<step
                    payload = public[i,seen].astype(np.uint8)
                    state = codec.pack(payload,seen,arm)
                    # Independent original Rust segment decode and future-flipped serialization.
                    fake = row.copy()
                    fake[~seen] ^= 255
                    base.check_counterfactual(state,codec.encode(fake[seen],seen,arm))
                    np.testing.assert_array_equal(public[i],codec.unpack(state,seen,arm))
                    assert np.array_equal(payload,row[seen])
                    offsets[p,step,i,a] = pos,pos+len(state)
                    pos += len(state)
                    parts.append(state)
                    records.append(dict(mode=mode,arm=arm,image=i,role='fit' if i<80 else 'dev',
                        pair=int(pair_of[i]),step=step,seen=int(seen.sum()),remaining=SIZE-(step+1)*COUNT,
                        readout=COUNT,mask_slots=int(np.count_nonzero(state[:,0]==MASK)),effective=len(state),
                        public_sha=sha256(state.tobytes()).hexdigest(),cf_equal=1))
                values = data['rows'][clock[p]==step].reshape(100,COUNT)
                advance(public,clock[p],step,values)
            np.testing.assert_array_equal(inverse(public.astype(np.uint8),'row'),data['rgb'],strict=True)
            print(mode,arm,pos,flush=True)
    sizes = np.diff(offsets,axis=-1)[...,0]
    for rec in records:
        p,a = MODES.index(rec['mode']),ARMS.index(rec['arm'])
        paid = int(max(sizes[p,rec['step'],pairs[rec['pair']],a]))
        rec.update(paid=paid,pad=paid-rec['effective'],trunk=paid*TRUNK,head=COUNT*HEAD)
    archive(out/'states.npz',dict(offsets=offsets,states=np.concatenate(parts)))
    write_rows(out/'per-image.csv',records)
    save(out/'streams.json',dict(states=sha(out/'states.npz'),images=sha(out/'per-image.csv'),
        rows=len(records),full_reconstructions=400,rejected=base.negative_controls(codec),
        mismatches=0))


def route_step(states,grid,ticks,step):
    # Build the physical owner map once. Never materialize queries for later ticks.
    length = max(map(len,states))
    table = torch.zeros((2,length,3),dtype=torch.long)
    table[:,:,0]=PAD
    for i,state in enumerate(states):
        table[i,:len(state)] = torch.from_numpy(state)
    ids,starts,widths = table.unbind(-1)
    active = ids!=PAD
    if (not torch.equal(starts,(widths.cumsum(1)-widths)*active)
            or not torch.all(widths.sum(1)==SIZE) or not torch.equal(active,widths>0)):
        raise ValueError('Bad coordinates')
    owner = torch.repeat_interleave(torch.arange(ids.numel()),widths.flatten(),output_size=2*SIZE)
    times = torch.from_numpy(ticks).flatten()
    if not torch.equal(ids.flatten()[owner]==MASK,times>=step):
        raise ValueError('Visible set differs from clock')
    here = torch.where(times==step)[0]
    if len(here)!=2*COUNT or int((here<SIZE).sum())!=COUNT:
        raise ValueError('Wrong reveal count')
    selected = owner[here]
    delta = here%SIZE-starts.flatten()[selected]
    if (delta<0).any() or (delta>=widths.flatten()[selected]).any():
        raise ValueError('Offset outside mask')
    position = torch.cat((grid[starts],widths.unsqueeze(2).float()/SIZE),dim=2)
    query = torch.cat((grid[here%SIZE],(delta.float()/SIZE).unsqueeze(1)),dim=1)
    return ids,active,owner,here,selected,position,query


def frozen_model():
    model = base.model256()
    with np.load(OLD/'weights.npz') as f:
        for name,x in model.state_dict().items():
            np.testing.assert_array_equal(detached(x),f[name],strict=True)
    return model


def input_states(codec,public,ticks,step,arm):
    seen = ticks<step
    return [codec.pack(x[m].astype(np.uint8),m,arm) for x,m in zip(public,seen,strict=True)]


def compare_full(path,model,codec,arm,step,rows,ticks,r,grid,scores,targets,loss,h):
    snap = {k:detached(v) for k,v in zip(
        ('ids','active','owner','missing','selected','slot_pos','query_pos'),r,strict=True)}
    snap.update({'grad_'+k:detached(v.grad) for k,v in model.named_parameters()})
    snap.update(scores=detached(scores),targets=detached(targets),loss=detached(loss),
                grad_h=detached(h.grad))
    fake = rows.copy()
    fake[ticks>=step] ^= 255
    alt = route_step(input_states(codec,fake,ticks,step,arm),grid,ticks,step)
    assert all(torch.equal(x,y) for x,y in zip(alt,r,strict=True))
    with torch.no_grad():
        cf = base.query(model,base.hidden(model,alt,step),alt)
        assert torch.equal(cf,scores)
    model.zero_grad(set_to_none=True)
    full_h = base.hidden(model,r,step)
    full_h.retain_grad()
    full = base.query(model,full_h,r,dense=True)
    ce = F.cross_entropy(full,targets,reduction='sum')/(2*COUNT)
    ce.backward()
    errors = {}
    for k,x,y in [('scores',scores,full),('loss',loss,ce),('hidden',h.grad,full_h.grad)]+[
            (name,torch.from_numpy(snap['grad_'+name]),v.grad) for name,v in model.named_parameters()]:
        torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-5)
        errors[k] = float((x.detach()-y.detach()).abs().max())
    if step==8:
        archive(path,snap)
    return errors


def rejection(codec,grid,ticks):
    blank = np.full((2,SIZE),-1,np.int16)
    first = input_states(codec,blank,ticks,0,'bpe')
    leaky = blank.copy()
    leaky[0,0] = 0
    bad = ticks.copy()
    bad[bad==0] = 1
    rejected = {}
    for key,fn in {
            'reveal_again':lambda:route_step(first,grid,ticks,1),
            'empty_selection':lambda:route_step(first,grid,bad,0),
            'future_present':lambda:advance(leaky,ticks,0,np.zeros((2,COUNT),np.uint8)),
            'short_write':lambda:advance(blank,ticks,0,np.zeros((2,COUNT-1),np.uint8)),
            'extra_answer':lambda:codec.pack(np.ones(SIZE,np.uint8),ticks[0]==0,'bpe')
    }.items():
        try:
            fn()
        except ValueError as e:
            rejected[key]=str(e)
        else:
            raise AssertionError(key)
    return rejected


def probe(out):
    clock,pairs = retrieve(out)
    data = base.load_inputs(OLD)
    assert sha(out/'states.npz')==read(out/'streams.json')['states']
    with np.load(out/'states.npz') as f:
        offsets,flat = f['offsets'],f['states']
    codec,model,grid = TimedCodec(),frozen_model(),base.coordinates()
    rejected = rejection(codec,grid,clock[0,pairs[0]])
    records,errors,events = [],{},[]
    (out/'probes').mkdir()
    def count(module,args,result):
        events.append((args[0].shape,result.shape,module.weight.numel()))
    hooks = [m.register_forward_hook(count) for m in (model.input,model.body,model.head)]
    pred = np.zeros((2,2,100,SIZE),np.uint8)
    for p,mode in enumerate(MODES):
        for k,pair in enumerate(pairs):
            guard()
            source = data['rows'][pair]
            ticks = clock[p,pair]
            public = np.full_like(source,-1,dtype=np.int16)
            for step in range(16):
                for j in range(2):
                    a = (k+step+p+j)%2
                    arm = ARMS[a]
                    events.clear()
                    model.zero_grad(set_to_none=True)
                    begin = perf_counter()
                    states = input_states(codec,public,ticks,step,arm)
                    cut = perf_counter()
                    r = route_step(states,grid,ticks,step)
                    routed = perf_counter()
                    h = base.hidden(model,r,step)
                    if k in (0,40):
                        h.retain_grad()
                    trunk = perf_counter()
                    scores = base.query(model,h,r)
                    head = perf_counter()
                    targets = torch.from_numpy(source).flatten()[r[3]].long()
                    loss = F.cross_entropy(scores,targets,reduction='sum')/(2*COUNT)
                    loss.backward()
                    backward = perf_counter()
                    guess = scores.detach().argmax(1).byte().reshape(2,COUNT).numpy()
                    check = public.copy()
                    advance(check,ticks,step,guess)
                    end = perf_counter()
                    L = max(map(len,states))
                    assert [tuple(x) for x,_,_ in events]==[(2,13,L),(2,24,L),(1,24,384)]
                    assert [tuple(x) for _,x,_ in events]==[(2,24,L),(2,24,L),(1,256,384)]
                    charges = [6*b*n*w for _,(b,_,n),w in events]
                    assert sum(charges)==2*L*TRUNK+2*COUNT*HEAD
                    assert all(torch.isfinite(v.grad).all() for v in model.parameters())
                    assert torch.isfinite(scores).all() and not torch.count_nonzero(model.embedding.weight.grad[PAD])
                    for state,(b,e) in zip(states,offsets[p,step,pair,a],strict=True):
                        np.testing.assert_array_equal(state,flat[b:e])
                    assert np.array_equal(check[ticks<step],source[ticks<step])
                    assert np.all(check[ticks>step]==-1)
                    pred[p,a,pair[0],ticks[0]==step]=guess[0]
                    pred[p,a,pair[1],ticks[1]==step]=guess[1]
                    assert np.array_equal(r[3].numpy(),np.flatnonzero(ticks==step))
                    layout = h.detach().transpose(1,2).reshape(-1,24)
                    records.append(dict(mode=mode,role='fit' if k<40 else 'dev',pair=k,step=step,
                        arm=arm,first=int(j==0),paid=2*L,remaining=2*SIZE-(step+1)*384,
                        effective=sum(map(len,states)),H=384,trunk=sum(charges[:2]),head=charges[2],
                        full_missing_head=(16-step)*384*HEAD,ce=float(loss.detach()),
                        layout_copy=0 if layout.data_ptr()==h.data_ptr() else layout.numel(),
                        owner_entries=2*SIZE,selected_rows=384,scatter_adds=384*24,
                        gather_elements=384*24,writeback=384,coord_adds=4*(2*L+384),
                        named_route_bytes=41*2*L+8*2*SIZE+32*384,logit_bytes=384*256*4,
                        encode_s=cut-begin,route_s=routed-cut,trunk_s=trunk-routed,query_s=head-trunk,
                        loss_backward_s=backward-head,write_s=end-backward,total_s=end-begin))
                    if k in (0,40):
                        key = f'{p}-{step}-{k}-{arm}'
                        errors[key] = compare_full(out/'probes'/(key+'.npz'),model,codec,arm,
                                                  step,source,ticks,r,grid,scores,targets,loss,h)
                # Teacher forcing occurs after both arms. Never feed the same step's target.
                advance(public,ticks,step,source[ticks==step].reshape(2,COUNT))
            assert np.array_equal(public,source)
            if k%10==0:
                print(mode,k,len(records),flush=True)
    for hook in hooks:
        hook.remove()
    with np.load(OLD/'weights.npz') as w:
        assert all(np.array_equal(detached(x),w[n]) for n,x in model.state_dict().items())
    assert len(records)==3200 and len(errors)==128
    archive(out/'teacher-queries.npz',dict(individual_predictions=pred))
    write_rows(out/'batches.csv',records)
    save(out/'probe.json',dict(batches=len(records),comparisons=len(errors),errors=errors,
        rejected=rejected,bills=sha(out/'batches.csv'),failures=0,optimizer_steps=0))


def draw(scores,u):
    if scores.shape!=(384,256) or u.shape!=(384,) or not np.all((u>=0)&(u<1)):
        raise ValueError('Malformed sample')
    cdf = torch.softmax(scores.double(),dim=1).cumsum(1).numpy()
    if not np.isfinite(cdf).all() or np.any(cdf[:,-1]<=0):
        raise ValueError('Invalid probability mass')
    cdf /= cdf[:,-1:]
    ids = (cdf<=u[:,None]).sum(1)
    i = np.arange(len(u))
    lo = np.where(ids>0,cdf[i,ids-1],0)
    hi = cdf[i,ids]
    assert np.all((lo<=u)&(u<hi))
    return ids.astype(np.uint8).reshape(2,COUNT),lo,hi


@torch.inference_mode()
def rollout(out):
    # This path never opens the real RGB archive or uses targets.
    lock = read(out/'lock.json')
    assert sha(out/'clock.npz')==lock['clock'] and sha(OLD/'weights.npz')==lock['old_sources']['weights.npz']
    assert sha(Path(base.__file__))==lock['helper'] and sha(out.parent/'protocol.md')==lock['protocol']
    assert sha(base.WORDS)==lock['dictionary']
    with np.load(out/'clock.npz') as f:
        clock,identity = f['clock'],f['pairs'][40:46].flatten()
    codec,model,grid = TimedCodec(),frozen_model().eval(),base.coordinates()
    uniform = np.stack([np.random.default_rng([131215,int(i)]).random(SIZE) for i in identity])
    rows = np.empty((2,2,12,SIZE),np.uint8)
    lower = np.full(rows.shape,np.nan)
    upper = np.full(rows.shape,np.nan)
    visits = np.zeros_like(rows)
    records = []
    for p,mode in enumerate(MODES):
        for b in range(0,12,2):
            guard()
            ticks = clock[p,identity[b:b+2]]
            chain = np.full((2,2,SIZE),-1,np.int16)
            for s in range(16):
                for j in range(2):
                    a = (s+p+b//2+j)%2
                    arm = ARMS[a]
                    x = chain[a]
                    before = x.copy()
                    start = perf_counter()
                    states = input_states(codec,x,ticks,s,arm)
                    encoded = perf_counter()
                    r = route_step(states,grid,ticks,s)
                    routed = perf_counter()
                    z = base.hidden(model,r,s)
                    scores = base.query(model,z,r)
                    projected = perf_counter()
                    u = uniform[b:b+2].flatten()[r[3].numpy()]
                    values,lo,hi = draw(scores,u)
                    advance(x,ticks,s,values)
                    end = perf_counter()
                    at = ticks==s
                    assert np.array_equal(x[~at],before[~at]) and np.all(x[ticks>s]==-1)
                    assert np.array_equal(x[at],values.ravel())
                    for state,prev,c in zip(states,before,ticks,strict=True):
                        np.testing.assert_array_equal(codec.unpack(state,c<s,arm),prev)
                    lower[p,a,b:b+2][at] = lo
                    upper[p,a,b:b+2][at] = hi
                    visits[p,a,b:b+2][at] += 1
                    paid = r[0].numel()
                    records.append(dict(mode=mode,arm=arm,pair=40+b//2,step=s,
                        slots0=len(states[0]),slots1=len(states[1]),paid=paid,head_rows=len(u),
                        trunk_forward=paid*TRUNK//3,head_forward=len(u)*HEAD//3,
                        still_hidden=int((x<0).sum()),encode_s=encoded-start,route_s=routed-encoded,
                        net_s=projected-routed,draw_write_s=end-projected,total_s=end-start,
                        public_before=sha256(before.tobytes()).hexdigest(),
                        public_after=sha256(x.tobytes()).hexdigest()))
            assert chain.min()>=0 and chain.max()<=255
            rows[p,:,b:b+2] = chain
    assert np.all(visits==1) and np.all((lower<=uniform)&(uniform<upper))
    begin = perf_counter()
    rgb = inverse(rows.reshape(-1,SIZE),'row').copy().reshape(2,2,12,32,32,3)
    inverse_s = perf_counter()-begin
    np.testing.assert_array_equal(scan(rgb.reshape(-1,32,32,3),'row').reshape(rows.shape),rows)
    archive(out/'rollout.npz',dict(rows=rows,rgb=rgb,uniform=uniform,identity=identity,lo=lower,hi=upper))
    write_rows(out/'rollout.csv',records)
    result = dict(images=48,failed=0,draws=int(visits.sum()),nfe_per_image=16,
        b2_calls=len(records),final_rgb_inverse_s=inverse_s,truth_loaded=False,
        archive=sha(out/'rollout.npz'),ledger=sha(out/'rollout.csv'))
    print(result)
    save(out/'rollout.json',result)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summed(records,fields,cast=int):
    return {name:sum(cast(x[name]) for x in records) for name in fields.split()}


def report(out):
    _,pairs = retrieve(out)
    proof = read(out/'probe.json')
    assert proof['bills']==sha(out/'batches.csv')
    assert read(out/'rollout.json')['ledger']==sha(out/'rollout.csv')
    assert read(out/'streams.json')['images']==sha(out/'per-image.csv')
    bills = read_csv(out/'batches.csv')
    actual = read_csv(out/'rollout.csv')
    per_image = read_csv(out/'per-image.csv')
    checks = {(r['mode'],r['arm'],int(r['step']),int(r['image'])):r for r in per_image}
    assert len(checks)==6400
    result,statistics = [],{}
    for role,n,base_k in [('fit',40,0),('dev',10,40)]:
        draws = np.random.default_rng(131216).integers(n,size=(4096,n))
        cost = np.zeros((n,2,2,16),np.int64)
        elapsed = np.zeros_like(cost,dtype=float)
        for p,mode in enumerate(MODES):
            for a,arm in enumerate(ARMS):
                group = [r for r in bills if r['mode']==mode and r['arm']==arm and r['role']==role]
                assert len(group)==n*16
                for b in group:
                    k,s = int(b['pair']),int(b['step'])
                    ix = (k-base_k,p,a,s)
                    assert cost[ix]==0
                    for name in ('paid','head','trunk','effective','remaining'):
                        assert int(b[name])==sum(int(checks[mode,arm,s,i][name]) for i in pairs[k])
                    cost[ix] = int(b['trunk'])+int(b['head'])
                    elapsed[ix] = float(b['total_s'])
                for s in (-1,*range(16)):
                    sub = group if s==-1 else [b for b in group if int(b['step'])==s]
                    row = dict(role=role,mode=mode,arm=arm,step=s)
                    row.update(summed(sub,'paid effective trunk head H full_missing_head layout_copy '
                                          'owner_entries scatter_adds gather_elements writeback coord_adds logit_bytes'))
                    row.update(summed(sub,'encode_s route_s trunk_s query_s loss_backward_s write_s total_s',float))
                    row.update(conv=row['trunk']+row['head'],pad=row['paid']-row['effective'],
                               max_route=max(int(z['named_route_bytes']) for z in sub))
                    result.append(row)
        statistics[role] = {}
        for label,work,duration in [('total',cost.sum(3),elapsed.sum(3)),('mid',cost[:,:,:,8],elapsed[:,:,:,8])]:
            total = work.sum(0)
            points = 1-total[:,1]/total[:,0]
            samples = work[draws].sum(1)
            savings = 1-samples[:,:,1]/samples[:,:,0]
            diff = savings[:,0]-savings[:,1]
            statistics[role][label] = dict(savings=points.tolist(),
                ci=np.quantile(savings,[.025,.975],axis=0).T.tolist(),
                contrast=float(points[0]-points[1]),contrast_ci=np.quantile(diff,[.025,.975]).tolist(),
                observed_time_savings=(1-duration.sum(0)[:,1]/duration.sum(0)[:,0]).tolist())
    write_rows(out/'totals.csv',result)
    free = {}
    for mode in MODES:
        free[mode] = {}
        for arm in ARMS:
            group=[r for r in actual if r['mode']==mode and r['arm']==arm]
            assert len(group)==96 and all(int(r['head_rows'])==384 for r in group)
            info=summed(group,'paid trunk_forward head_forward head_rows')
            info.update(summed(group,'encode_s route_s net_s draw_write_s total_s',float))
            info.update(conv=info['trunk_forward']+info['head_forward'])
            free[mode][arm]=info
    passed = all(m['savings'][0]>=.05 for r in statistics.values() for m in r.values())
    specific = all(r['total']['contrast_ci'][0]>0 for r in statistics.values())
    timing = all(r['total']['observed_time_savings'][0]>=.05 for r in statistics.values())
    summary=dict(paired=statistics,rollout=free,conv_gate=passed,block_specific=specific,
        time_gate=timing,propose=passed and specific and timing,
        full_head_max_abs=max(max(v.values()) for v in proof['errors'].values()))
    save(out/'report.json',summary)
    print(statistics,passed,specific,timing)


def exact_moments(weights):
    """Mean and variance of the sum over a uniform perfect matching, unscaled edge weights."""
    n = len(weights)
    assert n%2==0 and n>=4 and not np.diag(weights).any()
    assert np.array_equal(weights,weights.T)
    edges = [int(x) for x in weights[np.triu_indices(n,1)]]
    total = sum(edges)
    sq = sum(x*x for x in edges)
    degree_sq = sum(int(x)**2 for x in weights.sum(1))
    # Products on disjoint edges only. Integer numerator avoids cancellation.
    num = (n-1)*((n-3)*sq+total**2+sq-degree_sq)-(n-3)*total**2
    variance = num/((n-1)**2*(n-3))
    return total/(n-1),variance


def tiny_match(w,vertices):
    if not vertices:
        yield 0
        return
    x = vertices[0]
    for j,y in enumerate(vertices[1:],1):
        for rest in tiny_match(w,vertices[1:j]+vertices[j+1:]):
            yield w[x,y]+rest


def padding(out):
    clock,pairs = retrieve(out)
    assert sha(out/'states.npz')==read(out/'streams.json')['states']
    with np.load(out/'states.npz') as z:
        states,offsets = z['states'],z['offsets']
    lengths = offsets[...,1]-offsets[...,0]
    table = read_csv(out/'totals.csv')
    cases = []
    for role,part in [('fit',pairs[:40]),('dev',pairs[40:])]:
        for p,mode in enumerate(MODES):
            guard()
            within = across = 0
            ids = np.sort(part.ravel())
            for s in range(16):
                for i in ids:
                    left,right = offsets[p,s,i,1]
                    tokens = states[left:right]
                    _,start,width = tokens[(tokens[:,0]>=256)&(tokens[:,0]<MASK)].T
                    # An n-byte word removes n-1 adjacent boundaries in physical scan order.
                    cross = int(((start+width-1)//3-start//3).sum())
                    within += int((width-1).sum())-cross
                    across += cross
                    assert lengths[p,s,i,0]-lengths[p,s,i,1]==int((width-1).sum())
            x = lengths[p][:,ids,:]
            all_edges = (2*np.maximum(x[:,:,None,:],x[:,None,:,:])*TRUNK+384*HEAD).sum(0)
            all_edges[np.arange(len(ids)),np.arange(len(ids)),:]=0
            a,b = all_edges.transpose(2,0,1)
            expected = [exact_moments(m)[0] for m in (a,b)]
            margin = 95*a-100*b
            mean,var = exact_moments(margin)
            test = margin[:6,:6]
            exact = list(tiny_match(test,list(range(6))))
            assert len(exact)==15
            np.testing.assert_allclose([np.mean(exact),np.var(exact)],exact_moments(test),rtol=1e-12)
            rows = [r for r in table if r['role']==role and r['mode']==mode and r['step']=='-1']
            u,v = rows
            assert u['arm']=='runs' and v['arm']=='bpe'
            pad = int(v['pad'])-int(u['pad'])
            saved = int(u['paid'])-int(v['paid'])
            assert within+across-pad==saved
            observed = int(u['conv'])*.95-int(v['conv'])
            no_pad = 1-(int(v['effective'])*TRUNK+int(v['head']))/(int(u['effective'])*TRUNK+int(u['head']))
            all_missing = 1-(int(v['trunk'])+int(v['full_missing_head']))/(int(u['trunk'])+int(u['full_missing_head']))
            cases.append(dict(role=role,mode=mode,within=within,across=across,
                added_pad=pad,net_slots=saved,no_pad=no_pad,all_missing=all_missing,
                allowed_bpe_paid=(95*int(u['conv'])-100*int(v['head']))//(100*TRUNK),
                edges=len(ids)*(len(ids)-1)//2,expected_work=expected,
                ratio_of_expectations=1-expected[1]/expected[0],
                observed_margin=observed,expected_margin=mean/100,sd_margin=var**.5/100,
                first_six_verified=True))
    save(out/'padding.json',dict(addendum=sha(out.parent/'padding-supplement.md'),cases=cases))
    print(cases)


if __name__=='__main__':
    out,phase = setup()
    guard()
    {'prepare':prepare,'streams':streams,'probe':probe,'rollout':rollout,
     'report':report,'padding':padding}[phase](out)
