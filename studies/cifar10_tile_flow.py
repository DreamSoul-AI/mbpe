"""One CPU pilot. Ordered discrete bridge on public 8x8 RGB tile prefixes."""
from pathlib import Path
from time import perf_counter as clock
import hashlib
import math
import gc

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import cifar10_rect_tile8 as t
from cifar10_rect_tile8 import net,codec,old,guard,read,save,setup,sha,rows,write_rows
from cifar10_fm_cost_ledger import batches
from cifar10_fm_compute import CompleteBudget

SRC=Path('tmp/2026-12-13-cifar-rect-tile8/run-r01')
HILBERT=Path('tmp/2026-12-12-cifar-hilbert-flow/run-r01')
SEED=291203
TARGET=2**36
ARMS={'raw':256,'rect':1280}
STEPS=16
HANDLERS={}


def write(path,buf):
    with path.open('xb') as f:
        f.write(buf)


def book(arm):
    table=codec.basis() if arm=='raw' else codec.dictionary(t.DRAW/'rect.dict','rect')[0]
    kinds=[old.SHAPES.index(v[:2]) for v in table]
    valid=np.array([[bool(m&(1<<k)) for k in kinds] for m in range(16)])
    with np.load(t.DRAW/'weights.npz') as w:
        prior=np.exp(w[arm+'_prior'])
    assert np.allclose(prior,np.round(prior)) and np.all(prior>0)
    cdf=(valid*prior.round()).cumsum(1)
    return table,kinds,valid,cdf


def split(stream,assets):
    table,kinds,_,_=assets
    pt=0
    groups=[]
    for _ in range(16):
        z=t.Zone()
        tokens=[]
        while z.at<t.S:
            tok=int(stream[pt])
            pt+=1
            tokens.append((z.at,tok))
            z.write(tok,table,kinds)
        groups.append(tokens)
    assert pt==len(stream)
    return groups


def source(i,arm,assets):
    if not 0<=i<100:
        raise ValueError('outside prior study')
    meta=rows(SRC/'real.csv')[i]
    if arm=='rect':
        p=SRC/f'real/{i}.t8'
        assert sha(p)==meta['sha']
        buf=p.read_bytes()
        rgb,_=t.decode(buf,*assets[:2])
        stream=codec.pack.unpack(buf[14:],int(meta['n']))
    else:
        scan=np.frombuffer((codec.OLD/f'wire/{i}.rgbscan').read_bytes(),np.uint8)
        rgb=codec.pack.unscan(scan,32,32)
        stream=scan[t.ORDER].ravel()
        assert np.array_equal(t.image(stream.tobytes()),rgb)
    assert net.digest(rgb)==meta['rgb']
    return split(stream,assets)


def inputs(prefix,k,seed,assets):
    # Only committed words and public time. Future tiles and true lengths are unavailable.
    table,kinds,_,cdf=assets
    x,pos,mark,query,zlens=[],[],[],{},[]
    for q,accepted in enumerate(prefix):
        z=t.Zone()
        first=len(x)
        for tok in accepted:
            assert z.at<12*k
            x.append(tok)
            pos.append(q*192+z.at)
            mark.append(0)
            z.write(tok,table,kinds)
        assert z.at>=12*k
        # Index noise by physical address so both representations use the same random field.
        u=np.random.default_rng([seed,k,q,0]).random(t.S)
        while z.at<t.S:
            a=z.at
            if a<12*(k+1):
                query[q,a]=len(x)
                tok=int(u[a]*256)
                mark.append(1)
            else:
                weights=cdf[z.mask()]
                tok=int(weights.searchsorted(u[a]*weights[-1],side='right'))
                mark.append(2)
            x.append(tok)
            pos.append(q*192+a)
            z.write(tok,table,kinds)
        zlens.append(len(x)-first)
    assert len(prefix)==16 and len(query)<=192
    return dict(x=np.array(x,'u2'),pos=np.array(pos,'u2'),mark=np.array(mark,'u1'),
                zones=np.array(zlens,'u1'),known=np.array(list(map(len,prefix)),'u1'),
                k=np.array(k,'i4'),seed=np.array(seed,'i8')),query


def supervised(clean,k,seed,assets):
    past=[[tok for a,tok in group if a<12*k] for group in clean]
    data,query=inputs(past,k,seed,assets)
    labels=[]
    for q,group in enumerate(clean):
        z=t.Zone()
        for a,tok in group:
            if a>=12*(k+1):
                break
            assert a==z.at
            if a>=12*k:
                labels.append((query[q,a],tok,z.mask()))
            z.write(tok,*assets[:2])
    assert labels
    data['targets']=np.array(labels,'i4')
    return data


def plan_batch(step,pair,arm,assets):
    rng=np.random.default_rng([SEED,131226,step])
    ks=rng.integers(16,size=2)
    seeds=rng.integers(2**31,size=2)
    return [supervised(source(i,arm,assets),int(k),int(seed),assets)
            for i,k,seed in zip(pair,ks,seeds,strict=True)]


def make_model(arm):
    m=net.Denoiser(ARMS[arm])
    if arm=='rect':
        raw=net.Denoiser(256)
        with torch.no_grad():
            m.embedding.weight[:256].copy_(raw.embedding.weight[:256])
            m.head.weight[:256].copy_(raw.head.weight[:256])
            m.head.bias[:256].copy_(raw.head.bias)
    return m


def shared(m):
    return hashlib.sha256(b''.join((w[:256] if key.startswith(('embedding.','head.')) else w)
                                  .detach().numpy().tobytes() for key,w in m.named_parameters())).hexdigest()


def prepare(out):
    start=clock()
    oldproof=t.checked(SRC)
    assert oldproof['images']==sha(SRC/'real.csv') and read(SRC/'report.json')['accepted']
    assert sha(SRC.parent/'protocol.md')==oldproof['protocol']
    assert sha(t.DRAW/'weights.npz')==oldproof['head']
    assert not read(t.DRAW/'lock.json')['formal']
    prev=read(HILBERT/'lock.json')
    assert not prev['formal_read']
    images=[r['rgb'] for r in rows(SRC/'real.csv')]
    assert images==prev['fit']+prev['dev'] and len(set(images))==100
    roster=[{k:v[k] for k in ('identity','flow_seed','constraint_seed')} for v in prev['roster']['row_raw']]
    assert len(set(x['identity'] for x in roster))==12
    init={arm:shared(make_model(arm)) for arm in ARMS}
    assert len(set(init.values()))==1
    plan={}
    records=[]
    (out/'states').mkdir()
    pairs=[(int(j['i']),int(j['j'])) for j in rows(SRC/'real-b2.csv') if j['policy']=='concat']
    for arm,v in ARMS.items():
        assets=book(arm)
        budget=CompleteBudget(TARGET)
        closed=False
        role_cost={}
        for step,(i,j) in enumerate(pairs):
            guard()
            role='fit' if step<40 else 'dev'
            x=plan_batch(step,[i,j],arm,assets)
            n=[len(d['x']) for d in x]
            work=net.paid(2,max(n),v,'global')
            peak=codec.peak(work)
            accepted=not closed and role=='fit' and budget.fits_closer(work['total'])
            if accepted:
                budget.commit(work['total'])
            elif not closed:
                closed=True
                next_step=work['total']
            fname=f'states/{step}-{arm}.npz'
            net.archive(out/fname,{str(b)+key:a for b,example in enumerate(x) for key,a in example.items()})
            records.append(dict(role=role,arm=arm,step=step,i=i,j=j,n0=n[0],n1=n[1],pad=abs(n[0]-n[1]),
               k0=int(x[0]['k']),k1=int(x[1]['k']),queries=sum(int((d['mark']==1).sum()) for d in x),
               targets=sum(len(d['targets']) for d in x),fee_peak=peak,train=accepted,
               file=fname,proof=sha(out/fname),**work))
            info=role_cost.setdefault(role,dict(total=0,peak=0,paid=0,pad=0))
            info['total']+=work['total']
            info['peak']=max(info['peak'],peak)
            info['paid']+=work['paid']
            info['pad']+=abs(n[0]-n[1])
        assert closed
        plan[arm]=dict(steps=budget.steps,train=budget.total,next=next_step,shapes=role_cost)
    schedule=batches(SEED,80)
    assert [next(schedule) for _ in range(40)]==[list(p) for p in pairs[:40]]
    gates={k:t.compare(plan['rect']['shapes'][k],plan['raw']['shapes'][k]) for k in ('fit','dev')}
    totals=[p['train'] for p in plan.values()]
    fit=all(abs(n-TARGET)<.05*TARGET for n in totals) and max(totals)-min(totals)<.05*TARGET
    write_rows(out/'shape.csv',records)
    save(out/'lock.json',dict(protocol=sha(out.parent/'protocol.md'),states=sha(out/'shape.csv'),identities=images,
         shape_gate=gates,budget_fit=fit,assets=oldproof['side'],prior=oldproof['head'],roster=roster,
         plan=plan,init=init,ready=fit and all(e['ok'] for e in gates.values()),prepare_s=clock()-start,
         trained=False,formal=False))
    print('costs',plan,gates,fit)


def lock(out):
    cfg=read(out/'lock.json')
    assert cfg['protocol']==sha(out.parent/'protocol.md') and cfg['states']==sha(out/'shape.csv')
    assert cfg['prior']==sha(t.DRAW/'weights.npz') and cfg['assets']['rect']==sha(t.DRAW/'rect.dict')
    assert cfg['ready'] and not cfg['formal']
    return cfg


def materialize(out,j):
    f=out/j['file']
    assert sha(f)==j['proof']
    with np.load(f) as z:
        return [{key[1:]:z[key] for key in z if key.startswith(str(i))} for i in range(2)]


def tensors(states,v):
    def pad(name,value=0):
        seq=[torch.tensor(d[name],dtype=torch.long) for d in states]
        return torch.nn.utils.rnn.pad_sequence(seq,batch_first=True,padding_value=value)
    x=pad('x',v)
    return x,x!=v,pad('pos'),pad('mark'),torch.tensor([int(d['k'])/16 for d in states])


def forward(m,x,active,pos,mark,time):
    # Same global pre-LN block and paid projections as net.Denoiser.
    d=24
    angle=pos[:,:,None]*torch.exp(-math.log(10000)*torch.arange(0,d,2)/d)
    h=m.embedding(x)+torch.cat((angle.sin(),angle.cos()),dim=-1)
    h=h+torch.cos(time[:,None,None]*torch.arange(d))
    h=(h+F.one_hot(mark,d).float())*active.unsqueeze(-1)
    q,k,value=m.qkv(m.norm1(h)).chunk(3,dim=2)
    scores=torch.bmm(q*d**-.5,k.transpose(1,2))
    scores.masked_fill_(~active[:,None,:],float('-inf'))
    prob=scores.softmax(-1)
    del scores
    ctx=torch.bmm(prob,value)
    h=(h+m.project(ctx))*active.unsqueeze(-1)
    h=(h+m.contract(F.gelu(m.expand(m.norm2(h)))))*active.unsqueeze(-1)
    return m.head(m.norm3(h))


def safety(n,b,v):
    guard()
    estimate=4*4*b*n*n+5*4*b*n*v+512*1024**2
    if net.psutil.virtual_memory().available-estimate<4*1024**3:
        raise MemoryError('host reserve')


def executed(log,b,n,v,back):
    spec=net.paid(b,n,v,'global')
    mat=log.mats
    assert len(mat)==(21 if back else 7)
    for group in ('head','qkv','av','qk','project','contract','expand'):
        selected=[j for j in mat if j['section']==group]
        assert len(selected)==(3 if back else 1)
        assert all(j['flop']*3==spec[group] for j in selected)
    cost=sum(j['flop'] for j in mat)
    assert cost==(spec['total'] if back else spec['total']//3)
    return dict(work=cost,head=sum(j['flop'] for j in mat if j['section']=='head'),
                fwd=sum(j['flop'] for j in mat if j['phase']=='forward'),
                active_shape=[b,n,v],paid=b*n,peak=max(p['bytes'] for p in log.peaks.values()),
                rss=log.rss_max,free=log.memory_min,matrices=mat,peaks=log.peaks)


def teach(model,examples,assets,optim=None):
    v=len(assets[0])
    batch=tensors(examples,v)
    b,n=batch[0].shape
    safety(n,b,v)
    if optim is not None:
        optim.zero_grad(set_to_none=True)
    y=np.concatenate([np.column_stack((np.full(len(d['targets']),j),d['targets']))
                      for j,d in enumerate(examples)])
    assert np.all(assets[2][y[:,3],y[:,2]])
    which,slot,target,mask=torch.as_tensor(y).T
    valid=torch.tensor(assets[2])
    log=net.Ledger()
    log.track('weights',list(model.parameters()))
    if optim is not None:
        log.track('AdamW',[v for item in optim.state.values() for v in item.values()])
    log.track('batch',(*batch,which,slot,target,mask,valid))
    tick=clock()
    with log:
        logits=forward(model,*batch)
        selected=logits[which,slot].masked_fill(~valid[mask],-torch.inf)
        loss=F.cross_entropy(selected,target,reduction='sum')/len(target)
        log.phase='backward'
        loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits).all()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in model.parameters())
    assert not model.embedding.weight.grad[v].count_nonzero()
    if optim is not None:
        optim.step()
    duration=clock()-tick
    result=executed(log,b,n,v,True)
    result.update(loss=float(loss.detach()),targets=len(target),seconds=duration,
                  queries=sum(int((d['mark']==1).sum()) for d in examples),
                  active=int(batch[1].sum()),logits=net.digest(logits.detach().numpy()))
    return result


def finish(prefix,assets,arm):
    ids=[v for group in prefix for v in group]
    if arm=='raw':
        wire=bytes(ids)
        rgb=t.image(wire)
        assert [len(group) for group in prefix]==[192]*16
    else:
        wire=t.frame(ids)
        rgb,lens=t.decode(wire,*assets[:2])
        assert lens==list(map(len,prefix))
    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
    return wire,rgb


@torch.no_grad()
def draw(model,assets,arm,key):
    if set(key)!={'identity','flow_seed','constraint_seed'}:
        raise ValueError('unexpected private inputs')
    begin=clock()
    v=len(assets[0])
    zones=[t.Zone() for _ in range(16)]
    prefix=[[] for _ in zones]
    proof={}
    calls=[]
    for k in range(16):
        t0=clock()
        state,lookup=inputs(prefix,k,key['flow_seed'],assets)
        batch=tensors([state],v)
        n=batch[0].shape[1]
        safety(n,1,v)
        log=net.Ledger()
        log.track('weights',list(model.parameters()))
        log.track('input',batch)
        t1=clock()
        with log:
            output=forward(model,*batch)
        assert output.isfinite().all()
        logits=output[0].numpy()
        t2=clock()
        record=executed(log,1,n,v,False)
        chosen=[]
        active=[q for q,z in enumerate(zones) if z.at<12*(k+1)]
        streams={q:np.random.default_rng([key['constraint_seed'],k,q,1]) for q in active}
        rounds=[]
        while active:
            rounds.append(len(active))
            for q in active:
                z=zones[q]
                j=lookup[q,z.at]
                mask=z.mask()
                legal=np.flatnonzero(assets[2][mask])
                u=streams[q].random()
                tok,lo,hi,_,_=old.draw(logits[j].astype(np.float64),legal,u)
                assert lo<=u<hi
                chosen.append((q,z.at,j,mask,tok,u,lo,hi))
                prefix[q].append(tok)
                z.write(tok,*assets[:2])
            active=[q for q in active if zones[q].at<12*(k+1)]
        assert all(z.at>=12*(k+1) for z in zones)
        t3=clock()
        proof.update({f'{k}_{a}':b for a,b in state.items()})
        proof[f'{k}_chosen']=np.array(chosen,np.float64).reshape(-1,8)
        proof[f'{k}_scores']=logits[[row[2] for row in chosen]].copy()
        proof[f'{k}_used']=np.array([list(z.used) for z in zones],'u1')
        record.update(k=k,queries=len(lookup),committed=len(chosen),live=rounds,
          lens=list(map(len,prefix)),noise_s=t1-t0,network_s=t2-t1,control_s=t3-t2,
          logits=net.digest(logits))
        calls.append(record)
        del output,logits,log,batch
    assert all(all(z.used) for z in zones)
    stop=clock()
    wire,rgb=finish(prefix,assets,arm)
    assert rgb.tobytes()==t.image(b''.join(z.data for z in zones)).tobytes()
    end=clock()
    work=sum(j['work'] for j in calls)
    return dict(**key,calls=calls,nfe=len(calls),work=work,head=sum(j['head'] for j in calls),
                n=sum(map(len,prefix)),peak=max(j['peak'] for j in calls),decode_s=end-stop,
                request_s=end-begin,rgb=net.digest(rgb),wire=hashlib.sha256(wire).hexdigest()),proof,wire,rgb


def qualification(out):
    cfg=lock(out)
    traces={}
    for arm in ARMS:
        model=make_model(arm)
        assert shared(model)==cfg['init'][arm]
        assets=book(arm)
        jobs=[j for j in rows(out/'shape.csv') if j['arm']==arm]
        first=materialize(out,jobs[0])
        # Mutate all hidden suffixes to legal literals with different IDs and generally different lengths.
        checks=[]
        for j in jobs:
            examples=materialize(out,j)
            for i,d in zip([j['i'],j['j']],examples):
                clean=source(int(i),arm,assets)
                k=int(d['k'])
                flipped=[]
                for group in clean:
                    z=t.Zone()
                    alt=[]
                    for a,tok in group:
                        if a>=12*k:
                            break
                        alt.append((a,tok))
                        z.write(tok,*assets[:2])
                    original=dict(group)
                    while z.at<192:
                        a=z.at
                        tok=(original.get(a,0)+1)%256
                        alt.append((a,tok))
                        z.write(tok,*assets[:2])
                    flipped.append(alt)
                new=supervised(flipped,k,int(d['seed']),assets)
                assert all(np.array_equal(new[q],d[q]) for q in d if q!='targets')
                assert not np.array_equal(new['targets'],d['targets'])
                checks.append(dict(i=int(i),k=k,original=sum(map(len,clean)),other=sum(map(len,flipped)),
                                   same=True,labels_changed=True))
        measured=teach(model,first,assets)
        assert measured['work']==int(jobs[0]['total'])
        del model
        gc.collect()
        entry,proof,wire,rgb=draw(make_model(arm).eval(),assets,arm,cfg['roster'][0])
        assert entry['nfe']==16
        net.archive(out/f'pre-{arm}.npz',proof)
        write(out/f'pre-{arm}.wire',wire)
        traces[arm]=dict(counter=checks,first=measured,initial_draw=entry)
        print(arm,measured['work'],entry['nfe'],entry['n'],entry['work'],len(checks))
    save(out/'qualification.json',dict(traces=traces,lock=sha(out/'lock.json'),ok=True,trained=False))

def qualify_lock(out):
    cfg=lock(out)
    proof=read(out/'qualification.json')
    assert proof['ok'] and proof['lock']==sha(out/'lock.json')
    return cfg


def train(out):
    cfg=qualify_lock(out)
    train_rows=[]
    history={}
    for arm,v in ARMS.items():
        gc.collect()
        model=make_model(arm)
        assert shared(model)==cfg['init'][arm]
        assets=book(arm)
        optim=torch.optim.AdamW(model.parameters(),lr=.001)
        plan=CompleteBudget(TARGET)
        records=[]
        runstart=clock()
        for j in rows(out/'shape.csv'):
            if j['arm']!=arm:
                continue
            assert j['role']=='fit' and max(int(j['i']),int(j['j']))<80
            if not plan.fits_closer(int(j['total'])):
                assert j['train']=='False' and int(j['total'])==cfg['plan'][arm]['next']
                break
            assert j['train']=='True' and int(j['step'])==plan.steps
            examples=materialize(out,j)
            item=teach(model,examples,assets,optim)
            assert item['work']==int(j['total']) and item['targets']==int(j['targets'])
            plan.commit(item['work'])
            item.update(pair=[int(j['i']),int(j['j'])],k=[int(e['k']) for e in examples],
                        state=j['file'],proof=j['proof'],update=plan.steps,accumulated=plan.total)
            records.append(item)
            rec={k:value for k,value in item.items() if k not in ('peaks','matrices','active_shape')}
            train_rows.append(dict(arm=arm,**rec))
            print(arm,plan.steps,item['pair'],item['k'],item['work'],item['targets'],item['loss'],flush=True)
        plan.check()
        assert (plan.steps,plan.total)==(cfg['plan'][arm]['steps'],cfg['plan'][arm]['train'])
        assert {int(st['step']) for st in optim.state.values()}=={plan.steps}
        assert all(p.isfinite().all() for p in model.parameters())
        elapsed=clock()-runstart
        path=out/(arm+'.pt')
        with path.open('xb') as fp:
            torch.save(dict(model=model.state_dict(),optimizer=optim.state_dict(),rng=torch.get_rng_state(),
                      initial=cfg['init'][arm],updates=plan.steps,seed=SEED,work=plan.total,
                      lock=sha(out/'lock.json')),fp)
        history[arm]=dict(file=path.name,sha256=sha(path),steps=plan.steps,work=plan.total,trace=records,
                     seconds=elapsed,head=sum(j['head'] for j in records),peak=max(j['peak'] for j in records))
        del model,optim
    write_rows(out/'train.csv',train_rows)
    save(out/'training.json',dict(lock=sha(out/'lock.json'),qual=sha(out/'qualification.json'),arms=history,
                trace=sha(out/'train.csv'),formal=False))

def load_models(out):
    cfg=qualify_lock(out)
    trained=read(out/'training.json')
    assert trained['lock']==sha(out/'lock.json') and trained['trace']==sha(out/'train.csv')
    models={}
    for arm,info in trained['arms'].items():
        path=out/info['file']
        assert sha(path)==info['sha256']
        ckpt=torch.load(path,map_location='cpu',weights_only=True)
        assert ckpt['work']==info['work'] and ckpt['initial']==cfg['init'][arm]
        assert {int(st['step']) for st in ckpt['optimizer']['state'].values()}=={info['steps']}
        m=make_model(arm)
        m.load_state_dict(ckpt['model'],strict=True)
        models[arm]=m.eval(),book(arm)
    return models,cfg['roster']


def sample(out):
    training=sha(out/'training.json')
    models,roster=load_models(out)
    folder=out/'panel'
    folder.mkdir()
    allowed,access=old.guard_files(t.DRAW)
    allowed.clear()
    results=[]
    for i,key in enumerate(roster):
        for arm in (('raw','rect') if i%2==0 else ('rect','raw')):
            guard()
            tag=f'{i:02d}-{arm}'
            try:
                model,assets=models[arm]
                entry,proof,wire,rgb=draw(model,assets,arm,key)
                assert entry['nfe']==16 and len(allowed)==0 and not access
                write(folder/(tag+'.wire'),wire)
                write(folder/(tag+'.rgb'),rgb.tobytes())
                with (folder/(tag+'.npz')).open('xb') as fp:
                    np.savez_compressed(fp,**proof)
                save(folder/(tag+'.json'),entry)
                rec={k:v for k,v in entry.items() if k!='calls'}
                results.append(dict(i=i,arm=arm,**rec))
                print(tag,entry['n'],entry['work'],entry['rgb'],flush=True)
            except Exception as exc:
                save(out/'incomplete.json',dict(i=i,arm=arm,eligible_each=12,completed=results,error=repr(exc)))
                raise
    write_rows(out/'panel.csv',results)
    save(out/'panel.json',dict(expected=24,successful=len(results),failures=0,training=training,
                 repository_data_reads_after_load=list(access),trained=True,formal=False))

@torch.no_grad()
def replay(out):
    models,roster=load_models(out)
    receipt=read(out/'panel.json')
    assert receipt['successful']==24 and not receipt['failures'] and receipt['training']==sha(out/'training.json')
    assert not receipt['repository_data_reads_after_load']
    folder=out/'panel'
    perstep=[]
    records=[]
    outputs={}
    for i,key in enumerate(roster):
        for arm,(m,assets) in models.items():
            tag=f'{i:02d}-{arm}'
            base=folder/tag
            spec=read(base.with_suffix('.json'))
            assert all(spec[kk]==vv for kk,vv in key.items()) and spec['nfe']==len(spec['calls'])==16
            with np.load(base.with_suffix('.npz')) as data:
                a=dict(data)
            prefix=[[] for _ in range(16)]
            zones=[t.Zone() for _ in range(16)]
            for k,item in enumerate(spec['calls']):
                guard()
                current,lookup=inputs(prefix,k,key['flow_seed'],assets)
                assert all(np.array_equal(w,a[f'{k}_{name}']) for name,w in current.items())
                state=tensors([current],len(assets[0]))
                safety(state[0].shape[1],1,len(assets[0]))
                logits=forward(m,*state)[0].numpy()
                assert net.digest(logits)==item['logits']
                chosen=a[f'{k}_chosen']
                assert np.array_equal(a[f'{k}_scores'],logits[chosen[:,2].astype(int)])
                vis=sum(sum(z.used) for z in zones)
                ng=[np.random.default_rng([key['constraint_seed'],k,q,1]) for q in range(16)]
                for q,anchor,j,mask,tok,u,lo,hi in chosen:
                    q,anchor,j,mask,tok=map(int,(q,anchor,j,mask,tok))
                    z=zones[q]
                    assert z.at==anchor and j==lookup[q,anchor] and mask==z.mask() and ng[q].random()==u
                    z.write(tok,*assets[:2])
                    assert lo<=u<hi
                    prefix[q].append(tok)
                assert np.array_equal(a[f'{k}_used'],[list(z.used) for z in zones])
                assert all(z.at>=12*(k+1) for z in zones)
                assert list(map(len,prefix))==item['lens'] and item['committed']==len(chosen)
                perstep.append(dict(arm=arm,i=i,k=k,visible=vis,ahead=vis-192*k,
                     active_zones=len(set(chosen[:,0])),visible_rows=int((current['mark']==0).sum()),
                     noise_rows=int((current['mark']==2).sum()),**{f'zone{q}':int(v) for q,v in enumerate(current['zones'])},
                     **{name:item[name] for name in ('work','head','paid','peak','queries','committed','noise_s',
                                                       'network_s','control_s','logits')}))
            buf,rgb=finish(prefix,assets,arm)
            assert buf==base.with_suffix('.wire').read_bytes() and sha(base.with_suffix('.wire'))==spec['wire']
            assert rgb.tobytes()==base.with_suffix('.rgb').read_bytes() and net.digest(rgb)==spec['rgb']
            png=base.with_suffix('.png')
            Image.fromarray(rgb).save(png)
            with Image.open(png) as im:
                assert im.mode=='RGB' and np.array_equal(np.asarray(im),rgb)
            rec=dict(i=i,arm=arm,identity=key['identity'],n=spec['n'],rgb=spec['rgb'],wire_bytes=len(buf))
            for ext in ('wire','npz','png','json'):
                rec[ext]=sha(base.with_suffix('.'+ext))
            records.append(rec)
            outputs[i,arm]=rgb
            print('verified',tag,spec['n'],flush=True)
    write_rows(out/'steps.csv',perstep)
    write_rows(out/'verified.csv',records)
    html=['<meta charset="utf-8"><title>CPU 8×8</title><style>img{width:128px;image-rendering:pixelated}</style>',
          '<table><tr><th>工程身份</th><th>原字节</th><th>分区矩形</th></tr>']
    for i,k in enumerate(roster):
        html.append('<tr><td>'+k['identity']+'</td>'+''.join(
            f'<td><img src="panel/{i:02d}-{arm}.png"></td>' for arm in ARMS)+'</tr>')
    write(out/'pairs.html',(''.join(html)+'</table>').encode())
    results={}
    for arm in ARMS:
        train=read(out/'training.json')['arms'][arm]
        call=[j for j in perstep if j['arm']==arm]
        paid=[j for j in rows(out/'panel.csv') if j['arm']==arm]
        assert len(call)==192 and len(paid)==12
        sums={n:sum(j[n] for j in call) for n in ('head','work','paid','committed','queries','noise_s',
                                                'network_s','control_s','ahead')}
        assert sums['work']==sum(int(j['work']) for j in paid)
        assert sums['committed']==sum(int(j['n']) for j in paid)
        results[arm]=dict(train=train['work'],train_head=train['head'],train_peak=train['peak'],steps=train['steps'],
             generation=sums,peak=max(j['peak'] for j in call),delivery=train['work']+sums['work'],
             request_s=sum(float(j['request_s']) for j in paid),decode_s=sum(float(j['decode_s']) for j in paid),
             files=sum(j['wire_bytes'] for j in records if j['arm']==arm),dictionary=4232 if arm=='rect' else 0)
    save(out/'cost.json',dict(arms=results,steps=sha(out/'steps.csv'),verified=sha(out/'verified.csv'),
         paired=12,checked=384,formal=False))
    print(results)


@torch.inference_mode()
def score(out):
    import cifar10_fm_hilbert_rgb as h
    cfg=lock(out)
    cost=read(out/'cost.json')
    assert cost['checked']==384 and cost['paired']==12 and cost['verified']==sha(out/'verified.csv')
    _,ref,labels,roles=h.bit.truth()
    assert cfg['identities']==roles['fit']+roles['seen_diagnostic']
    assert all(sha(h.ASSET/k)==v for k,v in read(h.study.OLD/'inputs-lock.json')['feature_assets'].items())
    radius=read(h.bit.QC/'qualification.json')['coverage']['radius']
    model,processor=h.meter.model_assets()
    y=h.meter.features(ref,model,processor)
    with np.load(h.bit.QC/'controls.npz') as qc:
        np.testing.assert_array_equal(y,qc['true_ref_cls'])
    scores,cover,features={},{},{}
    for arm in ARMS:
        data=[]
        for i,(row,key) in enumerate(zip([z for z in rows(out/'verified.csv') if z['arm']==arm],
                                         cfg['roster'],strict=True)):
            path=out/f'panel/{i:02d}-{arm}.png'
            assert row['identity']==key['identity'] and sha(path)==row['png']
            with Image.open(path) as image:
                a=np.array(image)
            assert net.digest(a)==row['rgb'] and a.shape==(32,32,3)
            data.append(a)
        x=h.meter.features(np.stack(data),model,processor)
        features[arm]=x
        scores[arm]=float(h.mmd(x,y))
        cover[arm]=h.meter.cover(x,y,radius)
    rng=np.random.default_rng(291203047)
    rw=h.frequencies(rng,labels,1999)
    gw=h.frequencies(rng,np.zeros(12),1999)
    a,b=features['rect'],features['raw']
    draws=h.sampled_effect(h.kernel(a,a)-h.kernel(b,b),h.kernel(a,y)-h.kernel(b,y),gw,rw)
    effect=scores['rect']-scores['raw']
    basic=(2*effect-np.quantile(draws,[.975,.025])).tolist()
    net.archive(out/'features.npz',dict(**features,ref=y,labels=labels,rw=rw,gw=gw,draws=draws))
    gates=dict(effect=effect<=-.1,interval=basic[1]<0,coverage=cover['rect']['covered']>=cover['raw']['covered'],
               cost=cost['arms']['rect']['delivery']<=cost['arms']['raw']['delivery'])
    result=dict(scores=scores,coverage=cover,radius=radius,effect=effect,basic95=basic,passed=all(gates.values()),
        gates=gates,features=sha(out/'features.npz'),cost=sha(out/'cost.json'),formal=False,
        leave_pair=[float(h.mmd(np.delete(a,i,0),y)-h.mmd(np.delete(b,i,0),y)) for i in range(12)],
        leave_class=[float(h.mmd(a,y[labels!=i])-h.mmd(b,y[labels!=i])) for i in range(10)])
    save(out/'score.json',result)
    print(scores,effect,basic,gates)


def conditional_stats(vals,example,assets):
    locations,ids,masks=example['targets'].T
    allowed=assets[2][masks]
    z=vals[locations].double().masked_fill(~torch.from_numpy(allowed),-torch.inf)
    log=z.log_softmax(1).numpy()
    loss=-log[np.arange(len(ids)),ids]
    assert np.isfinite(loss).all()
    return dict(nll=float(loss.sum()),merge=float(np.exp(log[:,256:]).sum()),
                literal_nll=float(loss[ids<256].sum()),multi_nll=float(loss[ids>=256].sum()))


@torch.no_grad()
def support(out):
    # Read-only, diagnostic teacher-forcing. No rollouts, gradients or optimizer.
    cfg=lock(out)
    models,_=load_models(out)
    assert read(out/'score.json')['features']==sha(out/'features.npz')
    records=[]
    result={}
    for arm,(trained,assets) in models.items():
        v=ARMS[arm]
        initial=make_model(arm).eval()
        assert shared(initial)==cfg['init'][arm]
        train=[j for j in rows(out/'shape.csv') if j['arm']==arm and j['train']=='True']
        observed=[ex for j in train for ex in materialize(out,j)]
        exposure=np.bincount([int(ex['k']) for ex in observed],minlength=16)
        seen=np.bincount(np.concatenate([ex['targets'][:,1] for ex in observed]),minlength=v)
        assert seen.sum()==sum(int(j['targets']) for j in train)
        dev=[j for j in rows(out/'shape.csv') if j['arm']==arm and j['role']=='dev']
        assert sorted([int(j[key]) for j in dev for key in ('i','j')])==list(range(80,100))
        for pair in dev:
            sources=[int(pair[q]) for q in ('i','j')]
            clean=[source(i,arm,assets) for i in sources]
            originals=materialize(out,pair)
            seeds=[int(ex['seed']) for ex in originals]
            for k in range(16):
                states=[supervised(g,k,seed,assets) for g,seed in zip(clean,seeds,strict=True)]
                for ex,orig in zip(states,originals,strict=True):
                    if k==int(orig['k']):
                        assert all(np.array_equal(ex[key],orig[key]) for key in ex)
                batch=tensors(states,v)
                n=batch[0].size(1)
                safety(n,2,v)
                profiles=[]
                checks=[{},{}]
                for name,model in [('initial',initial),('trained',trained)]:
                    log=net.Ledger()
                    log.track('weights',list(model.parameters()))
                    log.track('input',batch)
                    with log:
                        logits=forward(model,*batch)
                    work=executed(log,2,n,v,False)
                    profiles.append(work['work'])
                    for b,ex in enumerate(states):
                        stat=conditional_stats(logits[b],ex,assets)
                        checks[b].update({name+'_'+key:value for key,value in stat.items()})
                        checks[b][name+'_hash']=net.digest(logits[b].numpy())
                    del logits,log
                assert profiles[0]==profiles[1]
                for b,ex in enumerate(states):
                    loc,ids,masks=ex['targets'].T
                    allowed=assets[2][masks]
                    expanded=np.array([len(assets[0][tok][2]) for tok in ids])
                    records.append(dict(arm=arm,i=sources[b],k=k,pair=int(pair['step']),seed=seeds[b],
                        n=len(ex['x']),padded=n,queries=int((ex['mark']==1).sum()),words=len(ids),
                        bytes=int(expanded.sum()),multi=int((ids>=256).sum()),unseen=int((seen[ids]==0).sum()),
                        b1_formula=net.paid(1,len(ex['x']),v,'global')['total']//3,
                        b2_half=profiles[0]//2,uniform_nll=float(np.log(allowed.sum(1)).sum()),
                        uniform_merge=float((allowed[:,256:].sum(1)/allowed.sum(1)).sum()),**checks[b]))
            print('read frozen weights on known dev pair',arm,sources,flush=True)
        here=[z for z in records if z['arm']==arm]
        assert len(here)==320 and all(sum(z['bytes'] for z in here if z['i']==i)==3072 for i in range(80,100))
        totals={key:sum(z[key] for z in here) for key in ('n','padded','queries','words','bytes','multi',
               'unseen','b1_formula','b2_half','uniform_nll','uniform_merge','initial_nll','initial_merge',
               'trained_nll','trained_merge')}
        result[arm]=dict(totals=totals,diagnostic_flop=totals['b2_half']*2,
            observed_k=exposure.tolist(),labels=seen.tolist(),
            merge_fraction={p:totals[p+'_merge']/totals['words'] for p in ('uniform','initial','trained')},
            observed_fraction=totals['multi']/totals['words'],
            nats_per_byte={p:totals[p+'_nll']/totals['bytes'] for p in ('uniform','initial','trained')})
    write_rows(out/'support.csv',records)
    save(out/'support.json',dict(arms=result,csv=sha(out/'support.csv'),post_score=True,
        protocol=sha(out.parent/'support.md'),formal=False))
    print('all inputs matched')


def composition(out):
    cfg=lock(out)
    assets=book('rect')
    _,rules=codec.dictionary(t.DRAW/'rect.dict','rect')
    kinds=np.array(assets[1])
    totals=[]
    remapped=out/'repacked'
    remapped.mkdir()
    for arm in ARMS:
        images=[]
        for i in range(12):
            raw=(out/f'panel/{i:02d}-{arm}.rgb').read_bytes()
            assert len(raw)==3072
            images.append(codec.pack.scan(np.frombuffer(raw,np.uint8).reshape(32,32,3)))
        for i,arr in enumerate(t.retokenize(np.stack(images),rules)):
            selected=arr[t.ORDER]
            stream=selected[selected>=0].tolist()
            frame=t.frame(stream)
            restored,lens=t.decode(frame,*assets[:2])
            base=out/f'panel/{i:02d}-{arm}'
            assert restored.tobytes()==base.with_suffix('.rgb').read_bytes()
            assert lens==(selected>=0).sum(1).tolist()
            path=remapped/f'{i:02d}-{arm}.t8'
            write(path,frame)
            original=base.with_suffix('.wire').read_bytes()
            obs=(codec.pack.unpack(original[14:],read(base.with_suffix('.json'))['n']).tolist()
                 if arm=='rect' else list(original))
            for label,tokens in [('draw',obs),('repacked',stream)]:
                h=np.bincount(kinds[tokens],minlength=4).tolist()
                assert h[0]+2*h[1]+2*h[2]+4*h[3]==3072
                totals.append(dict(source=arm,i=i,kind=label,n=len(tokens),literal=h[0],right=h[1],down=h[2],
                    square=h[3],equal=obs==stream,identity=cfg['roster'][i]['identity'],canonical=sha(path)))
    for i in range(100):
        tokens=[tok for part in source(i,'rect',assets) for _,tok in part]
        h=np.bincount(kinds[tokens],minlength=4).tolist()
        assert h[0]+2*h[1]+2*h[2]+4*h[3]==3072
        totals.append(dict(source='fit' if i<80 else 'dev',i=i,kind='original',n=len(tokens),
            literal=h[0],right=h[1],down=h[2],square=h[3],equal=True,identity=cfg['identities'][i],
            canonical=sha(SRC/f'real/{i}.t8')))
    write_rows(out/'composition.csv',totals)
    summary={}
    for s,k in sorted(set((z['source'],z['kind']) for z in totals)):
        j=[z for z in totals if z['source']==s and z['kind']==k]
        summary[s+'_'+k]=dict(m=len(j),same=sum(int(z['equal']) for z in j),
            **{key:sum(z[key] for z in j) for key in ('n','literal','right','down','square')})
    save(out/'composition.json',dict(rows=sha(out/'composition.csv'),groups=summary,formal=False))
    print(summary)


def initial(out):
    cfg=qualify_lock(out)
    assert read(out/'score.json')['passed']
    protocol=sha(out.parent/'initial.md')
    roster=cfg['roster']
    folder=out/'initial-panel'
    folder.mkdir()
    models={arm:(make_model(arm).eval(),book(arm)) for arm in ARMS}
    qual=read(out/'qualification.json')['traces']
    for arm,(model,assets) in models.items():
        assert shared(model)==cfg['init'][arm]
        spec=qual[arm]['initial_draw']
        wire=(out/f'pre-{arm}.wire').read_bytes()
        assert hashlib.sha256(wire).hexdigest()==spec['wire']
        rgb=t.image(wire) if arm=='raw' else t.decode(wire,*assets[:2])[0]
        assert net.digest(rgb)==spec['rgb'] and spec['identity']==roster[0]['identity']
        for ext,buf in [('wire',wire),('rgb',rgb.tobytes()),('npz',(out/f'pre-{arm}.npz').read_bytes())]:
            write(folder/f'00-{arm}.{ext}',buf)
        save(folder/f'00-{arm}.json',spec)
    allowed,access=old.guard_files(t.DRAW)
    allowed.clear()
    for i,key in enumerate(roster[1:],1):
        for arm in (('raw','rect') if i%2==0 else ('rect','raw')):
            guard()
            tag=f'{i:02d}-{arm}'
            try:
                entry,proof,wire,rgb=draw(*models[arm],arm,key)
                assert entry['nfe']==16 and not access
                write(folder/(tag+'.wire'),wire)
                write(folder/(tag+'.rgb'),rgb.tobytes())
                with (folder/(tag+'.npz')).open('xb') as fp:
                    np.savez_compressed(fp,**proof)
                save(folder/(tag+'.json'),entry)
                print(tag,entry['n'],flush=True)
            except Exception as exc:
                save(out/'initial-panel-incomplete.json',dict(failed=tag,error=repr(exc)))
                raise
    save(out/'initial.json',dict(protocol=protocol,expected=24,reused=2,completed=24,failed=0,
                                 reads=list(access),trained=False,formal=False))


@torch.no_grad()
def initial_score(out):
    import cifar10_fm_hilbert_rgb as h
    cfg=qualify_lock(out)
    receipt=read(out/'initial.json')
    assert receipt['completed']==24 and receipt['failed']==0 and not receipt['reads']
    assert sha(out.parent/'initial.md')==receipt['protocol']
    folder=out/'initial-panel'
    if (out/'initial-incomplete.json').exists():
        for suffix in ['rgb','wire','npz']:
            file='01-rect.'+suffix
            assert sha(out/'initial'/file)==sha(folder/file)
    images,work,checks={}, {},[]
    for arm in ARMS:
        assets=book(arm)
        images[arm]=[]
        work[arm]=0
        for i,key in enumerate(cfg['roster']):
            guard()
            base=folder/f'{i:02d}-{arm}'
            spec=read(base.with_suffix('.json'))
            assert all(spec[k]==v for k,v in key.items()) and spec['nfe']==len(spec['calls'])==16
            zones=[t.Zone() for _ in range(16)]
            prefix=[[] for _ in zones]
            with np.load(base.with_suffix('.npz')) as data:
                for k,item in enumerate(spec['calls']):
                    state,query=inputs(prefix,k,key['flow_seed'],assets)
                    assert all(np.array_equal(v,data[f'{k}_{a}']) for a,v in state.items())
                    assert item['work']==net.paid(1,len(state['x']),ARMS[arm],'global')['total']//3
                    rs=[np.random.default_rng([key['constraint_seed'],k,q,1]) for q in range(16)]
                    for record,logits in zip(data[f'{k}_chosen'],data[f'{k}_scores'],strict=True):
                        q,a,j,mask,tok=map(int,record[:5])
                        u,lo,hi=record[5:]
                        z=zones[q]
                        assert z.at==a and mask==z.mask() and query[q,a]==j and rs[q].random()==u
                        result=old.draw(logits.astype(np.float64),np.flatnonzero(assets[2][mask]),u)
                        assert (tok,lo,hi)==tuple(result[:3])
                        z.write(tok,*assets[:2])
                        prefix[q].append(tok)
                    assert np.array_equal(data[f'{k}_used'],[list(z.used) for z in zones])
                    assert all(z.at>=12*(k+1) for z in zones)
            wire,img=finish(prefix,assets,arm)
            assert wire==base.with_suffix('.wire').read_bytes() and sha(base.with_suffix('.wire'))==spec['wire']
            assert net.digest(img)==spec['rgb'] and img.tobytes()==base.with_suffix('.rgb').read_bytes()
            Image.fromarray(img).save(base.with_suffix('.png'))
            with Image.open(base.with_suffix('.png')) as f:
                assert np.array_equal(img,np.array(f))
            images[arm].append(img)
            work[arm]+=spec['work']
            checks.append(dict(i=i,arm=arm,identity=key['identity'],n=spec['n'],rgb=spec['rgb'],wire=spec['wire'],
                               work=spec['work'],proof=sha(base.with_suffix('.npz'))))
    original=read(out/'score.json')
    assert sha(out/'features.npz')==original['features']
    with np.load(out/'features.npz') as archive:
        y,rw,gw,prior=[archive[n] for n in ('ref','rw','gw','draws')]
    assert all(sha(h.ASSET/k)==v for k,v in read(h.study.OLD/'inputs-lock.json')['feature_assets'].items())
    model,processor=h.meter.model_assets()
    f={arm:h.meter.features(np.stack(images[arm]),model,processor) for arm in ARMS}
    scores={k:float(h.mmd(x,y)) for k,x in f.items()}
    coverage={k:h.meter.cover(x,y,original['radius']) for k,x in f.items()}
    a,b=f['rect'],f['raw']
    draws=h.sampled_effect(h.kernel(a,a)-h.kernel(b,b),h.kernel(a,y)-h.kernel(b,y),gw,rw)
    gap=scores['rect']-scores['raw']
    change=original['effect']-gap
    net.archive(out/'initial-features.npz',dict(**f,draws=draws,interaction=prior-draws))
    write_rows(out/'initial-verified.csv',checks)
    effect=dict(scores=scores,coverage=coverage,gap=gap,change=change,work=work,formal=False,
           gap95=(2*gap-np.quantile(draws,[.975,.025])).tolist(),
           change95=(2*change-np.quantile(prior-draws,[.975,.025])).tolist())
    save(out/'initial-score.json',effect)
    print(scores,gap,change,effect['change95'])


def account(out):
    # Reconcile actual per-step matrix charges with non-matrix work and exposure.
    cfg=lock(out)
    charge=read(out/'cost.json')
    assert charge['steps']==sha(out/'steps.csv')
    path=read(out/'support.json')
    assert path['csv']==sha(out/'support.csv')
    summary={}
    stage=[]
    for arm,v in ARMS.items():
        assets=book(arm)
        sizes=assets[2].sum(1)
        trained=read(out/'training.json')['arms'][arm]
        costs=charge['arms'][arm]
        tokens=0
        train_ops={}
        spec_ops={}
        for op in trained['trace']:
            for m in op['matrices']:
                train_ops[m['section']]=train_ops.get(m['section'],0)+m['flop']
            with np.load(out/op['state']) as data:
                for b in ('0','1'):
                    tokens+=int(sizes[data[b+'targets'][:,2]].sum())
        assert sum(train_ops.values())==costs['train']
        steps=[row for row in rows(out/'steps.csv') if row['arm']==arm]
        reference=[row for row in rows(out/'support.csv') if row['arm']==arm]
        group=[]
        for i in range(12):
            base=out/f'panel/{i:02d}-{arm}'
            spec=read(base.with_suffix('.json'))
            with np.load(base.with_suffix('.npz')) as z:
                for k,call in enumerate(spec['calls']):
                    for m in call['matrices']:
                        spec_ops[m['section']]=spec_ops.get(m['section'],0)+m['flop']
                    chosen=z[f'{k}_chosen']
                    sliced=chosen[:,3].astype(int)
                    group.append((k,int(sizes[sliced].sum()),len(call['live']),call['rss'],call['free']))
        assert sum(spec_ops.values())==costs['generation']['work']
        for k in range(16):
            s=[u for u in steps if int(u['k'])==k]
            g=[u for u in group if u[0]==k]
            d=[u for u in reference if int(u['k'])==k]
            assert len(s)==len(g)==12 and len(d)==20
            row={p:sum(int(u[p]) for u in s) for p in
                ('ahead','queries','committed','noise_rows','visible_rows','active_zones','work','head','paid')}
            assert row['paid']==row['noise_rows']+row['visible_rows']+row['queries']
            stage.append(dict(arm=arm,k=k,images=12,**row,logits=row['paid']*v,legal_logits=sum(u[1] for u in g),
                rounds=sum(u[2] for u in g),max_ahead=max(int(u['ahead']) for u in s),
                dev_images=len(d),dev_words=sum(int(u['words']) for u in d),
                dev_b1_formula=sum(int(u['b1_formula']) for u in d),dev_b2=sum(int(u['b2_half']) for u in d)))
        total={p:sum(z[p] for z in stage if z['arm']==arm) for p in
              ('ahead','queries','committed','noise_rows','visible_rows','active_zones','work','head','paid',
               'logits','legal_logits','rounds','dev_words','dev_b1_formula','dev_b2')}
        assert total['dev_b2']==path['arms'][arm]['totals']['b2_half']
        assert total['dev_b1_formula']==path['arms'][arm]['totals']['b1_formula']
        assert total['committed']==costs['generation']['committed']
        summary[arm]=dict(train_matrices=train_ops,generation_matrices=spec_ops,
            train_logits=sum(z['paid'] for z in trained['trace'])*v,
            train_legal= tokens,train_rss=max(z['rss'] for z in trained['trace']),
            generation_rss=max(z[3] for z in group),generation_host_min=min(z[4] for z in group),
            training_s=trained['seconds'],totals=total)
    write_rows(out/'by-clock.csv',stage)
    save(out/'cost-detail.json',dict(arms=summary,by_clock=sha(out/'by-clock.csv'),formal=False))
    html=['<meta charset="utf-8"><title>8×8 分区 · 训练前后</title>',
          '<style>body{font-family:sans-serif;color:#17202a;max-width:890px;margin:2rem auto}',
          'img{width:128px;image-rendering:pixelated}td,th{padding:6px;text-align:center}',
          'tbody tr:nth-child(even){background:#eef1f5}</style>',
          '<h2>同一初始化和随机流下的 12 对开发图</h2>',
          '<p>每图 32×32 RGB8，浏览器按整数倍显示。两组均使用拟合侧辅助噪声。所有原图均可点开。</p>',
          '<table><thead><tr><th>工程身份</th><th>原字节 · 初始</th><th>原字节 · 12 步</th>',
          '<th>矩形词 · 初始</th><th>矩形词 · 13 步</th></tr></thead><tbody>']
    for i,key in enumerate(cfg['roster']):
        html.append('<tr><td>'+key['identity']+'</td>')
        for arm in ARMS:
            for folder in ('initial-panel','panel'):
                src=f'{folder}/{i:02d}-{arm}.png'
                with Image.open(out/src) as im:
                    assert im.size==(32,32) and im.mode=='RGB'
                    assert np.array(im).tobytes()==(out/src).with_suffix('.rgb').read_bytes()
                html.append(f'<td><a href="{src}"><img src="{src}" alt="{src}"></a></td>')
        html.append('</tr>')
    write(out/'paired-initial.html',(''.join(html)+'</tbody></table>').encode())
    print(summary)


@torch.no_grad()
def boundaries(out):
    models,roster=load_models(out)
    # Each lower-right channel in each 2x2 has no legal owner in an earlier clock band.
    checked=[]
    for k in range(16):
        for j in range(12*k+9,12*k+12):
            owners=[(a,s) for a,cells in enumerate(t.GEOM) for s,footprint in enumerate(cells)
                    if j in footprint]
            assert owners and min(a for a,_ in owners)>=12*k and all(a<=j for a,_ in owners)
            checked.append([j,owners])
    tested=[]
    for arm,(m,assets) in models.items():
        try:
            draw(m,assets,arm,dict(roster[0],target_lengths=[]))
        except ValueError as exc:
            assert str(exc)=='unexpected private inputs'
        else:
            raise AssertionError('private inputs were accepted')
        active=[]
        for i in range(12):
            with np.load(out/f'panel/{i:02d}-{arm}.npz') as f:
                for k in range(16):
                    counts=np.bincount(f[f'{k}_chosen'][:,0].astype(int),minlength=16)
                    assert np.all((3<=counts)&(counts<=12))
                    active.extend(counts.tolist())
        tested.append(dict(arm=arm,minimum=min(active),maximum=max(active),zone_calls=len(active)))
    # Cost stays fixed. Change only PAD values, coordinates and mark under the same active mask.
    m,assets=models['rect']
    trials=[]
    for row in rows(out/'shape.csv'):
        if row['role']!='dev' or row['arm']!='rect' or not int(row['pad']):
            continue
        seq=materialize(out,row)
        x,active,p,mark,time=tensors(seq,1280)
        b,n=x.shape
        safety(n,b,1280)
        assert int((~active).sum())==int(row['pad'])
        y=forward(m,x,active,p,mark,time)
        assert torch.isfinite(y).all()
        x[~active]=1279
        p[~active]=3071
        mark[~active]=2
        z=forward(m,x,active,p,mark,time)
        assert torch.equal(y[active],z[active])
        trials.append(dict(step=int(row['step']),pad=int(row['pad']),rows=int(active.sum()),
                           identical=True,hash=net.digest(y[active].numpy()),extra_work=2*int(row['total'])//3))
        del y,z
    assert sum(y['pad'] for y in trials)==lock(out)['plan']['rect']['shapes']['dev']['pad']
    report=dict(private_field_rejected=True,arms=tested,pad_trials=trials,
                extra_total=sum(y['extra_work'] for y in trials),bottom_right=checked)
    save(out/'boundaries.json',report)
    print(tested,len(trials),report['extra_total'])

HANDLERS.update(prepare=prepare,qualification=qualification,train=train,sample=sample,replay=replay,score=score,support=support,composition=composition,initial=initial,initial_score=initial_score,account=account,boundaries=boundaries)
if __name__=='__main__':
    out,phase=setup()
    guard()
    HANDLERS[phase](out)
