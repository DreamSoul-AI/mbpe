"""CPU whole-canvas MED diagnostic. Read frozen public noise keys, never image lengths."""
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace
import csv
import gc
import json
import platform

import numpy as np
import torch
from PIL import Image
import cifar10_tile_flow as flow
import cifar10_med_domino as prior
from cifar10_med_domino import med, draw, rect, pack, N, V
from cifar10_med_domino_read import read_archive
from cifar10_tile_flow import net, setup, read, save, sha, guard, rows, write_rows

OLD=Path('tmp/2026-12-13-cifar-med-domino/run-r01')
HISTORY=Path('tmp/2026-12-13-cifar-tile-flow/run-r01')
ARMS={'med':256,'med_hv':1280}
FIXED_SHA='c7a4ce330fde8d8d88610e34e8dc07cc18cf5b795128d45f4eaa5743d3edace1'
BAND=192
TASKS={}


def main():
    out,stage=setup()
    guard()
    TASKS[stage](out)


def digest(blob):
    return sha256(blob).hexdigest()


def freeze_weights(model):
    return {name:net.digest(w.detach().numpy()) for name,w in model.named_parameters()}


def build(arm):
    return flow.make_model('raw' if arm=='med' else 'rect').eval().requires_grad_(False)


def write(f,b):
    with f.open('xb') as stream:
        stream.write(b)


def prepare(out):
    t=clock()
    contract=read(OLD/'fit.json')
    assert sha(OLD/'med.dict')==FIXED_SHA==contract['side']
    assert contract['quota']==[784,225] and not contract['formal']
    prev=read(HISTORY/'lock.json')
    assert not prev['formal'] and prev['ready']
    assert prev['roster']==[dict(identity=f'med-byte-flow-{j:02d}',flow_seed=386000000+j,
                                 constraint_seed=386000100+j) for j in range(12)]
    assert prev['identities'][:80]==contract['fit']
    assert len(prev['identities'])==len(set(prev['identities']))==100
    blocked=contract['forbidden']
    table,rules=prior.dictionary((OLD/'med.dict').read_bytes(),blocked)
    assert len(blocked)==15 and len(table)==1280
    # Only fit packages, never the joint fit/dev type table.
    training=[]
    counts={}
    for arm,v in ARMS.items():
        count=np.zeros(v,dtype=np.int64)
        for i in range(80):
            f=OLD/'wire'/f'{i}.{arm}'
            name,img,tokens,_,_=prior.decode(f.read_bytes(),{'med_hv':(table,rules)},blocked)
            assert name==arm and net.digest(img)==contract['fit'][i]
            assert prior.encode(arm,tokens)==f.read_bytes()
            training.append(dict(arm=arm,i=i,rgb=net.digest(img),frame=sha(f),active=len(tokens)))
            count+=np.bincount(tokens,minlength=v)
        if arm=='med_hv':
            assert not count[blocked].any() and count.sum()==contract['kept']
        else:
            assert count.sum()==N*80
        counts[arm]=count.tolist()
        write(out/(arm+'.prior'),(count+1).astype('<u4').tobytes())
    write_rows(out/'fit_only.csv',training)
    write(out/'med.dict',(OLD/'med.dict').read_bytes())
    identities=prev['roster']
    states={}
    files=[out.parent/'protocol.md',OLD/'fit.json',OLD/'med.dict',HISTORY/'lock.json']
    files+=[Path(mod.__file__) for mod in (prior,net,flow,draw,med,rect,pack)]
    for arm in ARMS:
        m=build(arm)
        assert flow.shared(m)==prev['init']['raw']==prev['init']['rect']
        states[arm]=freeze_weights(m)
        net.archive(out/(arm+'-initial.npz'),{n:w.numpy() for n,w in m.named_parameters()})
    save(out/'binding.json',dict(inputs={str(f):sha(f) for f in files},fit=sha(out/'fit_only.csv'),
            copies={a:sha(out/(a+'-initial.npz')) for a in ARMS},training=False,elapsed=clock()-t))
    save(out/'public.json',dict(protocol=sha(out.parent/'protocol.md'),dictionary=FIXED_SHA,
           blocked=blocked,init=states,shared=prev['init']['raw'],roster=identities,
           prior={a:sha(out/(a+'.prior')) for a in ARMS},seed=291203,nfe=16,band=BAND,
           numpy=np.__version__,torch=torch.__version__,python=platform.python_version(),
           updates=0,formal=False))
    print('12 keys; common model',prev['init']['raw'],[sum(x) for x in counts.values()])


TASKS['prepare']=prepare


def public(out):
    cfg=read(out/'public.json')
    assert cfg['protocol']==sha(out.parent/'protocol.md')
    assert cfg['dictionary']==sha(out/'med.dict')==FIXED_SHA
    assert not cfg['formal'] and cfg['updates']==0 and cfg['nfe']==16
    return cfg


def assets(out,arm,cfg):
    if arm=='med_hv':
        table,_=prior.dictionary((out/'med.dict').read_bytes(),cfg['blocked'])
        a=prior.reader_for(table,cfg['blocked'])
    else:
        a=SimpleNamespace(mode='literal',table=rect.basis(),limit=1,v=256,
                          kinds=[0]*256,support={1:np.arange(256)})
    f=out/(arm+'.prior')
    assert sha(f)==cfg['prior'][arm]
    count=np.frombuffer(f.read_bytes(),dtype='<u4')
    assert len(count)==a.v and np.all(count>0)
    a.cdf={k:count[ids].cumsum(dtype=np.int64) for k,ids in a.support.items()}
    a.model=build(arm)
    assert freeze_weights(a.model)==cfg['init'][arm] and flow.shared(a.model)==cfg['shared']
    return a


def valid_key(key):
    if set(key)!={'identity','flow_seed','constraint_seed'}:
        raise ValueError('illegal external condition')


def make_state(canvas,prefix,key,k):
    valid_key(key)
    if not 0<=k<16 or not k*BAND<=canvas.cursor<=(k+1)*BAND:
        raise ValueError('clock or prefix')
    trial=copy(canvas)
    trial.scan=canvas.scan.copy()
    if canvas.filled is not None:
        trial.filled=canvas.filled.copy()
    a=canvas.reader
    x=[p[1] for p in prefix]
    pos=[p[0] for p in prefix]
    mark=[0]*len(x)
    u=np.random.default_rng([key['flow_seed'],k,0,0]).random(N)
    lookup={}
    while trial.cursor<N:
        at=trial.cursor
        if at<(k+1)*BAND:
            token=int(u[at]*256)
            lookup[at]=len(x)
            mark.append(1)
        else:
            code=trial.available()&7
            w=a.cdf[code]
            token=int(a.support[code][w.searchsorted(u[at]*w[-1],side='right')])
            mark.append(2)
        trial.place(token)
        pos.append(at)
        x.append(token)
    if len(lookup)>BAND or trial.written!=N or not len(lookup):
        raise RuntimeError('query or provisional canvas')
    return dict(x=np.array(x,dtype='u2'),pos=np.array(pos,dtype='u2'),mark=np.array(mark,dtype='u1'),
                k=np.array(k,'i4')),lookup

def choose(canvas,prefix,lookup,key,k,scores):
    # Proposals affect only their own physical noise slot. No length or image field.
    valid_key(key)
    reader=canvas.reader
    stop=(k+1)*BAND
    u=np.random.default_rng([key['constraint_seed'],k,0,1]).random(BAND)
    actions=[]
    while canvas.cursor<stop:
        anchor=canvas.cursor
        j=lookup[anchor]
        code=canvas.available()&7
        allowed=reader.support[code]
        p=float(u[anchor-k*BAND])
        token,lo,hi,_,_=draw.draw(scores[j].astype(np.float64),allowed,p)
        if not (lo<=p<hi and reader.kinds[token]>=0):
            raise ValueError('invalid support or draw')
        canvas.place(token)
        prefix.append((anchor,token))
        actions.append((anchor,j,code,token,p,float(lo),float(hi),canvas.written,canvas.cursor))
    return actions


def close(canvas,prefix,arm):
    # No image is supplied. Serialize only after actual full occupancy.
    values=canvas.stop()
    ids=np.asarray([z[1] for z in prefix],dtype=np.uint16)
    wire=prior.encode(arm,ids)
    rgb=med.restore(values,'med')
    return wire,rgb


def output_files(folder,out,idx,arm,wire,rgb,proof):
    from io import BytesIO
    stem=folder/f'{idx}.{arm}'
    side=(out/'med.dict').read_bytes() if arm=='med_hv' else b''
    write(str_path(stem,'.wire'),wire)
    write(str_path(stem,'.rgb'),rgb.tobytes())
    Image.fromarray(rgb).save(str_path(stem,'.png'))
    with Image.open(str_path(stem,'.png')) as image:
        assert image.mode=='RGB' and image.size==(32,32) and image.tobytes()==rgb.tobytes()
    reread=list(read_archive(BytesIO(side+str_path(stem,'.wire').read_bytes())))
    assert reread==[str_path(stem,'.rgb').read_bytes()]==[rgb.tobytes()]
    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
    raw=pack.scan(med.residual(rgb,'med'))
    assert np.array_equal(raw,proof['residual'])
    with str_path(stem,'.npz').open('xb') as f:
        np.savez(f,**proof)


def str_path(stem,suffix):
    return Path(str(stem)+suffix)


def run_pair(out,folder,cfg,reader,arm,b,track):
    keys=cfg['roster'][2*b:2*b+2]
    assert len(keys)==2
    for key in keys:
        valid_key(key)
    v=reader.v
    ids=[2*b,2*b+1]
    proof=[{},{}]
    calls=[]
    stages=[]
    start=clock()
    canvas=[draw.Canvas(reader) for _ in keys]
    prefix=[[],[]]
    for k in range(16):
        guard()
        a0=clock()
        built=[make_state(z,p,key,k) for z,p,key in zip(canvas,prefix,keys,strict=True)]
        states,lookup=zip(*built)
        batch=flow.tensors(states,v)
        n=int(batch[0].shape[1])
        t1=clock()
        flow.safety(n,2,v)
        if track:
            log=net.Ledger()
            log.track('weights',list(reader.model.parameters()))
            log.track('input',batch)
            t2=clock()
            with log:
                y=flow.forward(reader.model,*batch)
        else:
            t2=clock()
            y=flow.forward(reader.model,*batch)
        t3=clock()
        assert y.shape==(2,n,v)
        scores=y.numpy()
        # Bounded validation scan before sampling. No image-sized scratch mask.
        for j in range(2):
            for row in range(0,n,128):
                if not np.isfinite(scores[j,row:row+128]).all():
                    raise ValueError('nonfinite full projection')
        t4=clock()
        chosen=[choose(canvas[j],prefix[j],lookup[j],keys[j],k,scores[j]) for j in range(2)]
        t5=clock()
        counts=[len(x['x']) for x in states]
        common=dict(k=k,L=n,first=counts[0],second=counts[1],pad=abs(counts[0]-counts[1]),
                    state_s=t1-a0,net_s=t3-t2,scan_s=t4-t3,place_s=t5-t4)
        common['route_s']=sum(common[q] for q in ('state_s','net_s','scan_s','place_s'))
        if track:
            rec=flow.executed(log,2,n,v,False)
            rec.update(common,events=log.history,logits=net.digest(scores))
            calls.append(rec)
            del log
        else:
            calls.append(common)
        for j in range(2):
            x=states[j]
            acts=np.array(chosen[j],dtype=np.float64)
            assert len(acts)>0 and len(lookup[j])>=len(acts)
            if track:
                for q in ('x','pos','mark'):
                    proof[j][f'{k}_{q}']=x[q]
                proof[j][f'{k}_chosen']=acts
                proof[j][f'{k}_scores']=scores[j,acts[:,1].astype(int)].copy()
                proof[j][f'{k}_occupied']=np.frombuffer(bytes(canvas[j].filled) if canvas[j].filled is not None
                             else b'\1'*canvas[j].cursor+b'\0'*(N-canvas[j].cursor),dtype=np.uint8)
            m=x['mark']
            count0,count1,count2=np.bincount(m,minlength=3)
            kind=[reader.kinds[tok] for _,_,_,tok,*_ in chosen[j]]
            legal=sum(len(reader.support[t[2]]) for t in chosen[j])
            assert count0+len(kind)==len(prefix[j]) and count1==len(lookup[j])
            assert int(acts[-1,8])==canvas[j].cursor
            assert (canvas[j].cursor==N)==(k==15)
            stages.append(dict(arm=arm,b=b,i=ids[j],k=k,key=keys[j]['identity'],active=counts[j],
                  paid=n,pad=n-counts[j],columns=v,projected=n*v,known=int(count0),query=int(count1),
                  unused=int(count1)-len(kind),future=int(count2),taken=len(kind),literals=kind.count(0),
                  h=kind.count(1),v=kind.count(2),legal=legal,removed=v*len(kind)-legal,
                  noise_u=N,noise_used=len(x['x'])-int(count0),draw_u=BAND,draw_unused=BAND-len(kind),
                  committed=len(prefix[j]),written=canvas[j].written,cursor=canvas[j].cursor,
                  advanced=canvas[j].cursor-(k+1)*BAND,done=int(canvas[j].cursor==N)))
        del scores,y,batch,states,built,chosen,lookup
    t6=clock()
    frames=[close(z,p,arm) for z,p in zip(canvas,prefix,strict=True)]
    t7=clock()
    results=[]
    for j,(wire,rgb) in enumerate(frames):
        i=ids[j]
        if track:
            proof[j]['residual']=np.frombuffer(bytes(canvas[j].scan),dtype=np.uint8)
            output_files(folder,out,i,arm,wire,rgb,proof[j])
        else:
            assert (folder/f'{i}.{arm}.wire').read_bytes()==wire
            assert (folder/f'{i}.{arm}.rgb').read_bytes()==rgb.tobytes()
        results.append(dict(i=i,identity=keys[j]['identity'],arm=arm,first_stop=len(prefix[j]),
                  written=canvas[j].written,frame_bytes=len(wire),rgb=net.digest(rgb),wire=digest(wire)))
    return dict(arm=arm,b=b,keys=keys,results=results,steps=stages,calls=calls,nfe=len(calls),
                route_s=sum(d['route_s'] for d in calls)+t7-t6,decode_s=t7-t6,
                audit_inclusive_s=t7-start,save_verify_s=clock()-t7,tracked=track)


@torch.no_grad()
def panel(out,track):
    cfg=public(out)
    folder=out/'draw'
    target=folder if track else out/'plain'
    target.mkdir()
    full=clock()
    done=[]
    for b in range(6):
        ordered=list(ARMS)
        if b%2==int(track):
            ordered.reverse()
        for arm in ordered:
            guard()
            gc.collect()
            tic=clock()
            reader=assets(out,arm,cfg)
            setup_s=clock()-tic
            try:
                d=run_pair(out,folder,cfg,reader,arm,b,track)
            except Exception as exc:
                save(target/'failure.json',dict(b=b,arm=arm,done=done,denominator=24,
                     error=repr(exc),identities=cfg['roster'][2*b:2*b+2]))
                raise
            assert freeze_weights(reader.model)==cfg['init'][arm]
            d.update(setup_s=setup_s,version=sha(out/'public.json'))
            f=target/f'{b}.{arm}.json'
            save(f,d)
            done.extend([dict(i=q['i'],arm=arm,proof=sha(f)) for q in d['results']])
            print('B2',b,arm,[v['first_stop'] for v in d['results']],round(d['route_s'],4),
                  'Lmax',max(v['L'] for v in d['calls']),flush=True)
            del d,reader
    save(target/'panel.json',dict(completed=done,denominator=24,failures=0,
              seconds=clock()-full,public=sha(out/'public.json'),trained=False,formal=False))


TASKS['draw']=lambda out:panel(out,True)
TASKS['plain']=lambda out:panel(out,False)


def proven(out,track=True):
    cfg=public(out)
    here=out/('draw' if track else 'plain')
    seal=read(here/'panel.json')
    assert seal['public']==sha(out/'public.json') and seal['failures']==0 and seal['denominator']==24
    checks={(t['i'],t['arm']):t['proof'] for t in seal['completed']}
    assert len(checks)==24
    for arm in ARMS:
        for b in range(6):
            f=here/f'{b}.{arm}.json'
            assert sha(f)==checks[2*b,arm]==checks[2*b+1,arm]
            d=read(f)
            assert d['keys']==cfg['roster'][2*b:2*b+2] and d['version']==seal['public']
            assert d['tracked']==track and d['arm']==arm and d['b']==b and d['nfe']==16
            yield d


def totals(records,cols):
    return {k:sum(it[k] for it in records) for k in cols}


FIELDS=('active','pad','paid','known','query','unused','future','taken','projected','legal','removed',
        'literals','h','v','noise_u','noise_used','draw_u','draw_unused')
PARTS=('qkv','qk','av','project','expand','contract','head','total')
TIMES=('state_s','net_s','scan_s','place_s')


def work(L,v):
    # Single-example share of an actual B2 forward, including its PAD.
    D=24
    f=dict(qkv=6*L*D**2,project=2*L*D**2,qk=2*L*L*D,av=2*L*L*D,
           expand=8*L*D**2,contract=8*L*D**2,head=2*L*D*v)
    f['total']=sum(f.values())
    return f


def bill(out):
    steps=[]
    images=[]
    batches=[]
    events=[]
    totals_arm={}
    f=out/'draw'
    for d in proven(out):
        b,arm=d['b'],d['arm']
        v=ARMS[arm]
        assert len(d['steps'])==32 and len(d['calls'])==16
        for k,call in enumerate(d['calls']):
            n=call['L']
            both=d['steps'][k*2:k*2+2]
            assert n==max(row['active'] for row in both)
            assert sum(x['pad'] for x in both)==call['pad']
            expense=work(n,v)
            assert call['active_shape']==[2,n,v] and call['paid']==2*n
            assert len(call['matrices'])==7 and call['work']==2*expense['total']
            assert all(x['flop']==2*expense[x['section']] for x in call['matrices'])
            assert call['peak']==max(q['live'] for q in call['events'])
            assert sum(t['size'] for t in call['peaks']['forward']['tensors'])==call['peak']
            events.append(dict(b=b,k=k,arm=arm,L=n,work=call['work'],L0=call['first'],L1=call['second'],
                 pad=call['pad'],peak=call['peak'],peak_op=call['peaks']['forward']['op'],
                 rss=call['rss'],free=call['free'],head=call['head'],logits=call['logits']))
            for x in both:
                assert x['active']==x['known']+x['query']+x['future']==n-x['pad']
                assert x['projected']==n*v and x['unused']==x['query']-x['taken']
                assert x['draw_unused']==x['unused']+BAND-x['query']
                assert x['taken']==sum(x[key] for key in ('h','v','literals'))
                assert x['legal']+x['removed']==v*x['taken']
                assert x['done']==int(k==15)
                steps.append(dict(**x,**expense))
        for row in d['results']:
            i=row['i']
            s=[y for y in steps if y['arm']==arm and y['i']==i]
            assert [x['k'] for x in s]==list(range(16))
            assert sha(f/f'{i}.{arm}.rgb')==row['rgb'] and sha(f/f'{i}.{arm}.wire')==row['wire']
            sums=totals(s,FIELDS+PARTS)
            assert row['first_stop']==sums['taken']==s[-1]['committed']==N-sums['h']-sums['v']
            assert s[-1]['written']==s[-1]['cursor']==N and s[-1]['future']==0
            assert sums['paid']==sum(z['L'] for z in d['calls'])
            images.append(dict(**row,b=b,**sums,min_L=min(t['active'] for t in s),max_L=max(t['active'] for t in s),
                    last_active=s[-1]['active'],last_paid=s[-1]['paid'],last_unused=s[-1]['unused'],
                    last_pad=s[-1]['pad'],posthoc_difference=sums['paid']-16*row['first_stop'],
                    static=16*work(N,v)['total'],sha_npz=sha(f/f'{i}.{arm}.npz'),sha_png=sha(f/f'{i}.{arm}.png')))
        z=images[-2:]
        aggregate=totals(z,FIELDS+PARTS+('frame_bytes','static','posthoc_difference'))
        assert aggregate['total']==sum(t['work'] for t in d['calls'])
        batches.append(dict(arm=arm,b=b,nfe=16,first=z[0]['taken'],second=z[1]['taken'],
                   max_stop=max(t['taken'] for t in z),max_L=max(t['L'] for t in d['calls']),
                   peak=max(t['peak'] for t in d['calls']),**aggregate,**totals(d['calls'],TIMES),
                   decode_s=d['decode_s'],route_s=d['route_s'],setup_s=d['setup_s'],save_verify_s=d['save_verify_s']))
    for arm in ARMS:
        sub=[y for y in batches if y['arm']==arm]
        total=totals(sub,FIELDS+PARTS+('frame_bytes','static','posthoc_difference','nfe','route_s','setup_s','decode_s','save_verify_s')+TIMES)
        side=4232 if arm=='med_hv' else 0
        # Frozen source table is needed at generation time only, not for decoding the RGB.
        prior_size=(out/(arm+'.prior')).stat().st_size
        total.update(peak=max(y['peak'] for y in sub),side=side,prior=prior_size,images=12,
               max_L=max(y['max_L'] for y in sub),shared=side+total['frame_bytes'],
               private=12*side+total['frame_bytes'],classes=ARMS[arm])
        assert total['nfe']==96 and total['projected']==total['paid']*ARMS[arm]
        totals_arm[arm]=total
        print(arm,total['total'],total['peak'],total['paid'],total['taken'])
    comparisons=[]
    for b in range(6):
        x,y=[next(z for z in batches if z['b']==b and z['arm']==a) for a in ARMS]
        comparisons.append(dict(b=b,work_saved=1-y['total']/x['total'],peak_saved=1-y['peak']/x['peak'],
                         more_head=y['head']-x['head'],less_attention=x['qk']+x['av']-y['qk']-y['av'],
                         paid_saved=x['paid']-y['paid'],work_pass=100*y['total']<=95*x['total'],peak_pass=y['peak']<=x['peak']))
    a,c=totals_arm.values()
    checks={'peak':c['peak']<=a['peak'],'flop':c['total']*100<=a['total']*95,'coverage':len(images)==24}
    for name,data in [('steps',steps),('images',images),('batches',batches),('pairs',comparisons),('events',events)]:
        write_rows(out/(name+'.csv'),data)
    save(out/'bill.json',dict(arms=totals_arm,checks=checks,passed=all(checks.values()),
             work_saved=1-c['total']/a['total'],peak_saved=1-c['peak']/a['peak'],
             hypothetical_static=1-c['static']/a['total'],tracked_mats=7*len(events),
             files={key:sha(out/(key+'.csv')) for key in ['steps','images','batches','pairs','events']},
             panel=sha(f/'panel.json'),training=False))
    print(checks)


TASKS['bill']=bill


def screened(out):
    cfg=public(out)
    parent=read(out/'bill.json')
    assert parent['panel']==sha(out/'draw/panel.json')
    for key,h in parent['files'].items():
        assert sha(out/(key+'.csv'))==h
    return cfg,parent


def check_fail(cases,label,fn):
    try:
        fn()
    except (ValueError,RuntimeError) as exc:
        cases[label]=str(exc)
        return
    raise AssertionError('accepted '+label)


@torch.no_grad()
def stress(out):
    from io import BytesIO
    cfg,summary=screened(out)
    arm='med_hv'
    a=assets(out,arm,cfg)
    h=a.kinds.index(1)
    v=a.kinds.index(2)
    keys=cfg['roster'][:2]
    cases={}
    for field in ('pixels','true_count','labels','layout','reference','target_mask'):
        bad=dict(keys[0])
        bad[field]=0
        check_fail(cases,field,lambda:make_state(draw.Canvas(a),[],bad,0))
    z=draw.Canvas(a)
    check_fail(cases,'hidden sentinel',lambda:prior.legal_step(z,cfg['blocked'][0]))
    check_fail(cases,'early stop',z.stop)
    check_fail(cases,'EOS',lambda:prior.legal_step(z,1280))
    check_fail(cases,'time',lambda:make_state(z,[],keys[0],16))
    # H from (1,0) and V from (0,1) compete for the same fresh point.
    for token in [0,0,0,v,0,0]:
        prior.legal_step(z,token)
    assert z.cursor==6
    check_fail(cases,'occupied neighbor',lambda:prior.legal_step(z,h))
    empty=np.array([],dtype=np.int64)
    check_fail(cases,'no support',lambda:draw.draw(np.zeros(V),empty,0))
    check_fail(cases,'nan',lambda:draw.draw(np.full(V,np.nan),a.support[1],.5))
    check_fail(cases,'u1',lambda:draw.draw(np.zeros(V),a.support[1],1.))
    check_fail(cases,'lost mass',lambda:draw.draw(np.arange(V)*-1000.,a.support[1],.5))
    # All three channels of the odd row jump into the next band.
    z=draw.Canvas(a)
    prefix=[]
    while z.cursor<BAND:
        j=z.cursor
        tok=v if rect.COORD[j][0]==1 else j%256
        prefix.append((j,tok))
        prior.legal_step(z,tok)
    assert z.written==288
    trial,query=make_state(z,prefix,keys[0],1)
    assert len(query)==96 and all(rect.COORD[p][0]==3 for p in query)
    assert not any(z.filled[p] for p in query) and z.written==288
    assert np.array_equal(trial['pos'][trial['mark']==1],list(query))
    cut=dict(previous=len(prefix),written=z.written,cursor=z.cursor,queries=len(query),
             skipped=BAND-len(query),length=len(trial['x']),V_id=v)
    # All literals are possible, including in the very last row.
    z=draw.Canvas(a)
    tail=[]
    stream=[]
    for j in range(N):
        if j>=N-12:
            tail.append(dict(anchor=j,mask=z.available()&7,allowed=len(a.support[z.available()&7])))
        if j==N-1:
            assert z.available()&7==1
            check_fail(cases,'right overflow',lambda:prior.legal_step(z,h))
            check_fail(cases,'down overflow',lambda:prior.legal_step(z,v))
            check_fail(cases,'one slot missing',z.stop)
        tok=(23*j+17)%256
        stream.append((j,tok))
        prior.legal_step(z,tok)
    check_fail(cases,'extra word',lambda:prior.legal_step(z,0))
    wire,rgb=close(z,stream,arm)
    side=(out/'med.dict').read_bytes()
    assert list(read_archive(BytesIO(side+wire)))==[rgb.tobytes()]
    check_fail(cases,'truncated frame',lambda:list(read_archive(BytesIO(side+wire[:-1]))))
    check_fail(cases,'hidden extra byte',lambda:list(read_archive(BytesIO(side+wire+b'a'))))
    write_rows(out/'tail.csv',tail)
    write(out/'fallback.wire',wire)
    save(out/'boundary.json',dict(cross=cut,fallback=dict(tokens=len(stream),frame=len(wire),
          rgb=net.digest(rgb),wire=digest(wire)),reject=cases))

    states=[make_state(draw.Canvas(a),[],key,0) for key in keys]
    # Same prefix, same public states as primary; pad inactive tails before the network.
    for i,(state,_) in enumerate(states):
        with np.load(out/'draw'/f'{i}.{arm}.npz',allow_pickle=False) as f:
            for tag in ('x','pos','mark'):
                assert np.array_equal(state[tag],f['0_'+tag])
    src=flow.tensors([d[0] for d in states],V)
    batch=tuple(torch.nn.functional.pad(x,(0,N-x.shape[1]),value=V if i==0 else 0)
                if x.ndim==2 else x for i,x in enumerate(src))
    del src
    flow.safety(N,2,V)
    log=net.Ledger()
    log.track('weights',list(a.model.parameters()))
    log.track('input',batch)
    with log:
        scores=flow.forward(a.model,*batch)
    ref=flow.executed(log,2,N,V,False)
    assert ref['work']*96==summary['arms'][arm]['static']
    assert torch.isfinite(scores).all()
    checked=[]
    for i,(_,lookup) in enumerate(states):
        z=draw.Canvas(a)
        acts=choose(z,[],lookup,keys[i],0,scores[i].numpy())
        with np.load(out/'draw'/f'{i}.{arm}.npz',allow_pickle=False) as f:
            old=f['0_chosen']
            val=scores[i].numpy()[old[:,1].astype(int)]
            err=np.abs(val-f['0_scores'])
            checked.append(dict(i=i,original=len(old),static=len(acts),absolute_max=float(err.max()),
                      differing_elements=int(np.count_nonzero(err)),same_actions=bool(
                        np.array_equal(np.asarray(acts)[:,:5],old[:,:5]))))
    ref.update(events=log.history,linked=checked,padding=N*2-int(batch[1].sum()),
               observed_calls=1,counterfactual_calls=96,counterfactual_work=ref['work']*96)
    save(out/'static.json',ref)
    print(cut,'rejected',len(cases),'static',ref['work'],ref['peak'],checked)


TASKS['stress']=stress


def prefix_at(a,words,k):
    """Return before reading the first teacher word at or beyond this clock."""
    z=draw.Canvas(a)
    past=[]
    while z.cursor<k*BAND:
        token=int(words[len(past)])
        if token<0 or token>=a.v or a.kinds[token]<0:
            raise ValueError('invalid training prefix')
        past.append((z.cursor,token))
        z.place(token)
    return z,past


def design_input(a,words,k,seed):
    z,past=prefix_at(a,words,k)
    key=dict(identity='fit-only',flow_seed=seed,constraint_seed=0)
    state,lookup=make_state(z,past,key,k)
    return z,past,state,lookup


def training_labels(z,n,words,k,lookup):
    targets=[]
    while z.cursor<(k+1)*BAND:
        current=z.cursor
        tok=int(words[n+len(targets)])
        mask=z.available()&7
        if tok not in z.reader.support[mask]:
            raise ValueError('invalid target')
        targets.append((lookup[current],tok,mask))
        z.place(tok)
    return np.asarray(targets,dtype=np.int32)


def design(out):
    cfg,summary=screened(out)
    if not summary['passed']:
        raise RuntimeError('No conditional pilot nomination')
    assert sha(out/'fit_only.csv')==read(out/'binding.json')['fit']
    fmeta={(x['arm'],int(x['i'])):x for x in rows(out/'fit_only.csv')}
    assert set(i for a,i in fmeta)==set(range(80))
    seed=cfg['seed']
    clock_plan=flow.batches(seed,80)
    order=[next(clock_plan) for _ in range(40)]
    old_shape=HISTORY/'shape.csv'
    assert sha(old_shape)==read(HISTORY/'lock.json')['states']
    base=[d for d in rows(old_shape) if d['role']=='fit' and d['arm']=='raw']
    assert order==[[int(y['i']),int(y['j'])] for y in base]
    target=2**36
    outdir=out/'plan'
    outdir.mkdir()
    ledger=[]
    images=[]
    proposed={}
    for arm in ARMS:
        a=assets(out,arm,cfg)
        funding=flow.CompleteBudget(target)
        closed=False
        for step,pair in enumerate(order):
            guard()
            rng=np.random.default_rng([seed,131226,step])
            ks=rng.integers(16,size=2)
            seeds=rng.integers(2**31,size=2)
            assert list(ks)==[int(base[step][f'k{j}']) for j in (0,1)]
            batch=[]
            stash={}
            for j,(i,k,random_seed) in enumerate(zip(pair,ks,seeds,strict=True)):
                k=int(k)
                current=fmeta[arm,i]
                source=OLD/'wire'/f'{i}.{arm}'
                assert sha(source)==current['frame']
                data=source.read_bytes()
                n=int(current['active'])
                words=pack.unpack(data[14:],n) if arm=='med_hv' else np.frombuffer(data[14:],np.uint8)
                zs,past,state,lookup=design_input(a,words,k,int(random_seed))
                observed=len(past)
                # Remove all future words. First public tensors must be identical.
                z2,p2,x2,q2=design_input(a,words[:observed],k,int(random_seed))
                assert p2==past and q2==lookup and all(np.array_equal(state[t],x2[t]) for t in state)
                # A different legal continuation. It has its own length and targets.
                alternate=list(map(int,words[:observed]))
                while z2.cursor<N:
                    symbol=(z2.cursor*17+i+31)%256
                    alternate.append(symbol)
                    z2.place(symbol)
                z3,p3,x3,q3=design_input(a,alternate,k,int(random_seed))
                assert p3==past and q3==lookup and all(np.array_equal(state[t],x3[t]) for t in state)
                alt=training_labels(z3,observed,alternate,k,q3)
                labels=training_labels(zs,observed,words,k,lookup)
                assert np.all(state['mark'][labels[:,0]]==1) and len(labels)<=len(lookup)
                assert not np.array_equal(labels,alt)
                images.append(dict(arm=arm,i=i,step=step,k=k,seed=int(random_seed),known=observed,
                         truth=n,other=len(alternate),queries=len(lookup),targets=len(labels),other_targets=len(alt),
                         source_rgb=current['rgb'],active=len(state['x']),same_input=True))
                batch.append(state)
                stash.update({str(j)+t:v for t,v in state.items()})
                stash[f'{j}targets']=labels
            prefix=f'{step:02d}.{arm}.npz'
            net.archive(outdir/prefix,stash)
            x,active,pos,mark,time=flow.tensors(batch,a.v)
            true_active=int(active.sum())
            L=x.shape[1]
            spec=net.paid(2,L,a.v,'global')
            cost=spec['total']
            assert 6*work(L,a.v)['total']==cost
            take=not closed and funding.fits_closer(cost)
            if take:
                funding.commit(cost)
            elif not closed:
                closed=True
                first_excluded=cost
            ledger.append(dict(arm=arm,step=step,i=pair[0],j=pair[1],k0=int(ks[0]),k1=int(ks[1]),
                      selected=int(take),active=true_active,pad=int((~active).sum()),queries=int((mark==1).sum()),
                      labels=sum(len(stash[f'{t}targets']) for t in range(2)),
                      file=prefix,proof=sha(outdir/prefix),**spec))
        assert closed
        sub=[d for d in ledger if d['arm']==arm and d['selected']]
        proposed[arm]=dict(steps=funding.steps,estimate=funding.total,ratio=funding.total/target,
                   following=first_excluded,max_L=max(d['L'] for d in sub),
                   **totals(sub,('active','pad','paid','queries','labels','head','qk','av')))
    vals=[x['estimate'] for x in proposed.values()]
    matched=all(abs(n-target)*100<=5*target for n in vals) and 100*(max(vals)-min(vals))<=5*target
    write_rows(out/'plan_steps.csv',ledger)
    write_rows(out/'plan_inputs.csv',images)
    save(out/'plan.json',dict(estimated=proposed,common_update_limit=min(x['steps'] for x in proposed.values()),
                 fit_steps=len(order),matches=matched,target=target,source=sha(old_shape),
                 schedule=sha(out/'plan_steps.csv'),identities=sha(out/'plan_inputs.csv'),
                 executed_updates=0,executed_backwards=0,formal=False))
    print('shape-only',proposed,matched)


TASKS['design']=design


def geometry_work(z):
    # Count actual occupancy tests in the existing H, V, square order. Square
    # support is AND-masked away but the legacy checker still visits it.
    reader=z.reader
    if z.filled is None:
        return 1,0,0
    bits=1
    hv=square=0
    for e,part in enumerate(reader.geom[z.cursor][1:],1):
        if not part:
            continue
        for addr in part[1:]:
            if e==3:
                square+=1
            else:
                hv+=1
            if z.filled[addr]:
                break
        else:
            bits|=1<<e
    assert bits==z.available()
    return bits&7,hv,square


def quantities(scores,marks,a):
    # Offline only. Compare the pre-mask normalizer to the exact legal mass.
    valid=np.asarray(a.kinds)
    groups=np.bincount(marks,minlength=8)
    assert groups.sum()==sum(groups[j] for j in (1,3,5,7))
    stats=dict(mask1=int(groups[1]),mask3=int(groups[3]),mask5=int(groups[5]),mask7=int(groups[7]),
               masked_mass=0.,disabled_mass=0.,legal_log_cost=0.,literal_mass=0.,h_mass=0.,v_mass=0.)
    for code in (1,3,5,7):
        cut=scores[marks==code].astype(np.float64)
        if not len(cut):
            continue
        p=np.exp(cut-cut.max(1,keepdims=True))
        p/=p.sum(1,keepdims=True)
        ids=a.support[code]
        total=p[:,ids].sum(1)
        assert np.all((total>0)&(total<=1+1e-12))
        stats['masked_mass']+=float(np.maximum(1-total,0).sum()) if a.v>256 else 0.
        stats['disabled_mass']+=float(p[:,valid<0].sum())
        stats['legal_log_cost']+=float(-np.log(total).sum()) if a.v>256 else 0.
        for kind,name in enumerate(('literal_mass','h_mass','v_mass')):
            subset=ids[valid[ids]==kind]
            stats[name]+=float((p[:,subset].sum(1)/total).sum())
    return stats


def controller(out):
    from sys import getsizeof
    cfg,summary=screened(out)
    def deep(obj,seen):
        if id(obj) in seen:
            return 0
        seen.add(id(obj))
        own=getsizeof(obj)
        if isinstance(obj,(list,tuple)):
            own+=sum(deep(z,seen) for z in obj)
        if isinstance(obj,dict):
            own+=sum(deep(k,seen)+deep(v,seen) for k,v in obj.items())
        return own
    report=[]
    runtime={}
    for arm,v in ARMS.items():
        a=assets(out,arm,cfg)
        runtime[arm]=dict(cdf=sum(x.nbytes for x in a.cdf.values()),
          indices=sum(x.nbytes for x in a.support.values()),
          tables_py=deep({k:x for k,x in vars(a).items() if k!='model'},set()),
          parameter_bytes=sum(w.numel()*w.element_size() for w in a.model.parameters()),
          max_finite_test=min(128,N)*v,per_row_double=v*8,
          max_allowed=len(a.support[max(a.support)]),rng_doubles_per_image_per_step=N+BAND)
        for i in range(12):
            z=draw.Canvas(a)
            with np.load(out/'draw'/f'{i}.{arm}.npz',allow_pickle=False) as files:
                for k in range(16):
                    guard()
                    get=lambda key: files[str(k)+'_'+key]
                    x,pos,mark,chosen,scores=map(get,('x','pos','mark','chosen','scores'))
                    y=copy(z)
                    y.scan=z.scan.copy()
                    if z.filled is not None:
                        y.filled=z.filled.copy()
                    proposed=0
                    counts=dict(noise_checks=0,noise_hv=0,noise_sq=0,noise_draws=0,noise_write=0,
                                final_checks=0,final_hv=0,final_sq=0,final_write=0,
                                across=0,provisional_cross=0,placed_h=0,placed_v=0,
                                incoming=z.written-k*BAND)
                    before=z.written
                    for t,addr,tag in zip(x,pos,mark,strict=True):
                        if tag==0:
                            continue
                        assert y.cursor==addr
                        if tag==2:
                            code,hread,sread=geometry_work(y)
                            counts['noise_checks']+=1
                            counts['noise_hv']+=hread
                            counts['noise_sq']+=sread
                            counts['noise_draws']+=1
                            assert a.kinds[t]>=0 and (1<<a.kinds[t])&code
                        else:
                            assert t<256
                        y.place(int(t))
                        proposed+=1
                    assert y.written==N
                    counts['noise_write']=y.written-before
                    counts['provisional_cross']=int((mark==1).sum())-len(chosen)
                    for point in chosen:
                        anchor,row,mask,tok=map(int,point[:4])
                        assert z.cursor==anchor and pos[row]==anchor and mark[row]==1
                        code,hread,sread=geometry_work(z)
                        assert code==mask
                        counts['final_checks']+=1
                        counts['final_hv']+=hread
                        counts['final_sq']+=sread
                        counts['placed_h']+=int(a.kinds[tok]==1)
                        counts['placed_v']+=int(a.kinds[tok]==2)
                        z.place(tok)
                    counts['final_write']=z.written-before
                    counts['across']=z.written-(k+1)*BAND
                    assert counts['incoming']+counts['final_write']==BAND+counts['across']
                    assert int((mark==1).sum())==BAND-counts['incoming']
                    assert counts['incoming']+counts['provisional_cross']+len(chosen)==BAND
                    masks=chosen[:,2].astype(int)
                    stat=quantities(scores,masks,a)
                    norms=sum(len(a.support[j]) for j in masks)
                    assert abs(stat['h_mass']+stat['v_mass']+stat['literal_mass']-len(chosen))<1e-8
                    report.append(dict(arm=arm,i=i,k=k,taken=len(chosen),provisional=proposed,
                         scan_copy=N,filled_copy=N if v>256 else 0,shape_tests=3*(counts['noise_checks']+
                         counts['final_checks']) if v>256 else 0,exps=norms,removed=v*len(chosen)-norms,
                         **counts,**stat))
            assert z.written==N
            assert z.stop().shape==(32,32,3)
    write_rows(out/'controller.csv',report)
    aggregate=[]
    for a in ARMS:
        sub=[row for row in report if row['arm']==a]
        all_rows=totals(sub,list(report[0])[3:])
        original=summary['arms'][a]
        assert all_rows['taken']==original['taken'] and all_rows['exps']==original['legal']
        assert all_rows['across']==all_rows['incoming'] and all_rows['final_write']==12*N
        for k in [-1]+list(range(16)):
            part=[row for row in sub if k==-1 or row['k']==k]
            aggregate.append(dict(arm=a,k=k,**totals(part,list(part[0])[3:])))
        print(a,'incoming',all_rows['incoming'],'taken',all_rows['taken'],'masked probability',
              all_rows['masked_mass']/all_rows['taken'])
    write_rows(out/'controller_by_k.csv',aggregate)
    save(out/'tables.json',runtime)


TASKS['controller']=controller


@torch.no_grad()
def isolated(out,arm):
    import sys
    import weakref
    process=net.psutil.Process()
    def sample():
        mem=process.memory_info()
        return dict(rss=mem.rss,high_water=mem.peak_wset,private=mem.private)
    cfg=public(out)
    keys=cfg['roster'][:2]
    before=sample()
    reader=assets(out,arm,cfg)
    del cfg
    gc.collect()
    ready=sample()
    deny=False
    rejected=[]
    def audit(event,details):
        if event=='open' and deny:
            rejected.append(str(details[0]))
            raise PermissionError('opened a file inside request')
    sys.addaudithook(audit)
    watchdog=[]
    released=[]
    deny=True
    try:
        canvas=[draw.Canvas(reader) for key in keys]
        prefix=[[],[]]
        for k in range(16):
            guard()
            if released:
                assert released[-1]() is None
            built=[make_state(z,p,key,k) for z,p,key in zip(canvas,prefix,keys,strict=True)]
            states,lookup=zip(*built)
            batch=flow.tensors(states,reader.v)
            n=batch[0].shape[1]
            flow.safety(n,2,reader.v)
            y=flow.forward(reader.model,*batch)
            ref=weakref.ref(y)
            storage=net.StorageWeakRef(y.untyped_storage())
            scores=y.numpy()
            for j in range(2):
                for offset in range(0,n,128):
                    if not np.isfinite(scores[j,offset:offset+128]).all():
                        raise ValueError('nonfinite')
            active=sample()
            for j in range(2):
                choose(canvas[j],prefix[j],lookup[j],keys[j],k,scores[j])
            del scores,y,batch,built,states,lookup
            released.append(ref)
            assert ref() is None and storage.expired()
            watchdog.append(dict(k=k,L=n,active=active,after=sample(),storage_expired=True))
        frames=[close(z,p,arm) for z,p in zip(canvas,prefix,strict=True)]
        done=sample()
    finally:
        deny=False
    assert not rejected
    expected=read(out/'draw'/f'0.{arm}.json')
    assert [v['L'] for v in watchdog]==[v['L'] for v in expected['calls']]
    for i,(wire,rgb) in enumerate(frames):
        assert (out/'draw'/f'{i}.{arm}.wire').read_bytes()==wire
        assert (out/'draw'/f'{i}.{arm}.rgb').read_bytes()==rgb.tobytes()
    save(out/f'isolated-{arm}.json',dict(arm=arm,b=0,keys=keys,watchdog=watchdog,baseline=before,ready=ready,
           end=done,high_increase=done['high_water']-ready['high_water'],files_read=0,
           outputs_identical=True,python_open_hook=True,verified_after=True,source=sha(out/'public.json')))
    print(arm,'isolated, matched',ready,done)


TASKS['isomed']=lambda out:isolated(out,'med')
TASKS['isohv']=lambda out:isolated(out,'med_hv')


def plan_call(out,q):
    if q['role']!='fit' or not q['selected']:
        raise ValueError('not a budgeted fit batch')
    file=out/'plan'/q['file']
    assert sha(file)==q['proof']
    inputs=[]
    with np.load(file,allow_pickle=False) as arrays:
        for j in (0,1):
            inputs.append({k:arrays[str(j)+k] for k in ('x','mark','pos','k')})
    batch=flow.tensors(inputs,ARMS[q['arm']])
    assert batch[0].shape==(2,int(q['L']))
    return batch


def legal_labels(out,q,a,batch,logits):
    # Observer only. Labels and support are loaded after the model returns.
    with np.load(out/'plan'/q['file'],allow_pickle=False) as arrays:
        records=[]
        for j in range(2):
            y=arrays[f'{j}targets']
            records.append(np.column_stack((np.full(len(y),j),y)))
    coords=np.concatenate(records)
    assert len(coords)==int(q['labels'])==len(set(map(tuple,coords[:,:2])))
    which,slot,target,mask=torch.as_tensor(coords,dtype=torch.long).T
    assert (batch[3][which,slot]==1).all()
    assert batch[1][which,slot].all() and torch.isfinite(logits).all()
    # Batch denominator is the actual number of teacher anchors, not allocated rows.
    avail=torch.zeros((8,a.v),dtype=torch.bool)
    for code,idx in a.support.items():
        avail[code,idx]=True
    assert avail[mask,target].all()
    selected=logits[which,slot].to(torch.float64).masked_fill(~avail[mask],-torch.inf)
    loss=torch.nn.functional.cross_entropy(selected,target,reduction='sum')/len(target)
    return loss,coords


@torch.no_grad()
def qualify(out):
    cfg,proof=screened(out)
    plan=read(out/'plan.json')
    assert proof['passed'] and plan['matches']
    assert sha(out/'plan_steps.csv')==plan['schedule']
    records=[]
    bins=[]
    for arm,v in ARMS.items():
        a=assets(out,arm,cfg)
        states=freeze_weights(a.model)
        by_k=np.zeros((16,4),np.int64)
        for q in rows(out/'plan_steps.csv'):
            if arm!=q['arm'] or int(q['selected'])!=1:
                continue
            q.update(role='fit',selected=True)
            assert sorted([int(q['i']),int(q['j'])])[-1]<80
            batch=plan_call(out,q)
            n=batch[0].shape[1]
            flow.safety(n,2,v)
            log=net.Ledger()
            log.track('weights',list(a.model.parameters()))
            log.track('input',batch)
            with log:
                scores=flow.forward(a.model,*batch)
            res=flow.executed(log,2,n,v,False)
            assert 3*res['work']==int(q['total'])
            assert all(not w.requires_grad and w.grad is None for w in a.model.parameters())
            loss,coords=legal_labels(out,q,a,batch,scores)
            independent=0.
            raw=scores.numpy()
            for j,slot,tok,code in coords:
                allowed=a.support[int(code)]
                s=raw[j,slot].astype(np.float64)
                top=s[allowed].max()
                independent+=top+np.log(np.exp(s[allowed]-top).sum())-s[tok]
            err=abs(independent/len(coords)-float(loss))
            assert err<1e-10
            for j in (0,1):
                k=int(q['k'+str(j)])
                target=coords[coords[:,0]==j]
                by_k[k]+=np.array([1,int((batch[3][j]==1).sum()),len(target),int((target[:,2]>=256).sum())])
            records.append(dict(arm=arm,step=int(q['step']),pair=q['i']+'-'+q['j'],L=n,paid=res['paid'],
                         labels=len(coords),forward=res['work'],estimated_train=3*res['work'],peak=res['peak'],
                         logits=net.digest(raw),denominator_error=err))
            del scores,raw,loss,coords,batch,log,res
        assert freeze_weights(a.model)==states
        for k,vals in enumerate(by_k):
            count,queries,labels,pairs=map(int,vals)
            bins.append(dict(arm=arm,k=k,images=count,queries=queries,labels=labels,unused=queries-labels,pairs=pairs))
        assert int(sum(by_k[:,2]))==plan['estimated'][arm]['labels']
        print(arm,'fit front',int(sum(by_k[:,0])),'images; k missing',np.where(~by_k[:,0].astype(bool))[0])
    write_rows(out/'fit_forward.csv',records)
    write_rows(out/'fit_clock.csv',bins)
    save(out/'qualify.json',dict(plan=sha(out/'plan.json'),calls=len(records),
         denied_labels=0,loss_disagreement=max(t['denominator_error'] for t in records),
         observed_forward=sum(t['forward'] for t in records),backwards=0,updates=0,formal=False))


TASKS['qualify']=qualify


def extremal_input(a,key,k,setting):
    """Construct prefixes only. No generated output or terminal constraint involved."""
    z=draw.Canvas(a)
    past=[]
    horizontal=a.kinds.index(1)
    vertical=a.kinds.index(2)
    while z.cursor<k*BAND:
        j=z.cursor
        row=rect.COORD[j][0]
        if setting=='max_pairs':
            tok=vertical if row==2*k-1 else horizontal
        elif setting=='horizontal':
            tok=horizontal
        elif setting=='single':
            tok=(j*29+13)%256
        elif setting in (2,3):
            tok=horizontal if len(past)<setting else j%256
        else:
            raise ValueError('unregistered construction')
        prior.legal_step(z,tok)
        past.append((j,tok))
    count=z.written-len(past)
    n={'max_pairs':96*k+48*int(k>0),'horizontal':96*k,'single':0,2:2,3:3}[setting]
    assert n==count
    state,query=make_state(z,past,key,k)
    assert len(query)==(BAND//2 if setting=='max_pairs' and k else BAND)
    return state,count


def peak_terms(call):
    n=call['active_shape'][1]
    result=[0,0,0]
    for t in call['peaks']['forward']['tensors']:
        deg=sum(dim in (n,n*2) for dim in t['shape'])
        term,rem=divmod(t['size'],n**deg)
        assert not rem and deg<3
        result[deg]+=term
    assert sum(q*n**p for p,q in enumerate(result))==call['peak']
    return result


@torch.no_grad()
def envelope(out):
    cfg,summary=screened(out)
    data=list(proven(out))
    a=assets(out,'med_hv',cfg)
    ref=summary['arms']['med']['peak']
    traces=[c for d in data if d['arm']=='med_hv' for c in d['calls']]
    static=read(out/'static.json')
    traces.append(static)
    edges=[]
    for count in (2,3):
        pair=[extremal_input(a,key,15,count)[0] for key in cfg['roster'][:2]]
        batch=flow.tensors(pair,V)
        n=int(batch[0].shape[1])
        assert n==N-count
        flow.safety(n,2,V)
        log=net.Ledger()
        log.track('weights',list(a.model.parameters()))
        log.track('input',batch)
        with log:
            scores=flow.forward(a.model,*batch)
        info=flow.executed(log,2,n,V,False)
        info.update(events=log.history,prefix_pairs=count,within=info['peak']<=ref)
        assert info['within']==(count==3)
        assert torch.isfinite(scores).all()
        traces.append(info)
        edges.append(info)
        del scores,log,batch
    save(out/'two_three.json',edges)
    forms={tuple(peak_terms(t)) for t in traces}
    assert len(forms)==1
    c,b,a2=forms.pop()
    assert c>0 and b>0 and a2>0
    def bound(n):
        return c+b*n+a2*n*n
    # All 99 traces must share the same event graph and fit each live-byte term.
    from fractions import Fraction as F
    lengths=[t['active_shape'][1] for t in traces]
    distinct=sorted(set(lengths))
    pivots=[lengths.index(x) for x in [distinct[0],distinct[len(distinct)//2],distinct[-1]]]
    graph=[]
    for idx,e in enumerate(zip(*(t['events'] for t in traces),strict=True)):
        assert len({t['op'] for t in e})==1
        cx=bx=ax=0
        for i,j,h in (pivots,pivots[1:]+pivots[:1],pivots[2:]+pivots[:2]):
            coef=F(e[i]['live'],(lengths[i]-lengths[j])*(lengths[i]-lengths[h]))
            cx+=coef*lengths[j]*lengths[h]
            bx-=coef*(lengths[j]+lengths[h])
            ax+=coef
        x,y,w=map(int,(cx,bx,ax))
        assert all(x+y*l+w*l*l==t['live'] for l,t in zip(lengths,e,strict=True))
        graph.append(dict(idx=idx,op=e[0]['op'],constant=x,linear=y,square=w))
    write_rows(out/'peak_events.csv',graph)
    for l in range(1536,N+1):
        assert max(v['constant']+v['linear']*l+v['square']*l*l for v in graph)==bound(l)
    evidence=[]
    cuts=[]
    per_image=[]
    for i,key in enumerate(cfg['roster']):
        z=0
        with np.load(out/'draw'/f'{i}.med_hv.npz',allow_pickle=False) as file:
            for k in range(16):
                guard()
                marked=file[f'{k}_mark']
                at=marked==2
                tokens=file[f'{k}_x'][at]
                positions=file[f'{k}_pos'][at]
                active=len(marked)
                maximum=(k+1)*BAND+len(tokens)
                assert maximum-z==active
                q=dict(i=i,b=i//2,k=k,actual=active,prefix_pairs=z,suffix=len(tokens),
                       suffix_x=net.digest(tokens),suffix_pos=net.digest(positions))
                for setting in ('single','horizontal','max_pairs'):
                    state,m=extremal_input(a,key,k,setting)
                    tail=state['mark']==2
                    assert np.array_equal(state['x'][tail],tokens) and np.array_equal(state['pos'][tail],positions)
                    assert len(state['x'])==maximum-m
                    q[setting]=len(state['x'])
                assert q['max_pairs']<=active<=maximum
                per_image.append(q)
                act=file[f'{k}_chosen']
                z+=int((act[:,3]>=256).sum())
    write_rows(out/'prefix_envelope.csv',per_image)
    for d in data:
        if d['arm']!='med_hv':
            continue
        cut=[]
        for k,t in enumerate(d['calls']):
            sub=[v for v in per_image if v['k']==k and v['b']==d['b']]
            assert len(sub)==2
            point=dict(b=d['b'],k=k)
            for name in ('actual','single','horizontal','max_pairs'):
                n=max(v[name] for v in sub)
                point[name]=n
                point[name+'_cost']=2*work(n,V)['total']
                point[name+'_peak']=bound(n)
            assert point['actual_cost']==t['work'] and point['actual_peak']==t['peak']
            assert (point['single']<=3069)==(k!=15)
            cut.append(point)
        evidence.extend(cut)
        z=dict(b=d['b'])
        for name in ('actual','single','horizontal','max_pairs'):
            z[name+'_cost']=sum(t[name+'_cost'] for t in cut)
            z[name+'_peak']=max(t[name+'_peak'] for t in cut)
        cuts.append(z)
    write_rows(out/'envelope.csv',evidence)
    write_rows(out/'envelope_batches.csv',cuts)
    medcost=summary['arms']['med']['total']
    future=summary['arms']['med_hv']
    total={n:sum(q[n+'_cost'] for q in cuts) for n in ('actual','single','horizontal','max_pairs')}
    assert total['actual']==future['total']
    limits=dict(upper=total['single'],lower=total['max_pairs'],actual=total['actual'],
                full=future['static'],med=medcost,
                saving_if_no_pairs=1-total['single']/medcost,
                sources_from_static=future['static']-total['single'],
                committed_from_single=total['single']-total['actual'],
                peak_coefficients=[c,b,a2],peak_limit=max(n for n in range(1536,N+1) if bound(n)<=ref),
                charged_shapes=len(distinct),trace_count=len(traces),verified_steps=len(per_image),
                control_calls=2,added_endpoints=0)
    save(out/'envelope.json',limits)
    print(limits)


TASKS['envelope']=envelope


def reconcile(out):
    cfg,bill0=screened(out)
    design=read(out/'plan.json')
    fit=read(out/'qualify.json')
    assert fit['plan']==sha(out/'plan.json') and not fit['updates'] and not fit['backwards']
    panel={ (t['b'],t['arm']):t for t in proven(out) }
    bare={ (t['b'],t['arm']):t for t in proven(out,False) }
    assert set(panel)==set(bare) and len(panel)==12
    batches=[]
    by_step=[]
    assets_table=read(out/'tables.json')
    result={}
    archive=out/'draw'
    for (b,arm),d in panel.items():
        plain=bare[b,arm]
        assert plain['steps']==d['steps'] and plain['results']==d['results'] and plain['keys']==d['keys']
        for t,u in zip(d['calls'],plain['calls'],strict=True):
            assert all(t[f]==u[f] for f in ('k','L','pad','first','second'))
        for item in d['results']:
            i=item['i']
            assert sha(archive/f'{i}.{arm}.wire')==item['wire'] and sha(archive/f'{i}.{arm}.rgb')==item['rgb']
        work0=sum(w['work'] for w in d['calls'])
        fixed=max(q['first_stop'] for q in d['results'])
        mistaken=32*work(fixed,ARMS[arm])['total']
        seg=dict(**totals(plain['calls'],TIMES),decode_s=plain['decode_s'])
        assert abs(sum(seg.values())-plain['route_s'])<1e-6
        batches.append(dict(arm=arm,b=b,**seg,ready_request=plain['audit_inclusive_s'],
                       setup=plain['setup_s'],setup_inclusive=plain['audit_inclusive_s']+plain['setup_s'],
                       stages=plain['route_s'],supported_steps=16,tracked= d['audit_inclusive_s'],
                       wire_verification=plain['save_verify_s'],actual=work0,terminal_row_error=work0-mistaken,
                       mistaken_b2=mistaken,miscount_rows=sum(q['paid'] for q in d['calls'])-32*fixed))
    for arm in ARMS:
        summary=bill0['arms'][arm]
        calls=[d for d in panel.values() if d['arm']==arm]
        control={int(row['k']):row for row in rows(out/'controller_by_k.csv') if row['arm']==arm}
        for k in range(16):
            pieces=[t for d in calls for t in d['steps'] if t['k']==k]
            op=[d['calls'][k] for d in calls]
            agg=totals(pieces,FIELDS)
            assert agg['paid']==sum(y['paid'] for y in op)
            assert agg['active']==agg['taken']+agg['unused']+agg['known']+agg['future']
            assert agg['legal']==int(control[k]['exps'])
            by_step.append(dict(arm=arm,k=k,**agg,matrices=sum(w['work'] for w in op),
                   head=sum(w['head'] for w in op),peak=max(w['peak'] for w in op),
                   Lmin=min(w['L'] for w in op),Lmax=max(w['L'] for w in op),
                   first_full=sum(q['done'] for q in pieces),
                   simple_noise_CDF=int(control[k]['noise_draws']),
                   incoming=int(control[k]['incoming']),outgoing=int(control[k]['across']),
                   rejected_mass=float(control[k]['masked_mass'])/agg['taken']))
        measures=[b for b in batches if b['arm']==arm]
        clocks=totals(measures,[q for q in measures[0] if q not in ('arm','b','supported_steps')])
        assert clocks['actual']==summary['total']
        clocks.update(rss_peak_tracked=max(w['rss'] for d in calls for w in d['calls']),
                      min_free_tracked=min(w['free'] for d in calls for w in d['calls']))
        iso=read(out/('isolated-'+arm+'.json'))
        assert iso['files_read']==0 and iso['outputs_identical'] and all(
                   step['storage_expired'] for step in iso['watchdog'])
        clocks.update(isolated_b0=iso['end']['high_water'],increment_b0=iso['high_increase'])
        constants=assets_table[arm]
        clocks.update(resident_weights=constants['parameter_bytes'],tables=constants['tables_py'])
        bins=[x for x in rows(out/'fit_clock.csv') if x['arm']==arm]
        clocks['missing_k']=[int(x['k']) for x in bins if not int(x['images'])]
        clocks['legal_given_logits']=1-float(control[-1]['masked_mass'])/summary['taken']
        result[arm]=clocks
    write_rows(out/'runtime.csv',batches)
    write_rows(out/'clock.csv',by_step)
    baseline,candidate=result.values()
    cases=('stages','ready_request','setup_inclusive','tracked','isolated_b0','increment_b0','actual')
    fractions={k:1-candidate[k]/baseline[k] for k in cases}
    groups={k:sum(1 for j in range(6) if
          next(x[k] for x in batches if x['arm']=='med_hv' and x['b']==j)
         <next(x[k] for x in batches if x['arm']=='med' and x['b']==j)) for k in ('stages','ready_request','setup_inclusive')}
    static=read(out/'static.json')
    bounds=read(out/'envelope.json')
    assert static['counterfactual_work']==bounds['full']
    declaration=bool(bill0['passed'] and design['matches'] and fit['denied_labels']==0 and
                    fit['calls']==sum(p['steps'] for p in design['estimated'].values()))
    save(out/'decision.json',dict(propose_paired_cpu_pilot=declaration,
                   measurements=result,descriptive_reductions=fractions,paired_win_counts=groups,
                   matrix_gate=bill0['checks'],peak_limit=bounds['peak_limit'],formal=False,
                   endpoints=24,failed=0,scheduled=24,trained=False,independent_receipt_separate=True,
                   proof={k:sha(out/k) for k in ('public.json','plain/panel.json','bill.json','controller.csv',
                   'controller_by_k.csv','runtime.csv','clock.csv','boundary.json','static.json','envelope.json',
                   'qualify.json','plan.json','isolated-med.json','isolated-med_hv.json')}))
    print(declaration,fractions,groups)


TASKS['reconcile']=reconcile


if __name__=='__main__':
    main()
