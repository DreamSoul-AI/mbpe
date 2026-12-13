"""Frozen tile denoisers. Replace only the group mass at legal draw time."""
import hashlib
from pathlib import Path
from time import perf_counter as clock
import numpy as np
from PIL import Image
import torch

import cifar10_tile_flow as f
import cifar10_tile_init as init
from cifar10_tile_flow import (t, net, old, sha, read, save, write, rows, write_rows, guard)

SEEDS=(291203,291204)
PREV=Path('tmp/2026-12-13-cifar-tile-init/run-r01')
ROOT={291203:init.OLD,291204:PREV}
PHASES=('initial','trained')
SETS=[f'{s}-{p}' for s in SEEDS for p in PHASES]+['frequency']
HANDLERS={}


def models():
    result={}
    for seed,root in ROOT.items():
        cfg=f.lock(root)
        assert cfg['identities']==f.lock(PREV)['identities'] and cfg['roster']==f.lock(PREV)['roster']
        model=init.initialized('rect',seed).eval()
        assert init.shared(model)==cfg['init']['rect']
        if root==PREV:
            state=torch.load(root/'init-rect.pt',map_location='cpu',weights_only=True)['model']
            assert all(torch.equal(x,state[k]) for k,x in model.state_dict().items())
        result[f'{seed}-initial']=model
        meta=read(root/'training.json')['arms']['rect']
        assert sha(root/meta['file'])==meta['sha256']
        ckpt=torch.load(root/meta['file'],map_location='cpu',weights_only=True)
        assert ckpt['seed']==seed and ckpt['work']==69372641088
        assert ckpt['initial']==cfg['init']['rect'] and meta['steps']==13
        trained=init.initialized('rect',seed).eval()
        trained.load_state_dict(ckpt['model'])
        result[f'{seed}-trained']=trained
    return result


def addresses(i,assets):
    for q,tokens in enumerate(f.source(i,'rect',assets)):
        z=t.Zone()
        for at,token in tokens:
            m=z.mask()
            assert z.at==at and assets[2][m,token]
            yield q,at,m,t.S-sum(z.used),token
            z.write(token,*assets[:2])
        assert z.at==192 and all(z.used)


def masses(counts,valid):
    p=(counts[:,:,1].astype(float)+1)/(counts.sum(2)+2)
    p[~valid[:,256:].any(1)]=0
    return p


def distribution(x,legal,p):
    if not (0<=p<1) or len(legal)<256 or (p>0)!=(len(legal)>256):
        raise ValueError('invalid support')
    if not np.isfinite(x).all():
        raise ValueError('nonfinite logits')
    w=np.exp(x[legal]-x[legal].max())
    a=w[:256].sum()
    b=w[256:].sum()
    if not np.all(w>0):
        raise ValueError('underflow')
    w[:256]*=(1-p)/a
    if p:
        w[256:]*=p/b
    return w,b/(a+b)


def sample_id(w,allowed,u):
    if not 0<=u<1 or len(w)!=len(allowed) or not len(w):
        raise ValueError('domain')
    cdf=w.cumsum()
    if not (np.isfinite(cdf[-1]) and cdf[0]>0 and (cdf[1:]>cdf[:-1]).all()):
        raise ValueError('lost support')
    j=int(cdf.searchsorted(u*cdf[-1],side='right'))
    if j>=len(cdf):
        raise ValueError('upper edge')
    lo=cdf[j-1]/cdf[-1] if j else 0.
    hi=cdf[j]/cdf[-1]
    assert lo<=u<hi
    return int(allowed[j]),lo,hi,w[j]/cdf[-1]


def prepare(out):
    for root in ROOT.values():
        manifest=read(root.parent/'manifest.json')
        for name,(size,checksum) in manifest['objects'].items():
            path=root.parent/name
            assert path.stat().st_size==size and sha(path)==checksum,name
    cfg=f.lock(PREV)
    assert len(set(cfg['identities']))==100 and len(cfg['roster'])==12
    nets=models()
    assets=f.book('rect')
    start=clock()
    counts=np.zeros((16,4,2),'<u4')
    freq=np.zeros(1280,'<u4')
    fit=[]
    for i in range(80):
        guard()
        n=0
        for _,_,m,R,w in addresses(i,assets):
            counts[m,(R-1)//48,int(w>=256)]+=1
            freq[w]+=1
            n+=1
        fit.append(dict(i=i,rgb=cfg['identities'][i],n=n,wire=sha(f.SRC/f'real/{i}.t8')))
    assert counts.sum()==freq.sum()==206492
    p=masses(counts,assets[2])
    seconds=clock()-start
    write_rows(out/'fit.csv',fit)
    write(out/'groups.u32',counts.tobytes())
    write(out/'frequency.u32',freq.tobytes())
    net.archive(out/'prior.npz',dict(counts=counts,freq=freq,p=p))
    write_rows(out/'bins.csv',[dict(mask=m,remaining_min=48*b+1,remaining_max=48*(b+1),
        literal=int(counts[m,b,0]),merged=int(counts[m,b,1]),p=p[m,b]) for m in (1,3,5,15) for b in range(4)])
    checks=[]
    for m in (1,3,5,15):
        legal=np.flatnonzero(assets[2][m])
        for b in range(4):
            x=np.linspace(-1,1,1280)
            w,_=distribution(x,legal,p[m,b])
            np.testing.assert_allclose([w.sum(),w[256:].sum()],[1.,p[m,b]],atol=1e-14,rtol=0)
            for sl in (slice(0,256),slice(256,None)):
                if w[sl].size:
                    np.testing.assert_allclose(w[sl]/w[sl][0],np.exp(x[legal][sl]-x[legal][sl][0]),rtol=1e-14)
            assert sample_id(w,legal,0)[0]==0
            checks.append([m,b,len(w)])
    failures=[]
    for bad in [lambda:distribution(np.zeros(1280),np.arange(256),.4),
                lambda:distribution(np.full(1280,np.nan),legal,.5),
                lambda:distribution(np.arange(1280.),legal,.5),
                lambda:sample_id(np.array([1.,0.]),[0,1],.5),
                lambda:sample_id([],[],.2),lambda:sample_id(np.ones(2),[1,2],1.)]:
        try: bad()
        except ValueError as e: failures.append(str(e))
        else: raise AssertionError('bad input accepted')
    assert sample_id(np.ones(2),[0,1],.5)[0]==1
    save(out/'lock.json',dict(protocol=sha(out.parent/'protocol.md'),seeds=SEEDS,roster=cfg['roster'],
        inputs=cfg['identities'],fit=sha(out/'fit.csv'),assets=cfg['assets'],prior=sha(out/'prior.npz'),
        models={k:init.shared(v) for k,v in nets.items()},fit_s=seconds,checks=checks,negative=failures,
        source=sha(Path(f.__file__)),initial=sha(Path(init.__file__)),formal=False))
    print('fit only',counts.sum(),counts[:,:,1].sum(),seconds,p[[1,3,5,15]])


def locked(out):
    cfg=read(out/'lock.json')
    assert sha(out.parent/'protocol.md')==cfg['protocol'] and sha(out/'prior.npz')==cfg['prior']
    assert sha(Path(f.__file__))==cfg['source'] and sha(Path(init.__file__))==cfg['initial']
    assert f.lock(PREV)['roster']==cfg['roster']
    with np.load(out/'prior.npz') as x:
        a=dict(x)
    assert (out/'groups.u32').read_bytes()==a['counts'].tobytes()
    assert (out/'frequency.u32').read_bytes()==a['freq'].tobytes()
    return cfg,a['p'],a['freq'].astype(float)+1


def main():
    out,stage=f.setup()
    guard()
    HANDLERS[stage](out)


HANDLERS.update(prepare=prepare)

@torch.no_grad()
def draw(model,assets,key,p,freq):
    """Reuse the public flow clock and its noisy tensor. Frequency needs no forward."""
    if set(key)!={'identity','flow_seed','constraint_seed'}:
        raise ValueError('unexpected private inputs')
    begin=clock()
    zones=[t.Zone() for _ in range(16)]
    prefix=[[] for _ in zones]
    proof={}
    calls=[]
    for k in range(16):
        t0=clock()
        vis=sum(sum(z.used) for z in zones)
        if model is not None:
            state,lookup=f.inputs(prefix,k,key['flow_seed'],assets)
            batch=f.tensors([state],1280)
            n=batch[0].shape[1]
            f.safety(n,1,1280)
            log=net.Ledger()
            log.track('weights',list(model.parameters()))
            log.track('input',batch)
            t1=clock()
            with log:
                output=f.forward(model,*batch)
            assert output.isfinite().all()
            logits=output[0].numpy()
            t2=clock()
            record=f.executed(log,1,n,1280,False)
            record.update(logits=net.digest(logits),queries=len(lookup))
            proof.update({f'{k}_{a}':b for a,b in state.items()})
        else:
            t1=t2=clock()
            record=dict(work=0,head=0,paid=0,peak=0,logits='',queries=0,matrices=[],
                rss=net.psutil.Process().memory_info().rss,free=net.psutil.virtual_memory().available)
        active=[q for q,z in enumerate(zones) if z.at<12*(k+1)]
        streams={q:np.random.default_rng([key['constraint_seed'],k,q,1]) for q in active}
        rounds=[]
        chosen=[]
        detail=[]
        legal_rows=0
        while active:
            rounds.append(len(active))
            for q in active:
                z=zones[q]
                mask=z.mask()
                R=192-sum(z.used)
                assert mask in (1,3,5,15) and 1<=R<=192
                legal=np.flatnonzero(assets[2][mask])
                legal_rows+=len(legal)
                u=streams[q].random()
                if model is not None:
                    j=lookup[q,z.at]
                    after=p[mask,(R-1)//48]
                    w,before=distribution(logits[j].astype(np.float64),legal,after)
                else:
                    j=-1
                    w=freq[legal]
                    before=after=w[256:].sum()/w.sum()
                tok,lo,hi,prob=sample_id(w,legal,u)
                chosen.append((q,z.at,j,mask,tok,u,lo,hi))
                detail.append((R,before,after,prob))
                prefix[q].append(tok)
                z.write(tok,*assets[:2])
            active=[q for q in active if zones[q].at<12*(k+1)]
        t3=clock()
        assert all(z.at>=12*(k+1) for z in zones)
        proof[f'{k}_chosen']=np.array(chosen,np.float64).reshape(-1,8)
        proof[f'{k}_detail']=np.array(detail,np.float64).reshape(-1,4)
        proof[f'{k}_used']=np.array([list(z.used) for z in zones],'u1')
        if model is not None:
            proof[f'{k}_scores']=logits[[row[2] for row in chosen]].copy()
            del output,logits,log,batch
        record.update(k=k,committed=len(chosen),live=rounds,legal_logits=legal_rows,
            merged=sum(int(j[4]>=256) for j in chosen),ahead=vis-192*k,
            lens=list(map(len,prefix)),noise_s=t1-t0,network_s=t2-t1,control_s=t3-t2)
        calls.append(record)
    assert all(all(z.used) for z in zones)
    stop=clock()
    wire,rgb=f.finish(prefix,assets,'rect')
    assert rgb.tobytes()==t.image(b''.join(z.data for z in zones)).tobytes()
    end=clock()
    return dict(**key,calls=calls,nfe=16 if model is not None else 0,
        work=sum(j['work'] for j in calls),head=sum(j['head'] for j in calls),
        n=sum(map(len,prefix)),peak=max(j['peak'] for j in calls),decode_s=end-stop,
        request_s=end-begin,rgb=net.digest(rgb),wire=hashlib.sha256(wire).hexdigest()),proof,wire,rgb


def generate(out):
    cfg,p,freq=locked(out)
    nets=models()
    assert {k:init.shared(v) for k,v in nets.items()}==cfg['models']
    assets=f.book('rect')
    for name in SETS:
        (out/name).mkdir()
    try:
        draw(None,assets,dict(cfg['roster'][0],target_length=0),p,freq)
    except ValueError as e:
        assert 'private' in str(e)
    else:
        raise AssertionError('private length accepted')
    allowed,access=old.guard_files(t.DRAW)
    allowed.clear()
    records=[]
    for i,key in enumerate(cfg['roster']):
        seq=SETS[:-1]
        seq=seq[i%4:]+seq[:i%4]+['frequency']
        for name in seq:
            guard()
            root=out/name/f'{i:02d}'
            try:
                record,proof,wire,rgb=draw(nets.get(name),assets,key,p,freq)
                assert not access
                assert record['nfe']==(0 if name=='frequency' else 16)
                write(root.with_suffix('.wire'),wire)
                write(root.with_suffix('.rgb'),rgb.tobytes())
                with root.with_suffix('.npz').open('xb') as stream:
                    np.savez_compressed(stream,**proof)
                with root.with_suffix('.png').open('xb') as fp:
                    Image.fromarray(rgb).save(fp,format='PNG')
                save(root.with_suffix('.json'),record)
                records.append(dict(panel=name,i=i,**{k:v for k,v in record.items() if k!='calls'}))
                print(i,name,record['n'],record['work'],record['rgb'],flush=True)
            except Exception as exc:
                save(out/'failed.json',dict(i=i,panel=name,error=repr(exc),expected=60,completed=records))
                raise
    assert len(records)==60
    write_rows(out/'endpoints.csv',records)
    # Hash only in a separate process. Do not open repository data after locking.
    assert not access


HANDLERS.update(generate=generate)

def seal(out):
    cfg,_,_=locked(out)
    rec=read(out/'generate-receipt.json')
    assert sha(out/'generate-source.py')==rec['sha256'].lower()
    assert not (out/'failed.json').exists()
    log=(out/'generate.log').read_text(encoding='utf8')
    if rec['exit']!=0:
        assert rec['exit']==1 and 'PermissionError:' in log and log.rstrip().endswith('endpoints.csv')
        assert 'records=sha(' in log
    records=rows(out/'endpoints.csv')
    assert len(records)==60 and {(v['panel'],int(v['i'])) for v in records}=={(s,i) for s in SETS for i in range(12)}
    for row in records:
        name,i=row['panel'],int(row['i'])
        root=out/name/f'{i:02d}'
        key=cfg['roster'][i]
        stored=read(root.with_suffix('.json'))
        assert all(stored[k]==v for k,v in key.items())
        assert all(str(v)==row[k] for k,v in stored.items() if k!='calls')
        assert f"{i} {name} {row['n']} {row['work']} {row['rgb']}" in log
        for key in ('rgb','wire'):
            assert sha(root.with_suffix('.'+key))==row[key]
    save(out/'generated.json',dict(success=60,failed=0,expected=60,access=[],
        private_rejected=True,formal=False,records=sha(out/'endpoints.csv'),generation_exit=rec['exit'],
        access_basis='draw assertions before each output, read guard rejected post-run SHA' if rec['exit'] else 'draw assertions'))


HANDLERS.update(seal=seal)

def routes():
    for seed,root in ROOT.items():
        for phase,sub in zip(PHASES,('initial-panel','panel')):
            name=f'{seed}-{phase}'
            for arm in ('raw','rect','cal'):
                yield f'{arm}-{name}',arm,seed,phase,root/sub if arm!='cal' else None
    yield 'frequency','frequency',0,'none',None


def location(out,arm,seed,phase,folder,i):
    if folder:
        return folder/f'{i:02d}-{arm}'
    name=f'{seed}-{phase}' if arm=='cal' else 'frequency'
    return out/name/f'{i:02d}'


def verify(out):
    cfg,p,freq=locked(out)
    done=read(out/'generated.json')
    assert done['success']==done['expected']==60 and not done['failed'] and not done['access']
    assert done['records']==sha(out/'endpoints.csv')
    step_rows=[]
    files=[]
    aggregate=[]
    assets=f.book('rect')
    legal_counts=assets[2].sum(1).tolist()
    v=np.array(assets[1])
    literal=f.book('raw')
    for name,arm,seed,phase,folder in routes():
        guard()
        cost=0
        if phase=='trained':
            cost=read(ROOT[seed]/'training.json')['arms']['rect' if arm=='cal' else arm]['work']
        block=[]
        for i,key in enumerate(cfg['roster']):
            base=location(out,arm,seed,phase,folder,i)
            spec=read(base.with_suffix('.json'))
            assert all(spec[k]==x for k,x in key.items())
            wire=base.with_suffix('.wire').read_bytes()
            rgb=base.with_suffix('.rgb').read_bytes()
            assert len(rgb)==3072 and sha(base.with_suffix('.rgb'))==spec['rgb']
            assert sha(base.with_suffix('.wire'))==spec['wire']
            with Image.open(base.with_suffix('.png')) as image:
                assert image.size==(32,32) and image.mode=='RGB' and image.tobytes()==rgb
            assert (t.image(wire) if arm=='raw' else t.decode(wire,*assets[:2])[0]).tobytes()==rgb
            assert len(spec['calls'])==16 and spec['nfe']==(0 if arm=='frequency' else 16)
            prefix=[[] for _ in range(16)]
            zones=[t.Zone() for _ in prefix]
            table=literal if arm=='raw' else assets
            trace=[]
            with np.load(base.with_suffix('.npz')) as z:
                for k,rec in enumerate(spec['calls']):
                    a=z[f'{k}_chosen']
                    assert len(a)==rec['committed']==sum(rec['live'])
                    if arm!='frequency':
                        L=rec['paid']
                        width=len(table[0])
                        assert len(rec['matrices'])==7 and rec['work']==sum(y['flop'] for y in rec['matrices'])
                        assert rec['work']==2*L*24*(12*24+2*L+width) and rec['head']==2*L*24*width
                        assert z[f'{k}_x'].size==L
                    if arm=='cal':
                        assert z[f'{k}_scores'].shape==(len(a),1280)
                    ahead=sum(sum(q.used) for q in zones)-192*k
                    legal=0
                    pools=[np.random.default_rng([key['constraint_seed'],k,q,1]) for q in range(16)]
                    detail=z[f'{k}_detail'] if not folder else None
                    for j,row in enumerate(a):
                        q,anchor,idx,m,tok=map(int,row[:5])
                        u,lo,hi=row[5:]
                        zone=zones[q]
                        assert anchor==zone.at and zone.mask()==m and table[2][m,tok]
                        assert pools[q].random()==u and lo<=u<hi
                        if not folder:
                            R,prior,after,prob=detail[j]
                            assert R==192-sum(zone.used) and abs((hi-lo)-prob)<1e-12
                            if arm=='cal':
                                assert p[m,(int(R)-1)//48]==after and 0<=prior<=1
                        legal+=legal_counts[m] if arm!='raw' else 256
                        prefix[q].append(tok)
                        zone.write(tok,*table[:2])
                    assert all(z.at>=12*(k+1) for z in zones)
                    assert np.array_equal(z[f'{k}_used'],[list(q.used) for q in zones])
                    shape=np.bincount(v[a[:,4].astype(int)],minlength=4)
                    line=dict(panel=name,identity=key['identity'],i=i,k=k,ahead=ahead,
                        literal=int(shape[0]),right=int(shape[1]),down=int(shape[2]),square=int(shape[3]),
                        merged=int(shape[1:].sum()),legal=legal,rounds=len(rec['live']),
                        outputs=rec['paid']*len(table[0]),
                        **{k:rec[k] for k in ('work','head','paid','queries','committed','noise_s','network_s','control_s')})
                    trace.append(line)
                    step_rows.append(line)
            buf,im=f.finish(prefix,table,'raw' if arm=='raw' else 'rect')
            assert buf==wire and im.tobytes()==rgb
            sums={k:sum(s[k] for s in trace) for k in list(line)[4:]}
            assert sums['work']==spec['work'] and sums['committed']==spec['n']
            assert sums['literal']+2*(sums['right']+sums['down'])+4*sums['square']==3072
            row=dict(panel=name,i=i,identity=key['identity'],rgb=spec['rgb'],wire=spec['wire'],
                     **sums,wire_bytes=len(buf),nfe=spec['nfe'],request_s=spec['request_s'],decode_s=spec['decode_s'],
                     peak=spec['peak'],rss=max(c['rss'] for c in spec['calls']))
            block.append(row)
            files.append(row)
        total={k:sum(s[k] for s in block) for k in list(row)[5:-2]}
        receipt=dict(panel=name,**total,mean_length=total['committed']/12,merge_rate=total['merged']/total['committed'],
             train=cost,delivery=cost+total['work'],peak=max(s['peak'] for s in block),
             rss=max(s['rss'] for s in block),dictionary=0 if arm=='raw' else 4232,
             extra_table={'raw':0,'rect':0,'cal':512,'frequency':5120}[arm])
        aggregate.append(receipt)
        print(name,receipt['mean_length'],receipt['merge_rate'],total['work'])
    assert len(files)==156 and len(step_rows)==2496
    write_rows(out/'bills.csv',aggregate)
    write_rows(out/'requests.csv',files)
    write_rows(out/'steps.csv',step_rows)
    save(out/'bills.json',{z['panel']:z for z in aggregate})


HANDLERS.update(verify=verify)

@torch.inference_mode()
def score(out):
    import cifar10_fm_hilbert_rgb as h
    cfg,_,_=locked(out)
    bills=read(out/'bills.json')
    _,ref,labels,roles=h.bit.truth()
    assert cfg['inputs']==roles['fit']+roles['seen_diagnostic']
    assert all(sha(h.ASSET/k)==v for k,v in read(h.study.OLD/'inputs-lock.json')['feature_assets'].items())
    radius=read(h.bit.QC/'qualification.json')['coverage']['radius']
    model,processor=h.meter.model_assets()
    y=h.meter.features(ref,model,processor)
    with np.load(PREV/'features.npz') as z:
        gw,rw=z['gw'],z['rw']
        np.testing.assert_array_equal(y,z['ref'])
        np.testing.assert_array_equal(labels,z['labels'])
    keys={}
    data={}
    for name,arm,seed,phase,folder in routes():
        guard()
        if folder:
            old_npz=ROOT[seed]/('features.npz' if phase=='trained' else 'initial-features.npz')
            with np.load(old_npz) as z:
                x=z[arm]
        else:
            imgs=[]
            for i in range(12):
                path=location(out,arm,seed,phase,folder,i)
                with Image.open(path.with_suffix('.png')) as im:
                    assert im.mode=='RGB' and im.size==(32,32)
                    assert im.tobytes()==path.with_suffix('.rgb').read_bytes()
                    imgs.append(np.array(im))
            x=h.meter.features(np.stack(imgs),model,processor)
            keys[name.removeprefix('cal-')]=x
        assert x.shape==(12,192)
        data[name]=x
    net.archive(out/'features.npz',dict(**keys,ref=y,labels=labels,rw=rw,gw=gw))
    scores={name:float(h.mmd(x,y)) for name,x in data.items()}
    coverage={name:h.meter.cover(x,y,radius) for name,x in data.items()}
    def diff(a,b):
        val=scores[a]-scores[b]
        x,z=data[a],data[b]
        boot=h.sampled_effect(h.kernel(x,x)-h.kernel(z,z),h.kernel(x,y)-h.kernel(z,y),gw,rw)
        return val,boot
    def report(pair):
        val,boot=pair
        return dict(value=val,basic95=init.interval(val,boot))
    def sub(xx,zz):
        return xx[0]-zz[0],xx[1]-zz[1]
    def mean(lst):
        return np.mean([x[0] for x in lst]),np.mean([x[1] for x in lst],axis=0)
    actual=read(PREV/'composition.json')['groups']['dev_original']
    truth=dict(mean_length=actual['n']/20,merge_rate=(actual['n']-actual['literal'])/actual['n'])
    panels={}
    boot={}
    I=[]
    deltaI=[]
    for seed in SEEDS:
        states={}
        joint=[]
        for phase in PHASES:
            tag=f'{seed}-{phase}'
            raw,old,cal=[a+'-'+tag for a in ('raw','rect','cal')]
            orig,corrected=diff(old,raw),diff(cal,raw)
            d=report(corrected)
            swapped=diff(cal,old)
            assert abs(swapped[0]-sub(corrected,orig)[0])<1e-12
            changes={k:abs(bills[cal][k]-truth[k])/abs(bills[old][k]-truth[k]) for k in truth}
            gates=dict(correction=max(changes.values())<=.5,effect=d['value']<=-.1,
                       noise=d['basic95'][1]<0,coverage=coverage[cal]['covered']>=coverage[raw]['covered'],
                       cost=bills[cal]['delivery']<=bills[raw]['delivery'])
            states[phase]=dict(original=report(orig),calibrated=d,readout_change=report(swapped),
                vs_frequency=report(diff(cal,'frequency')),frequency_vs_raw=report(diff('frequency',raw)),
                fraction=corrected[0]/orig[0],residual_error_ratios=changes,gates=gates,
                request_saving=1-bills[cal]['work']/bills[raw]['work'],
                delivery_saving=1-bills[cal]['delivery']/bills[raw]['delivery'])
            for kind,z in [('old',orig),('cal',corrected),('change',swapped),('freq',diff(cal,'frequency'))]:
                boot[f'{tag}-{kind}']=z[1]
            joint.append((orig,corrected))
        io,ic=[sub(joint[1][j],joint[0][j]) for j in (0,1)]
        assert abs(io[0]-read(PREV/'effects.json')['per_seed'][str(seed)]['interaction'])<1e-10
        shift=sub(ic,io)
        panels[str(seed)]=dict(states=states,old_I=report(io),I=report(ic),delta_I=report(shift))
        I.append(ic)
        deltaI.append(shift)
    final=[x['states']['trained'] for x in panels.values()]
    corrected=all(v['gates']['correction'] for v in final)
    passes=all(all(v['gates'].values()) for v in final)
    avg=report(mean(I))
    gates=dict(corrected=corrected,endpoint=passes,
        retained=corrected and all(v['fraction']>=.5 and v['gates']['effect'] and v['gates']['noise'] for v in final),
        lost_majority=corrected and all(v['fraction']<.5 for v in final),
        learning=passes and avg['value']<=-.1 and avg['basic95'][1]<0 and all(v[0]<0 for v in I),
        beats_frequency=all(v['vs_frequency']['basic95'][1]<0 for v in final))
    net.archive(out/'paired.npz',dict(**boot,avg_I=mean(I)[1],shift=mean(deltaI)[1]))
    result=dict(scores=scores,coverage=coverage,radius=radius,panels=panels,
        true_stats=truth,avg_I=avg,shift=report(mean(deltaI)),gates=gates,formal=False)
    save(out/'scores.json',result)
    print(scores,gates,avg,result['shift'])


HANDLERS.update(score=score)

def prefix(out):
    """Teacher forcing, not fresh generation. Every group mass uses the pre-token occupancy."""
    cfg,p,freq=locked(out)
    scores=read(out/'scores.json')
    assert scores['gates']['corrected']
    assets=f.book('rect')
    table,kinds,valid,_=assets
    freq_all=valid@freq
    freq_multi=valid[:,256:]@freq[256:]
    truth={}
    for i in range(80,100):
        for q,at,m,R,w in addresses(i,assets):
            key=(i,q*192+at)
            assert key not in truth
            truth[key]=(at//12,m,R,w,len(table[w][2]))
    assert len(truth)==53985
    observed=read(PREV/'groups.json')['per_seed']
    original=read(PREV/'support.json')['arms']['rect']['labels']
    totals=[]
    img=[]
    partitions=[]
    shapes=[]
    for seed in SEEDS:
        path=PREV/f'groups-{seed}.npz'
        assert sha(path)==observed[str(seed)]['words']
        with np.load(path) as z:
            a=dict(z)
        keys=list(zip(map(int,a['i']),map(int,a['anchor'])))
        assert len(keys)==len(truth) and set(keys)==set(truth)
        k,m,R,y,width=np.asarray([truth[key] for key in keys]).T
        for b,field in zip((k,m,y,width),('k','mask','target','width')):
            np.testing.assert_array_equal(b,a[field])
        assert width.sum()==61440 and (y>=256).sum()==7405
        group=y>=256
        b=(R-1)//48
        observed_p=p[m,b]
        ordinary=freq_multi[m]/freq_all[m]
        assert not np.any(group & (observed_p==0))
        def nll(q):
            mass=np.where(group,q,1-q)
            assert np.all((mass>0)&(mass<=1))
            return -np.log(mass)
        i=a['i']
        w=np.array(kinds)[y]
        exposure=np.asarray(original)[y]>0
        archive=dict(i=i,k=k,anchor=a['anchor'],m=m,R=R,target=y,width=width,exposure=exposure,
                     cal=observed_p,frequency=ordinary)
        def emit(label,q,inside):
            loss=nll(q)+inside
            assert np.all(inside>=-1e-12)
            archive[label+'_loss']=loss
            archive[label+'_group_loss']=nll(q)
            def portion(select):
                N=int(select.sum())
                nb=int(width[select].sum())
                return dict(panel=label,n=N,bytes=nb,merged=int(group[select].sum()),expected=q[select].mean(),
                    observed=group[select].mean(),per_byte=loss[select].sum()/nb,
                    group_per_byte=nll(q)[select].sum()/nb,inside_per_byte=inside[select].sum()/nb,
                    nats_word=loss[select].mean(),brier=np.square(q[select]-group[select]).mean())
            totals.append(portion(np.ones(len(i),bool)))
            for j in range(80,100):
                img.append(dict(i=j,**portion(i==j)))
            for m0 in (1,3,5,15):
                for b0 in range(4):
                    sel=(m==m0)&(b==b0)
                    if sel.any():
                        partitions.append(dict(mask=m0,bin=b0,**portion(sel)))
            for shape in (0,1,2,3,4):
                for seen in (-1,0,1):
                    sel=(group if shape==4 else w==shape)
                    if seen>=0:
                        sel=sel&(exposure==seen)
                    if sel.any():
                        shapes.append(dict(shape=shape,seen=seen,**portion(sel)))
        for phase,g,full in [('initial','p0','base'),('trained','p1','final')]:
            suffix=f'{seed}-{phase}'
            cond=a[full]-nll(a[g])
            emit('rect-'+suffix,a[g],cond)
            emit('cal-'+suffix,observed_p,cond)
            np.testing.assert_allclose(archive['cal-'+suffix+'_loss']-nll(observed_p),cond,rtol=0,atol=3e-15)
            np.testing.assert_allclose(archive['rect-'+suffix+'_loss'],a[full],rtol=0,atol=2e-15)
        if seed==SEEDS[0]:
            emit('frequency',ordinary,-np.log(freq[y]/freq_all[m])-nll(ordinary))
        net.archive(out/f'prefix-{seed}.npz',archive)
    write_rows(out/'true-prefix.csv',totals)
    write_rows(out/'true-by-image.csv',img)
    write_rows(out/'true-by-bin.csv',partitions)
    write_rows(out/'true-by-shape.csv',shapes)
    print([(x['panel'],x['expected'],x['per_byte'],x['group_per_byte']) for x in totals])


HANDLERS.update(prefix=prefix)

def stress(out):
    import cifar10_fm_hilbert_rgb as h
    cfg,_,_=locked(out)
    result=read(out/'scores.json')
    with np.load(out/'paired.npz') as z:
        boot=dict(z)
    with np.load(out/'features.npz') as z:
        features=dict(z)
    y,gw=features['ref'],features['gw']
    req=rows(out/'requests.csv')
    bills=read(out/'bills.json')
    counts={}
    drops=[]
    halves=[]
    changes=[]
    for seed in SEEDS:
        s=str(seed)
        tag=s+'-trained'
        final=result['panels'][s]['states']['trained']
        half=final['calibrated']['value']-.5*final['original']['value']
        hb=boot[tag+'-cal']-.5*boot[tag+'-old']
        halves.append((half,hb))
        summary=dict(half=half,half95=init.interval(half,hb))
        x={}
        for phase,filename in [('initial','initial-features.npz'),('trained','features.npz')]:
            with np.load(ROOT[seed]/filename) as z:
                x[phase]={'raw':z['raw'],'rect':z['rect'],'cal':features[s+'-'+phase]}
        for i in range(12):
            mid={}
            for phase,arrays in x.items():
                mid[phase]={arm:h.mmd(np.delete(a,i,0),y) for arm,a in arrays.items()}
            a,b=mid['initial'],mid['trained']
            ds={k:b[k]-a[k] for k in a}
            drops.append(dict(seed=seed,deleted=i,I=ds['cal']-ds['raw'],delta_I=ds['cal']-ds['rect'],
                d=b['cal']-b['raw'],vs_frequency=b['cal']-h.mmd(np.delete(features['frequency'],i,0),y)))
        def get(arm,field):
            ordered=[v for v in req if v['panel']==arm+'-'+tag]
            assert [v['identity'] for v in ordered]==[v['identity'] for v in cfg['roster']]
            return np.array([float(v[field]) for v in ordered])
        for arm in ('raw','rect','cal'):
            for field in ('work','committed','merged','wire_bytes','paid','head'):
                v=get(arm,field)
                changes.append(dict(seed=seed,arm=arm,field=field,mean=v.mean(),
                    low=init.interval(v.mean(),gw@v/12)[0],high=init.interval(v.mean(),gw@v/12)[1]))
        for ref in ('raw','rect'):
            for field in ('work','committed','paid','head','wire_bytes'):
                v=get('cal',field)-get(ref,field)
                summary['cal_minus_'+ref+'_'+field]=[float(v.mean()),*init.interval(v.mean(),gw@v/12)]
        budgets=[bills[arm+'-'+tag]['delivery'] for arm in ('raw','rect','cal')]
        summary['delivery_fraction']=(budgets[0]-budgets[2])/(budgets[0]-budgets[1])
        counts[s]=summary
    half=sum(h[0] for h in halves)/2
    counts['half']=dict(average=half,basic95=init.interval(half,(halves[0][1]+halves[1][1])/2))
    counts['leave_avg']={k:np.array([row[k] for row in drops]).reshape(2,12).mean(0).tolist()
        for k in ('I','delta_I','d','vs_frequency')}
    counts['posthoc']=True
    counts['frozen']=sha(out.parent/'sensitivity.md')
    write_rows(out/'paired-costs.csv',changes)
    write_rows(out/'leave-one.csv',drops)
    save(out/'stress.json',counts)
    print(counts['half'],counts['leave_avg']['I'])


def coupling(out):
    cfg,p,freq=locked(out)
    assets=f.book('rect')
    kinds=np.array(assets[1])
    first=[]
    bins=[]
    probes=[]
    for name,arm,seed,phase,folder in routes():
        if arm=='raw':
            continue
        tally=np.zeros((16,4,4),int)
        expected=np.zeros((16,4),float)
        before=np.zeros_like(expected)
        for i,key in enumerate(cfg['roster']):
            base=location(out,arm,seed,phase,folder,i)
            rem=np.full(16,192,int)
            with np.load(base.with_suffix('.npz')) as z:
                for k in range(16):
                    a=z[f'{k}_chosen']
                    m=a[:,3].astype(int)
                    q=a[:,0].astype(int)
                    w=a[:,4].astype(int)
                    shapes=kinds[w]
                    b=[]
                    widths=np.array([1,2,2,4])[shapes]
                    for zone,delta in zip(q,widths):
                        b.append((rem[zone]-1)//48)
                        rem[zone]-=delta
                    b=np.asarray(b,int)
                    np.add.at(tally,(m,b,shapes),1)
                    if not folder:
                        detail=z[f'{k}_detail']
                        np.testing.assert_array_equal((detail[:,0]-1)//48,b)
                        np.add.at(expected,(m,b),detail[:,2])
                        np.add.at(before,(m,b),detail[:,1])
                    else:
                        scores=z[f'{k}_scores'].astype(float)
                        legal=assets[2][m]
                        weights=np.exp(scores-scores.max(1,keepdims=True))*legal
                        orig=weights[:,256:].sum(1)/weights.sum(1)
                        np.add.at(expected,(m,b),orig)
                        np.add.at(before,(m,b),orig)
                    if arm!='cal':
                        continue
                    if k==0:
                        previous=ROOT[seed]/('initial-panel' if phase=='initial' else 'panel')/f'{i:02d}-rect'
                        with np.load(previous.with_suffix('.npz')) as original:
                            orig=original['0_chosen']
                            initial=z['0_scores']
                            baseline=original['0_scores']
                            for field in ('x','pos','mark','zones','known','k','seed'):
                                np.testing.assert_array_equal(original['0_'+field],z['0_'+field])
                            assert read(previous.with_suffix('.json'))['calls'][0]['logits']==read(
                                base.with_suffix('.json'))['calls'][0]['logits']
                            for zone in range(16):
                                left=np.flatnonzero(orig[:,0]==zone)
                                right=np.flatnonzero(a[:,0]==zone)
                                n=min(len(left),len(right))
                                different=0
                                for j in range(n):
                                    u,v=left[j],right[j]
                                    np.testing.assert_array_equal(orig[u,[1,2,3,5]],a[v,[1,2,3,5]])
                                    np.testing.assert_array_equal(baseline[u],initial[v])
                                    assert (a[v,5]>=1-detail[v,2])==(a[v,4]>=256)
                                    assert (a[v,5]>=1-detail[v,1])==(orig[u,4]>=256)
                                    if not j:
                                        first.append(dict(panel=name,i=i,zone=zone,u=a[v,5],p_before=detail[v,1],
                                                p_after=detail[v,2],old=int(orig[u,4]),new=int(a[v,4])))
                                    if orig[u,4]!=a[v,4]:
                                        different=1
                                        break
                                if not different:
                                    assert len(left)==len(right)
                                probes.append(dict(panel=name,i=i,zone=zone,common_decisions=j+1-different,
                                    different=different,group_changed=int((orig[u,4]>=256)!=(a[v,4]>=256)),
                                    shape_changed=int(kinds[int(orig[u,4])]!=kinds[int(a[v,4])])))
            assert np.all(rem==0)
        for m,b in np.argwhere(tally.sum(2)>0):
            assert m in (1,3,5,15)
            values=tally[m,b]
            bins.append(dict(panel=name,mask=int(m),bin=int(b),n=int(values.sum()),
                literal=int(values[0]),right=int(values[1]),down=int(values[2]),square=int(values[3]),
                observed=values[1:].sum()/values.sum(),expected=expected[m,b]/values.sum(),
                before=before[m,b]/values.sum()))
    assert len(first)==len(probes)==768
    write_rows(out/'free-by-bin.csv',bins)
    write_rows(out/'first-paired.csv',first)
    write_rows(out/'first-disagreement.csv',probes)
    print('First decisions',len(first),'changed group',sum((a['old']>=256)!=(a['new']>=256) for a in first))


HANDLERS.update(stress=stress,coupling=coupling)

def lengths(out):
    cfg,p,freq=locked(out)
    codec=f.codec
    assets=f.book('rect')
    table,rules=codec.dictionary(t.DRAW/'rect.dict','rect')
    v=np.array(assets[1])
    archive=out/'canonical'
    archive.mkdir()
    records=[]
    for name in SETS:
        guard()
        items=[out/name/f'{i:02d}' for i in range(12)]
        scans=[codec.pack.scan(np.frombuffer(b.with_suffix('.rgb').read_bytes(),np.uint8).reshape(32,32,3)) for b in items]
        for i,arr in enumerate(t.retokenize(np.stack(scans),rules)):
            selected=arr[t.ORDER]
            tokens=selected[selected>=0].tolist()
            frame=t.frame(tokens)
            restored,lens=t.decode(frame,*assets[:2])
            assert restored.tobytes()==items[i].with_suffix('.rgb').read_bytes()
            assert lens==(selected>=0).sum(1).tolist()
            path=archive/f'{name}-{i:02d}.t8'
            write(path,frame)
            src=items[i].with_suffix('.wire').read_bytes()
            n=read(items[i].with_suffix('.json'))['n']
            prev=codec.pack.unpack(src[14:],n).tolist()
            shape=np.bincount(v[tokens],minlength=4).tolist()
            records.append(dict(panel=name,i=i,identity=cfg['roster'][i]['identity'],committed=n,
                      canonical=len(tokens),delta=len(tokens)-n,same=prev==tokens,
                      literal=shape[0],right=shape[1],down=shape[2],square=shape[3],
                      original=sha(items[i].with_suffix('.wire')),repacked=sha(path)))
    write_rows(out/'canonical.csv',records)
    print([(name,sum(v['delta'] for v in records if v['panel']==name)) for name in SETS])
    bills=read(out/'bills.json')
    ledger=[]
    for name,arm,seed,phase,folder in routes():
        ops=['qkv','qk','av','project','expand','contract','head']
        by_step=[dict.fromkeys(ops+['paid','queries','committed','merged','ahead','outputs','rounds'],0) for j in range(16)]
        paths=[location(out,arm,seed,phase,folder,i) for i in range(12)]
        for i,path in enumerate(paths):
            data=read(path.with_suffix('.json'))
            with np.load(path.with_suffix('.npz')) as z:
                visible=0
                for k,c in enumerate(data['calls']):
                    assert k==c['k']
                    row=by_step[k]
                    for op in c['matrices']:
                        row[op['section']]+=op['flop']
                    row['outputs']+=c['paid']*(256 if arm=='raw' else 1280)
                    for key in ('queries','paid','committed'):
                        row[key]+=c[key]
                    row['ahead']+=visible-192*k
                    visible=int(z[f'{k}_used'].sum())
                    row['merged']+=int((z[f'{k}_chosen'][:,4]>=256).sum())
                    row['rounds']+=len(c['live'])
                assert visible==3072
        cumulative=dict.fromkeys(['work','head','paid','committed','outputs'],0)
        for k,row in enumerate(by_step):
            row['work']=sum(row[q] for q in ops)
            cumulative={key:v+row[key] for key,v in cumulative.items()}
            ledger.append(dict(panel=name,k=k,**row,**{'total_'+q:n for q,n in cumulative.items()}))
        assert all(bills[name][q]==v for q,v in cumulative.items())
        for key in ['queries','merged','ahead','rounds']:
            assert sum(a[key] for a in by_step)==bills[name][key]
    write_rows(out/'clocks.csv',ledger)
    stamp=sha(out.parent/'length.md')
    profiles={}
    for name in bills:
        z=[v for v in ledger if v['panel']==name]
        attn=sum(j['qk']+j['av'] for j in z)
        head=sum(j['head'] for j in z)
        linear=sum(sum(j[k] for k in ['qkv','project','expand','contract']) for j in z)
        assert linear+attn+head==bills[name]['work']
        profiles[name]=dict(linear=linear,attention=attn,head=head,last_rows=z[-1]['paid'],
            last_words=z[-1]['committed'],last_queries=z[-1]['queries'])
    save(out/'projection.json',dict(profiles=profiles,method=stamp))


HANDLERS.update(lengths=lengths)

def gallery(out):
    """A self-contained side-by-side view. Embed the original PNGs without re-encoding."""
    from base64 import b64encode
    cfg,_,_=locked(out)
    s=read(out/'scores.json')
    bills=read(out/'bills.json')
    detail={(v['panel'],int(v['i'])):v for v in rows(out/'requests.csv')}
    clocks=rows(out/'clocks.csv')
    names={'raw':'原字节','rect':'原矩形','cal':'校准矩形','frequency':'纯词频'}
    color={'raw':'#465467','rect':'#207a73','cal':'#b15221','frequency':'#68578e'}
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MBPE · 同图组概率诊断</title>
<style>
*{box-sizing:border-box}html{scroll-behavior:smooth}body{background:#f3f4ef;color:#13293b;font:16px/1.6 "Microsoft YaHei",sans-serif;margin:0}
main{max-width:1120px;margin:auto;padding:3rem 4vw}h1{font-size:clamp(24px,4vw,40px);line-height:1.25;margin:.4em 0}
.eyebrow{font-size:13px;letter-spacing:.12em;color:#146963;font-weight:700}
h2{font-size:22px;margin:1.8em 0 .35em}p{max-width:820px;margin:.7em 0 1.25em}small,figcaption{display:block;font-size:13px;color:#405064}
section,article{background:white;border:1px solid #d3dacf;border-radius:12px;padding:1.2rem;margin:1rem 0}
a{color:#166358}nav{display:flex;gap:.35rem;flex-wrap:wrap;margin-bottom:1em}nav a{padding:.25em .7em;background:#deebe3;border-radius:4px}
.flex{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1em}.flex section{margin:0}
h3{font-size:17px;margin:0 0 .5em}table{width:100%;font-variant-numeric:tabular-nums;text-align:right;border-collapse:collapse;font-size:14px}
th,td{padding:.38rem .25rem;border-bottom:1px solid #e3e7df}th:first-child,td:first-child{text-align:left}th{color:#475364;font-size:13px}
strong{font-weight:700}.tab{overflow-x:auto}.figs{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:1em}
figcaption{min-height:2em}figure{margin:0}img{display:block;image-rendering:pixelated;width:min(100%,176px);height:auto;border-radius:3px}
.bar{display:flex;flex-wrap:wrap;gap:1.25em}label{font-size:14px;margin-right:1em}
input{accent-color:#207a73}#seed3:checked~article .s4,#seed4:checked~article .s3,#end:checked~article .zero{display:none}
.group{border-top:1px solid #e1e7df;padding:.7rem 0}svg{width:100%;height:auto;font-size:13px}
@media(max-width:700px){main{padding:1.6rem 3vw}.flex{grid-template-columns:1fr}section,article{padding:.8rem}.figs{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><main id="top"><div class="eyebrow">MBPE　/　CIFAR-10　/　已见开发</div>
<h1>合并率降下来后，矩形词还领先多少？</h1>
<p>每次初始化都比较同一批 12 个生成身份。旧读端与原字节沿用归档，校准只在落词时更改字面与合并两组的总概率。纯词频不调用生成器，仅生成一组，与所有模型共享。</p>''']
    page.append('<h2>训练后 · 每行 12 张</h2><div class="flex">')
    for seed in SEEDS:
        panel=s['panels'][str(seed)]['states']['trained']
        page.append(f'<section><h3>初始化 {seed}</h3><div class="tab"><table><tr><th>读端</th><th>合并率</th><th>词 / 图</th><th>出图 G</th><th>MMD²</th></tr>')
        for arm,label in names.items():
            name=arm if arm=='frequency' else f'{arm}-{seed}-trained'
            v=bills[name]
            cost='无模型' if arm=='frequency' else f"{v['work']/1e9:.1f}"
            page.append(f'<tr><td style="color:{color[arm]}">{label}</td><td>{v["merge_rate"]:.1%}</td><td>{v["mean_length"]:.1f}</td><td>{cost}</td><td>{s["scores"][name]:.3f}</td></tr>')
        ci=panel['calibrated']['basic95']
        page.append(f'</table></div><p>校准后保留 {panel["fraction"]:.1%} 的分差。校准减原字节为 {panel["calibrated"]["value"]:+.3f}，配对 95% 区间 [{ci[0]:+.3f}, {ci[1]:+.3f}]。</p></section>')
    page.append('</div><p>开发真图平均 2,699.25 词，13.72% 为合并词。所有单元的覆盖均为同一张参考图。G 为十亿次矩阵乘浮点运算，控制、词典和读回另计。纯词频仍需逐词采样与解码。</p>')
    page.append('<h2>每次前向后累计的出图计算量</h2><div class="bar">'+''.join(
        f'<strong style="color:{color[k]}">━ {names[k]}</strong>' for k in ('raw','rect','cal'))+'</div><div class="flex">')
    for seed in SEEDS:
        page.append(f'<section><h3>初始化 {seed} · 训练后</h3><svg role="img" aria-label="各步累计矩阵乘 G FLOP" viewBox="0 0 440 245">')
        for tick in range(0,201,50):
            y=211-tick*.95
            page.append(f'<path d="M40 {y}H407" stroke="#d7deda"/><text x="33" y="{y+4}" text-anchor="end">{tick}</text>')
        for j in (0,4,8,12,16):
            page.append(f'<text x="{40+j*22.8}" y="232" text-anchor="middle">{j}</text>')
        for arm in ('raw','rect','cal'):
            tag=f'{arm}-{seed}-trained'
            curve=[0]+[int(v['total_work'])/1e9 for v in clocks if v['panel']==tag]
            assert len(curve)==17 and curve[-1]==bills[tag]['work']/1e9
            points=' '.join(f'{40+22.8*i:.1f},{211-.95*x:.2f}' for i,x in enumerate(curve))
            page.append(f'<polyline points="{points}" fill="none" stroke="{color[arm]}" stroke-width="2.8"/>')
            for i,x in enumerate(curve):
                page.append(f'<circle cx="{40+22.8*i:.1f}" cy="{211-.95*x:.2f}" r="2.4" fill="{color[arm]}"><title>{names[arm]} 第 {i} 步 · {x:.3f} G</title></circle>')
        page.append('</svg></section>')
    avg=s['avg_I']
    page.append(f'</div><h2>整图分差在训练前后如何变化</h2><section class="tab"><table><tr><th>初始化</th><th>读端</th><th>初始差</th><th>训练后差</th><th>变化 [配对 95%]</th></tr>')
    for seed in SEEDS:
        row=s['panels'][str(seed)]
        for key,title,inc in [('original','原矩形','old_I'),('calibrated','校准矩形','I')]:
            a,b=[row['states'][stage][key]['value'] for stage in PHASES]
            val=row[inc]
            page.append(f'<tr><td>{seed}</td><td>{title}</td><td>{a:+.3f}</td><td>{b:+.3f}</td><td>{val["value"]:+.3f} [{val["basic95"][0]:+.3f}, {val["basic95"][1]:+.3f}]</td></tr>')
    page.append(f'</table><p>差为矩形减原字节。校准后的训练增量等权均值 {avg["value"]:+.3f}，区间 [{avg["basic95"][0]:+.3f}, {avg["basic95"][1]:+.3f}]。区间只描述固定权重和已见图库的波动。</p></section>')
    page.append('<h2>逐身份 RGB8</h2><p>每图下方为该次出图的实际词数与矩阵乘。所有图均为原 PNG。纯词频在每个身份仅展示一次。</p>')
    page.append('<nav>'+''.join(f'<a href="#i{i}">{i:02d}</a>' for i in range(12))+'</nav>')
    for k,title in [('both','两种初始化'),('seed3','291203'),('seed4','291204')]:
        page.append(f'<input type="radio" name="seed" id="{k}" '+('checked' if k=='both' else '')+f'><label for="{k}">{title}</label>')
    page.append('<input type="checkbox" id="end"><label for="end">隐藏零更新</label>')
    count=0
    for i,idrow in enumerate(cfg['roster']):
        page.append(f'<article id="i{i}"><h3>{idrow["identity"]}</h3>')
        def cell(tag,arm,path):
            nonlocal count
            count+=1
            row=detail[tag,i]
            assert sha(path.with_suffix('.rgb'))==row['rgb']
            b64=b64encode(path.with_suffix('.png').read_bytes()).decode()
            cost=f"{int(row['work'])/1e9:.3f} G" if arm!='frequency' else '无模型'
            return f'<figure><figcaption style="color:{color[arm]}">{names[arm]}</figcaption><img src="data:image/png;base64,{b64}" alt="{tag} {i:02d}"><small>{row["committed"]} 词 · {cost}</small></figure>'
        for seed in SEEDS:
            for phase,folder in [('trained','panel'),('initial','initial-panel')]:
                label='训练后' if phase=='trained' else '零更新'
                cls='zero' if phase=='initial' else 'after'
                page.append(f'<div class="group s{seed%10} {cls}"><b>{seed} · {label}</b><div class="figs">')
                for arm in ('raw','rect','cal'):
                    root=ROOT[seed]/folder if arm!='cal' else None
                    path=location(out,arm,seed,phase,root,i)
                    page.append(cell(f'{arm}-{seed}-{phase}',arm,path))
                page.append('</div></div>')
        page.append('<div class="figs">'+cell('frequency','frequency',out/'frequency'/f'{i:02d}')+'</div>')
        page.append('<a href="#top">返回概览</a></article>')
    page.append('</main></html>')
    assert count==156
    write(out/'review.html',''.join(page).encode('utf8'))
    print(count,sha(out/'review.html'))


HANDLERS.update(gallery=gallery)
if __name__=='__main__':main()
