"""Fixed T8R1 streams: interchange only same-shape, adjacent-frequency payloads."""
from pathlib import Path
from time import perf_counter
import hashlib
import numpy as np
from PIL import Image

import cifar10_tile_prior as prior
from cifar10_tile_flow import (t, net, old, codec, sha, read, save, write, guard, rows, write_rows)

H=Path('tmp/2026-12-13-cifar-tile-prior/run-r01')
VARIANTS=('original','identity','swapped','spatial')
FUN={}


def bucket(kind,n):
    if int(n)<=0:
        raise ValueError('missing fit count')
    return int(kind),int(n).bit_length()-1


def mapping(kind,freq):
    if len(kind)!=1280 or len(freq)!=1280 or min(freq)<=0:
        raise ValueError('bad assets')
    by={}
    for j in range(256,1280):
        by.setdefault(bucket(kind[j],freq[j]),[]).append(j)
    change=np.arange(1280)
    for (k,b),idx in sorted(by.items()):
        order=np.random.default_rng([29121307,k,b]).permutation(idx)
        change[order]=np.roll(order,-1)
    return change,by


def check(table,kind,freq,donor):
    if not np.array_equal(np.sort(donor),np.arange(1280)):
        raise ValueError('not a bijection')
    if not np.array_equal(donor[:256],np.arange(256)):
        raise ValueError('literal moved')
    if not np.array_equal(kind,kind[donor]):
        raise ValueError('shape changed')
    if any(bucket(kind[i],freq[i])!=bucket(kind[j],freq[j]) for i,j in enumerate(donor)):
        raise ValueError('frequency mismatch')
    if any(table[i][:2]!=table[j][:2] or (i!=j and table[i][2]==table[j][2])
           for i,j in enumerate(donor)):
        raise ValueError('payload collision')


def fit(out):
    guard()
    table=codec.dictionary(t.DRAW/'rect.dict','rect')[0]
    kind=np.array([old.SHAPES.index(x[:2]) for x in table],dtype=int)
    assert table[:256]==codec.basis() and len(set(table))==1280
    assert np.bincount(kind).tolist()==[256,784,225,15]
    start=perf_counter()
    freq=np.zeros(1280,dtype=np.int64)
    inputs=rows(H/'fit.csv')
    assert len(inputs)==len({x['rgb'] for x in inputs})==80
    for i,row in enumerate(inputs):
        path=prior.f.SRC/f'real/{i}.t8'
        assert int(row['i'])==i and sha(path)==row['wire']
        buf=path.read_bytes()
        restored,lens=t.decode(buf,table,kind)
        assert net.digest(restored)==row['rgb'] and sum(lens)==int(row['n'])
        tokens=codec.pack.unpack(buf[14:],sum(lens))
        freq+=np.bincount(tokens,minlength=1280)
    assert freq.sum()==206492 and freq[256:].sum()==38118
    np.testing.assert_array_equal(freq,np.fromfile(H/'frequency.u32','<u4'))
    donor,by=mapping(kind,freq)
    check(table,kind,freq,donor)
    seconds=perf_counter()-start
    reverse=np.argsort(donor)
    np.testing.assert_array_equal(donor[reverse],np.arange(1280))
    new=[table[j] for j in donor]
    assert [new[j] for j in reverse]==table
    changes=np.array([sum(a!=b for a,b in zip(x[2],y[2],strict=True)) for x,y in zip(table,new)])
    assert np.array_equal(changes>0,donor!=np.arange(1280))
    capacity=0
    entries=[]
    for (k,b),ids in sorted(by.items()):
        actual=int(np.sum(changes[ids]>0))
        n=len(ids)
        capacity+=n if n>=2 else 0
        assert actual==(n if n>1 else 0)
        entries.append(dict(kind=k,bin=b,n=n,moved=actual,fit=int(freq[ids].sum()),lo=int(freq[ids].min()),
            hi=int(freq[ids].max()),fit_moved=int(freq[ids][changes[ids]>0].sum())))
    neg=[]
    for i,j in [(0,1),(256,int(np.flatnonzero(kind!=kind[256])[-1])),
                (256,next(j for j in range(257,1280) if kind[j]==kind[256] and bucket(kind[j],freq[j])!=bucket(kind[256],freq[256]))),
                (1,1)]:
        a=donor.copy()
        a[i],a[j]=a[j],a[i]
        if i==j:
            a[i]=a[0]
        try: check(table,kind,freq,a)
        except ValueError as e:neg.append(str(e))
        else:raise AssertionError('negative control')
    assert capacity==np.count_nonzero(changes)
    write_rows(out/'buckets.csv',entries)
    write_rows(out/'dictionary.csv',[dict(id=i,shape=int(kind[i]),count=int(freq[i]),bin=bucket(kind[i],freq[i])[1],
             donor=int(j),donor_count=int(freq[j]),orig=table[i][2].hex(),replacement=new[i][2].hex(),
             changed=int(changes[i])) for i,j in enumerate(donor)])
    net.archive(out/'map.npz',dict(freq=freq,kind=kind,donor=donor,changed=changes))
    write(out/'donor.u16',donor[256:].astype('<u2').tobytes())
    lock=dict(protocol=sha(out.parent/'protocol.md'),dictionary=sha(t.DRAW/'rect.dict'),
        decode=sha(Path(t.__file__)),unpack=sha(Path(codec.__file__)),helper=sha(Path(prior.__file__)),
        map=sha(out/'map.npz'),table=sha(out/'donor.u16'),fit=sha(H/'fit.csv'),setup_s=seconds,
        cap=capacity,moved_fit=int(freq[changes>0].sum()),negative=neg,formal=False)
    save(out/'lock.json',lock)
    print(lock)


def assets(out):
    lock=read(out/'lock.json')
    for name,file in [('protocol',out.parent/'protocol.md'),('dictionary',t.DRAW/'rect.dict'),
        ('decode',Path(t.__file__)),('unpack',Path(codec.__file__)),('helper',Path(prior.__file__)),
        ('map',out/'map.npz'),('table',out/'donor.u16'),('fit',H/'fit.csv')]:
        assert sha(file)==lock[name],name
    with np.load(out/'map.npz') as z:
        donor,kind,freq,changed=(z[name] for name in ('donor','kind','freq','changed'))
    table=codec.dictionary(t.DRAW/'rect.dict','rect')[0]
    check(table,kind,freq,donor)
    np.testing.assert_array_equal(donor[256:],np.fromfile(out/'donor.u16','<u2'))
    swapped=[table[j] for j in donor]
    identity=[swapped[j] for j in np.argsort(donor)]
    assert identity==table
    return dict(original=table,identity=identity,swapped=swapped),kind,freq,donor,changed


def main():
    out,stage=prior.f.setup()
    guard()
    FUN[stage](out)


FUN.update(fit=fit)

def routes():
    for panel,arm,seed,phase,folder in prior.routes():
        if arm!='raw':
            yield panel,arm,seed,phase,[prior.location(H,arm,seed,phase,folder,i) for i in range(12)]


def summary(a,b):
    x=a.reshape(-1,3).astype(np.int32)
    y=b.reshape(-1,3).astype(np.int32)
    diff=y-x
    stats=dict(changed=int((x!=y).sum()),pixels=int((x!=y).any(axis=1).sum()),
          rate=np.mean(x!=y),pixel_rate=np.mean((x!=y).any(axis=1)),mae=np.abs(diff).mean())
    for i,c in enumerate('rgb'):
        a1,b1=x[:,i],y[:,i]
        stats[c+'_tv']=np.abs(np.bincount(a1,minlength=256)-np.bincount(b1,minlength=256)).sum()/(2*len(a1))
        stats[c+'_shift']=diff[:,i].mean()
    ix,iy=[z@np.array([65536,256,1],np.int32) for z in (x,y)]
    _,indices=np.unique(np.r_[ix,iy],return_inverse=True)
    stats['joint_tv']=np.abs(np.bincount(indices,weights=np.repeat([1,-1],len(x)))).sum()/(2*len(x))
    return stats


def geometry(base,spec,buf,tables,kind,images):
    """Replay committed IDs only. The archive is an assertion target and never a placement oracle."""
    ids=codec.pack.unpack(buf[14:],spec['n'])
    traces=[]
    structure=[]
    steps=[]
    drawn=[[] for _ in range(16)]
    zones={label:[t.Zone() for _ in range(16)] for label in tables}
    with np.load(base.with_suffix('.npz')) as z:
        for k,c in enumerate(spec['calls']):
            chosen=z[f'{k}_chosen']
            assert c['committed']==sum(c['live'])==len(chosen)
            for row in chosen:
                q,at,_,mask,w=map(int,row[:5])
                assert int(kind[w]) in (0,1,2,3)
                assert at<12*(k+1)
                for label,bank in zones.items():
                    zone=bank[q]
                    assert zone.at==at and zone.mask()==mask
                    zone.write(w,tables[label],kind)
                drawn[q].append(w)
                traces.append((k,q,at,w,mask,int(kind[w])))
            seen=z[f'{k}_used']
            for bank in zones.values():
                assert all(zone.at>=12*(k+1) for zone in bank)
                assert np.array_equal(seen,[list(zone.used) for zone in bank])
            assert list(map(len,drawn))==c['lens']
            structure.append(seen)
            L=c['paid']
            assert sum(op['flop'] for op in c['matrices'])==c['work']==2*L*24*(12*24+2*L+1280)
            assert c['head']==2*L*24*1280
            steps.append(dict(k=k,committed=len(chosen),occupied=int(seen.sum()),work=c['work'],
                head=c['head'],paid=L,shape_hash=net.digest(seen),decisions=net.digest(chosen)))
    assert len(steps)==16 and all(all(zone.used) for zone in zones['original'])
    np.testing.assert_array_equal(ids,[w for part in drawn for w in part])
    assert t.frame(ids.tolist())==buf
    for key,bank in zones.items():
        assert t.image(b''.join(z.data for z in bank)).tobytes()==images[key].tobytes()
    return ids,np.asarray(traces,'<u2'),np.stack(structure),steps


def decode(out):
    tables,kind,freq,donor,changed=assets(out)
    verified=0
    for root in list(prior.ROOT.values())+[H]:
        for file,(size,checksum) in read(root.parent/'manifest.json')['objects'].items():
            path=root.parent/file
            assert path.stat().st_size==size and sha(path)==checksum
            verified+=1
    roster=read(H/'lock.json')['roster']
    prior_rows={(x['panel'],int(x['i'])):x for x in rows(H/'requests.csv')}
    bills=read(H/'bills.json')
    length=np.array([len(a[2]) for a in tables['original']])
    clocks=[]
    costs=[]
    errors=[]
    files=[]
    stats={}
    portions=[]
    gates={}
    for panel,arm,seed,phase,paths in routes():
        d=out/panel
        d.mkdir()
        stacks={key:[] for key in VARIANTS}
        start=len(costs)
        usage=np.zeros(1280,dtype=int)
        for i,path in enumerate(paths):
            guard()
            key=roster[i]
            row=prior_rows[panel,i]
            info=read(path.with_suffix('.json'))
            assert all(info[z]==x for z,x in key.items()) and key['identity']==row['identity']
            buf=path.with_suffix('.wire').read_bytes()
            assert sha(path.with_suffix('.wire'))==row['wire']==info['wire']
            assert info['n']==int(row['committed'])
            images={}
            secs={}
            frozen=None
            for lab,table in tables.items():
                tick=perf_counter()
                img,lens=t.decode(buf,table,kind)
                secs[lab]=perf_counter()-tick
                if frozen is None:
                    frozen=lens
                assert frozen==lens and sum(lens)==info['n']
                images[lab]=img
            assert len(frozen)==16 and all(48<=n<=192 for n in frozen)
            orig=images['original']
            assert net.digest(orig)==row['rgb']==info['rgb'] and np.array_equal(orig,images['identity'])
            assert path.with_suffix('.rgb').read_bytes()==orig.tobytes()
            with Image.open(path.with_suffix('.png')) as fp:
                assert fp.mode=='RGB' and fp.size==(32,32) and fp.tobytes()==orig.tobytes()
            ids,trace,states,steps=geometry(path,info,buf,tables,kind,images)
            for line in steps:
                clocks.append(dict(panel=panel,i=i,**line))
            usage+=np.bincount(ids,minlength=1280)
            tick=perf_counter()
            order=np.random.default_rng([29121308,i]).permutation(1024)
            images['spatial']=orig.reshape(1024,3)[order].reshape(32,32,3)
            secs['spatial']=perf_counter()-tick
            assert np.array_equal(images['spatial'].reshape(-1,3)[np.argsort(order)],orig.reshape(-1,3))
            net.archive(d/f'{i:02d}.npz',dict(ids=ids,placements=trace,occupied=states,lens=np.array(frozen),order=order))
            write(d/f'{i:02d}.wire',buf)
            for lab,image in images.items():
                stem=d/f'{i:02d}-{lab}'
                write(stem.with_suffix('.rgb'),image.tobytes())
                with stem.with_suffix('.png').open('xb') as fp:
                    Image.fromarray(image).save(fp,format='PNG')
                with Image.open(stem.with_suffix('.png')) as fp:
                    assert fp.tobytes()==stem.with_suffix('.rgb').read_bytes()
                    assert fp.mode=='RGB' and fp.size==(32,32)
                stacks[lab].append(image)
                files.append(dict(panel=panel,i=i,identity=key['identity'],variant=lab,
                     rgb=net.digest(image),png=sha(stem.with_suffix('.png')),source=row['wire'],seconds=secs[lab]))
                if lab not in ('spatial','swapped'):
                    continue
                e=summary(orig,image)
                if lab=='spatial':
                    assert e['joint_tv']==0 and all(e[c+'_tv']==0 for c in 'rgb')
                else:
                    assert e['changed']==changed[ids].sum()
                errors.append(dict(panel=panel,i=i,variant=lab,**e))
            for field in ('head','work','paid'):
                assert sum(a[field] for a in steps)==int(row[field])
            moved=donor[ids]!=ids
            costs.append(dict(panel=panel,i=i,identity=key['identity'],wire=row['wire'],n=len(ids),
                  multi=int((ids>=256).sum()),moved=int(moved.sum()),moved_bytes=int(length[ids][moved].sum()),
                  byte_budget=int(length[ids][ids>=256].sum()),changed=int(changed[ids].sum()),
                  trace=net.digest(trace),used=net.digest(states),npz=sha(d/f'{i:02d}.npz'),
                  **{k:int(row[k]) for k in ('nfe','work','head','paid','wire_bytes','outputs','rounds')}))
        original=np.stack(stacks['original'])
        report={v:summary(original,np.stack(stacks[v])) for v in ('swapped','spatial')}
        for k in (1,2,3,4):
            use=(kind==k if k!=4 else kind>0)
            hits=usage*use
            n=hits.sum()
            moved=(changed>0)
            assert (hits>0).any()
            portions.append(dict(panel=panel,shape=k,n=int(n),used_types=int((hits>0).sum()),
                  moved_types=int((moved&(hits>0)).sum()),cap=int(hits[moved].sum()),moved=int(hits[moved].sum()),
                  rate=hits[moved].sum()/n,carried=int(hits@length),
                  moved_bytes=int(hits[moved]@length[moved]),actually_changed=int(hits@changed),
                  exact_freq=int(hits[freq==freq[donor]].sum()),fold=np.average(np.maximum(
                  freq/freq[donor],freq[donor]/freq),weights=hits)))
        cover=portions[-1]
        bill=bills[panel]
        assert sum(a['moved'] for a in costs[start:])==cover['cap']
        assert sum(a['multi'] for a in costs[start:])==cover['n']==bill['merged']
        assert sum(a['changed'] for a in costs[start:])==report['swapped']['changed']
        for field in ('work','paid','head','outputs','wire_bytes','nfe','rounds'):
            assert sum(a[field] for a in costs[start:])==bill[field]
        stats[panel]=dict(**report,exposure=cover,source_bill=bill)
        gates[panel]=bool(cover['rate']>=.90 and report['swapped']['rate']>=.10 and report['spatial']['pixel_rate']>=.90)
        print(panel,cover['rate'],report['swapped']['rate'],report['spatial']['pixel_rate'],flush=True)
    assert len(costs)==108 and len(files)==432 and len(clocks)==1728
    write_rows(out/'clocks.csv',clocks)
    write_rows(out/'frozen.csv',costs)
    write_rows(out/'files.csv',files)
    write_rows(out/'marginals.csv',errors)
    write_rows(out/'support.csv',portions)
    save(out/'decoded.json',dict(n=108,expected=108,failed=0,panels=stats,verified=verified,gates=gates,
        passed=all(gates.values()),roster=roster,original=sha(H/'bills.json'),checks=sha(out/'frozen.csv'),
        files=sha(out/'files.csv'),formal=False))


FUN.update(decode=decode)

def seal(out):
    """Accept only a complete, byte-verified panel. Keep partial first-pass metadata intact."""
    import json
    assets(out)
    if read(out/'decode-receipt.json')['exit']:
        assert 'Object of type bool is not JSON serializable' in (out/'decode.log').read_text()
        partial=(out/'decoded.json').read_text()
        assert partial.rstrip().endswith('"rect-291203-initial":')
        report=json.loads(partial.split('"gates": {')[0]+'"interrupted":true}')
    else:
        report=read(out/'decoded.json')
    assert report['expected']==report['n']==108 and not report['failed']
    checks={(a['panel'],int(a['i'])):a for a in rows(out/'frozen.csv')}
    files={(a['panel'],int(a['i']),a['variant']):a for a in rows(out/'files.csv')}
    assert len(checks)==108 and len(files)==432 and len(rows(out/'clocks.csv'))==1728
    roster=read(H/'lock.json')['roster']
    gates={}
    for panel,arm,seed,phase,paths in routes():
        src=report['panels'][panel]
        assert src['source_bill']==read(H/'bills.json')[panel]
        imgs={k:[] for k in VARIANTS}
        merged=moved=0
        for i,path in enumerate(paths):
            rec=checks[panel,i]
            assert rec['wire']==sha(path.with_suffix('.wire'))==sha(out/panel/f'{i:02d}.wire')
            assert rec['npz']==sha(out/panel/f'{i:02d}.npz')
            assert rec['identity']==roster[i]['identity']
            merged+=int(rec['multi'])
            moved+=int(rec['moved'])
            for k in VARIANTS:
                info=files[panel,i,k]
                base=out/panel/f'{i:02d}-{k}'
                png=base.with_suffix('.png')
                assert info['png']==sha(png)
                with Image.open(png) as im:
                    a=np.array(im)
                assert a.shape==(32,32,3) and a.dtype==np.uint8
                assert sha(base.with_suffix('.rgb'))==info['rgb']==net.digest(a)
                if k in ('identity','original'):
                    assert sha(path.with_suffix('.rgb'))==info['rgb']
                imgs[k].append(a)
        assert src['exposure']['n']==merged and src['exposure']['cap']==moved
        for var in ('swapped','spatial'):
            assert summary(np.stack(imgs['original']),np.stack(imgs[var]))==src[var]
        gates[panel]=bool(moved/merged>=.90 and src['swapped']['rate']>=.10 and
                           src['spatial']['pixel_rate']>=.90 and src['spatial']['joint_tv']==0)
    assert len(gates)==9
    report.update(gates=gates,passed=all(gates.values()),roster=roster,original=sha(H/'bills.json'),
        checks=sha(out/'frozen.csv'),files=sha(out/'files.csv'),formal=False)
    save(out/'validated.json',report)
    print('Gate',gates)


FUN.update(seal=seal)

def score(out):
    import torch
    import cifar10_fm_hilbert_rgb as h
    from cifar10_tile_init import interval
    assets(out)
    accepted=read(out/'validated.json')
    assert accepted['passed'] and all(accepted['gates'].values())
    assert sha(out/'files.csv')==accepted['files'] and sha(out/'frozen.csv')==accepted['checks']
    assert all(sha(h.ASSET/k)==v for k,v in read(h.study.OLD/'inputs-lock.json')['feature_assets'].items())
    radius=read(H/'scores.json')['radius']
    assert radius==read(h.bit.QC/'qualification.json')['coverage']['radius']
    with np.load(H/'features.npz') as z:
        data=dict(z)
    y,gw,rw,labels=[data[k] for k in ('ref','gw','rw','labels')]
    with np.load(h.bit.QC/'controls.npz') as z:
        np.testing.assert_array_equal(y,z['true_ref_cls'])
    assert y.shape==(20,192) and gw.shape==(1999,12) and rw.shape==(1999,20)
    assert np.all(gw.sum(1)==12) and np.all(rw.sum(1)==20)
    feats=dict(ref=y,labels=labels,rw=rw,gw=gw)
    values={}
    diffs={}
    samples={}
    ex=[]
    def diff(x,z):
        value=float(h.mmd(x,y)-h.mmd(z,y))
        draws=h.sampled_effect(h.kernel(x,x)-h.kernel(z,z),h.kernel(x,y)-h.kernel(z,y),gw,rw)
        return value,draws
    def summarize(pair):
        point,boots=pair
        return dict(value=float(point),basic95=interval(point,boots))
    def sub(a,b):
        return a[0]-b[0],a[1]-b[1]
    def avg(a,b):
        return (a[0]+b[0])/2,(a[1]+b[1])/2
    def positive(pair):
        return bool(pair[0]>=.1 and interval(*pair)[0]>0)
    def audit(name,key,pair):
        samples[name+'__'+key]=pair[1]
        return summarize(pair)
    roster=accepted['roster']
    files={(q['panel'],int(q['i']),q['variant']):q for q in rows(out/'files.csv')}
    with torch.inference_mode():
        model,processor=h.meter.model_assets()
        for panel,arm,seed,phase,paths in routes():
            guard()
            if arm=='rect':
                fname='features.npz' if phase=='trained' else 'initial-features.npz'
                with np.load(prior.ROOT[seed]/fname) as z:
                    expected=z['rect']
            else:
                expected=data[panel.removeprefix('cal-')]
            scores={}
            coverage={}
            for v in VARIANTS:
                stack=[]
                for i,key in enumerate(roster):
                    f=out/panel/f'{i:02d}-{v}.png'
                    rec=files[panel,i,v]
                    assert rec['identity']==key['identity'] and rec['png']==sha(f)
                    with Image.open(f) as im:
                        stack.append(np.array(im))
                x=h.meter.features(np.stack(stack),model,processor)
                if v in ('original','identity'):
                    np.testing.assert_array_equal(x,expected)
                feats[panel+'__'+v]=x
                scores[v]=float(h.mmd(x,y))
                coverage[v]=h.meter.cover(x,y,radius)
                if v in ('original','identity'):
                    assert scores[v]==read(H/'scores.json')['scores'][panel]
                else:
                    pair=diff(x,expected)
                    diffs[panel,v]=pair
                    for j in range(12):
                        ex.append(dict(panel=panel,variant=v,i=j,identity=roster[j]['identity'],
                            delta=h.mmd(np.delete(x,j,0),y)-h.mmd(np.delete(expected,j,0),y)))
            values[panel]=dict(scores=scores,coverage=coverage,
                delta=audit(panel,'swap',diffs[panel,'swapped']),
                space=audit(panel,'space',diffs[panel,'spatial']),
                sensitive=positive(diffs[panel,'swapped']))
            print(panel,scores,values[panel]['delta'],flush=True)
    contrast={}
    for arm in ('cal','rect'):
        effects=[]
        changes=[]
        for seed in prior.SEEDS:
            init,trained=[diffs[f'{arm}-{seed}-{phase}','swapped'] for phase in prior.PHASES]
            J=sub(diffs['frequency','swapped'],trained)
            shift=sub(trained,init)
            effects.append(J)
            changes.append(shift)
            label=f'{arm}-{seed}'
            contrast[label]=dict(J=audit(label,'J',J),training_delta=audit(label,'training_delta',shift),
                passed=positive(J))
        contrast[arm]=dict(mean_J=audit(arm,'mean_J',avg(*effects)),
            mean_training_delta=audit(arm,'mean_training_delta',avg(*changes)),
            stable=all(positive(diffs[f'{arm}-{s}-trained','swapped']) for s in prior.SEEDS))
    verdict=values['frequency']['sensitive'] and all(contrast[f'cal-{s}']['passed'] for s in prior.SEEDS)
    paired={}
    for seed in prior.SEEDS:
        for v in ('original','swapped','spatial'):
            label=f'cal-{seed}-trained'
            pair=diff(feats[label+'__'+v],feats['frequency__'+v])
            paired[label+'__'+v]=audit(label,'gap_'+v,pair)
        initial=paired[label+'__original']['value']
        new=paired[label+'__swapped']['value']
        assert abs(initial-new-contrast[f'cal-{seed}']['J']['value'])<1e-12
    write_rows(out/'leave.csv',ex)
    net.archive(out/'features.npz',feats)
    net.archive(out/'draws.npz',samples)
    save(out/'scores.json',dict(arms=values,contrasts=contrast,frequency_gaps=paired,
        matched_content=verdict,features=sha(out/'features.npz'),draws=sha(out/'draws.npz'),
        radius=radius,paired=12,reference=20,formal=False))
    print('Primary',verdict,contrast['cal'])


FUN.update(score=score)

def edge_profile(out):
    """Use the original word OCCURRENCE number, not the ID, to partition physical edges."""
    tables,kind,freq,donor,changed=assets(out)
    ref=read(out/'validated.json')
    points=np.arange(3072).reshape(4,4,4,4,2,2,3).transpose(0,2,4,1,3,5,6).reshape(32,32,3)
    ids_at=np.argsort(points.ravel()).reshape(16,192)
    measures=[]
    total={}
    labs=('original','swapped','spatial')
    for panel,data in ref['panels'].items():
        counts=np.zeros((3,2,5),dtype=np.int64)
        for i in range(12):
            path=out/panel/f'{i:02d}'
            with np.load(path.with_suffix('.npz')) as z:
                layout=np.full(3072,-1,dtype=int)
                placements=z['placements'].astype(int)
                expected=int((placements[:,5]>0).sum()+3*(placements[:,5]==3).sum())
            rgb=np.stack([np.fromfile(str(path)+'-'+lab+'.rgb',np.uint8) for lab in labs])
            for j,(_,q,at,w,_,k) in enumerate(placements):
                positions=ids_at[q,list(t.GEOM[at][k])]
                assert np.all(layout[positions]<0) and k==kind[w]
                layout[positions]=j
                if k:
                    for z,lab in enumerate(labs[:2]):
                        assert rgb[z,positions].tobytes()==tables[lab][w][2]
            assert (layout>=0).all()
            layout=layout.reshape(32,32,3)
            rgb=rgb.reshape(3,32,32,3).astype(np.int16)
            n=0
            for ax in (0,1):
                same=np.diff(layout,axis=ax)==0
                n+=same.sum()
                jumps=np.diff(rgb,axis=ax+1)
                for inside,mask in enumerate((~same,same)):
                    for z,lab in enumerate(labs):
                        e=jumps[z][mask]
                        v=[e.size,np.abs(e).sum(),(np.abs(e)<=1).sum(),(e!=jumps[0][mask]).sum(),(np.abs(e)>12).sum()]
                        counts[z,inside]+=v
                        measures.append(dict(panel=panel,i=i,axis=('vertical','horizontal')[ax],inside=inside,
                            variant=lab,n=v[0],absolute=v[1],le_one=v[2],changed=v[3],over12=v[4]))
            assert n==expected
        assert np.all(counts[:,:,0].sum(1)==12*3*2*31*32) and not counts[:2,1,4].any()
        total[panel]={}
        for z,lab in enumerate(labs):
            for inside,name in enumerate(('boundary','interior')):
                n,d,l,c,u=map(int,counts[z,inside])
                total[panel][lab+'_'+name]=dict(n=n,absmean=d/n,le_one=l/n,changed=c/n,over12=u/n)
        print(panel,'within mean',*[round(total[panel][k+'_interior']['absmean'],3) for k in labs],
              'outside',*[round(total[panel][k+'_boundary']['absmean'],3) for k in labs])
    write_rows(out/'edges.csv',measures)
    save(out/'edges.json',total)


FUN.update(edges=edge_profile)

def mass(out):
    """Pure add-one arm only. Condition on the entire trajectory of shapes, not on the IDs."""
    tables,kind,freq,donor,changed=assets(out)
    paths=next(p for l,_,_,_,p in routes() if l=='frequency')
    region=read(out/'validated.json')['panels']['frequency']
    weight=freq+1
    groups={}
    marginal={}
    for k in range(4):
        ids=np.flatnonzero(kind==k)
        p=weight[ids]/weight[ids].sum()
        q=weight[np.argsort(donor)[ids]]/weight[ids].sum()
        tv=float(abs(p-q).sum()/2)
        assert abs(q.sum()-1)<1e-12 and np.all((p<2*q)&(q<2*p))
        payload=np.array([list(tables['original'][i][2]) for i in ids])
        hists=np.zeros((2,256))
        for col in payload.T:
            for i,row in enumerate((p,q)):
                hists[i]+=np.bincount(col,weights=row,minlength=256)
        marginal[k]=hists
        groups[k]=dict(types=len(ids),bytes=payload.shape[1],total_weight=int(weight[ids].sum()),
            payload_tv=tv,byte_tv=float(abs(hists[0]-hists[1]).sum()/(2*payload.shape[1])),
            movement=float(p[changed[ids]>0].sum()),kl=float(p@np.log(p/q)))
        assert groups[k]['byte_tv']<=tv+1e-12
    legal={}
    masks={}
    for mask in (1,3,5,15):
        legal[mask]=ids=np.flatnonzero((1<<kind)&mask)
        p=weight[ids]/weight[ids].sum()
        q=weight[np.argsort(donor)[ids]]/weight[ids].sum()
        tv=float(abs(p-q).sum()/2)
        assert np.isclose(tv,sum(groups[k]['payload_tv']*p[kind[ids]==k].sum() for k in range(4)))
        masks[mask]=dict(tv=tv,n=0)
    exp=np.zeros((2,3,256))
    entries=[]
    shapes=np.zeros(4,dtype=int)
    for i,path in enumerate(paths):
        part=np.zeros((2,3,256))
        count=np.zeros((4,3),dtype=int)
        with np.load(path.with_suffix('.npz')) as old_run, np.load(out/'frequency'/f'{i:02d}.npz') as z:
            for k in range(16):
                chosen=old_run[f'{k}_chosen']
                saved=z['placements']
                np.testing.assert_array_equal(chosen[:,[0,1,3,4]],saved[saved[:,0]==k][:,[1,2,4,3]])
                for j,(_,at,_,m,word,u,lo,hi) in enumerate(chosen):
                    ids=legal[int(m)]
                    expected=prior.sample_id(weight[ids],ids,u)
                    assert (word,lo,hi)==expected[:3] and old_run[f'{k}_detail'][j,3]==expected[3]
                    masks[int(m)]['n']+=1
                    count[kind[int(word)],int(at)%3]+=1
        for k in range(4):
            part+=count[k][None,:,None]*marginal[k][:,None,:]
        assert np.allclose(part.sum(axis=2),1024)
        exp+=part
        shapes+=count.sum(1)
        entries.append(dict(i=i,counts=count.tolist(),channel_tv=(abs(part[0]-part[1]).sum(1)/2048).tolist()))
    n=int(shapes.sum())
    assert n==region['source_bill']['committed']==sum(a['n'] for a in masks.values())
    assert shapes.tolist()==[region['source_bill'][k] for k in ('literal','right','down','square')]
    avg=lambda field:sum(groups[k][field]*int(v) for k,v in enumerate(shapes))/n
    result=dict(groups=groups,legal=masks,exposure=shapes.tolist(),words=n,by_image=entries,
        mask_average_tv=sum(a['n']*a['tv'] for a in masks.values())/n,
        shape_average_tv=avg('payload_tv'),merged_tv=avg('payload_tv')*n/(n-int(shapes[0])),
        expected_tv=(abs(exp[0]-exp[1]).sum(1)/(2*12*1024)).tolist(),
        expected_shift=((exp[1]-exp[0])@np.arange(256)/(12*1024)).tolist(),
        conditional_KL_per_image=avg('kl')*n/12)
    save(out/'mass.json',result)
    print(groups,masks)
    print('Mask average, shape average, merged TV, expected channel TV, KL/image',
         result['mask_average_tv'],result['shape_average_tv'],result['merged_tv'],result['expected_tv'],
         result['conditional_KL_per_image'])


FUN.update(mass=mass)

def review(out):
    import base64
    verify=read(out/'validated.json')
    s=read(out/'scores.json')
    edges=read(out/'edges.json')
    records={(r['panel'],int(r['i'])):r for r in rows(out/'frozen.csv')}
    files={(r['panel'],int(r['i']),r['variant']):r for r in rows(out/'files.csv')}
    captions=['原词典','逆映射正控','同形近频错配','整像素打散']
    labels={'frequency':'纯词频 · 共享 12 图'}
    for arm,title in [('cal','组概率校准'),('rect','原生矩形')]:
        for tag,phase in [('trained','训练后'),('initial','零更新')]:
            for seed in prior.SEEDS:
                labels[f'{arm}-{seed}-{tag}']=f'{title} · {phase} · {seed}'
    html=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定矩形词流的像素负载对照</title>
<style>
*{box-sizing:border-box}body{font:16px/1.6 system-ui,sans-serif;background:#f4f4ee;color:#162c37;max-width:1120px;margin:auto;padding:0 20px 48px}
h1{line-height:1.3;font-size:clamp(22px,4vw,36px);margin:6px 0}header{padding:32px 0 8px}p{max-width:78ch}small,em{color:#41646a;font-style:normal}span{color:#075955;font-weight:bold}
nav{background:#f4f4ee;position:sticky;top:0;padding:10px 0;border-bottom:1px solid #bccac5;display:flex;flex-wrap:wrap;gap:10px;align-items:center}
select,button{font:inherit;background:white;color:#133b39;border:1px solid #bacac6;padding:6px;border-radius:6px;max-width:100%}
button{cursor:pointer}h2{font-size:20px}figure{background:white;margin:0;border-radius:8px;padding:14px}figcaption{margin-bottom:8px;font-size:14px}
.pairs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,470px),1fr));gap:14px}.imgs{display:grid;grid-template-columns:repeat(4,1fr);gap:6px;text-align:center;font-size:13px}
img{image-rendering:pixelated;display:block;width:100%;height:auto;margin-bottom:5px}
a{color:#025960}section{scroll-margin-top:90px}footer{margin-top:28px}
</style>
<header><small>MBPE　/　CIFAR-10 已见开发　/　32 × 32 RGB8</small>
<h1>不动词流与位置，只换矩形里的字节</h1>
<p>原典与正控应完全一致。错配保持每张图的词 ID、形状和位置。末列另对原图的 RGB 三元组整体乱序，保持颜色直方图。点击原图可打开 32 × 32 PNG。所有图仅作离线诊断。</p></header>
<nav><select aria-label="切换对照组" id="panel">''']
    for k,title in labels.items():
        html.append(f'<option value="{k}">{title}</option>')
    html.append('<'+'/select><button id="all">展开九组</button><small>每组 12 图 · 共享 20 张参考 · MMD² 越低越好</small></nav>')
    n=0
    for k,title in labels.items():
        arm=s['arms'][k]
        change=arm['delta']
        a,b=change['basic95']
        page=verify['panels'][k]
        covered=[v['covered'] for v in arm['coverage'].values()]
        assert covered==[1]*4
        means=' / '.join(format(edges[k][lab+'_interior']['absmean'],'.2f') for lab in ('original','swapped','spatial'))
        html.append(f"""<section id="{k}"><h2>{title}</h2>
        <p>错配减原典 <span>{change['value']:+.3f}</span>　配对 95% 区间 [{a:+.3f}, {b:+.3f}]　每列覆盖 1/20<br>
        <small>错配改变 {page['swapped']['rate']:.2%} 的通道字节。按相同词内坐标计算，原典、错配和打散的平均相邻绝对差为 {means}。</small></p>
        <div class="pairs">""")
        for i,item in enumerate(verify['roster']):
            f=records[k,i]
            html.append(f"""<figure><figcaption>{item['identity']}　<em>{f['n']} 词 · 改变 {f['changed']}/3072 字节</em></figcaption><div class="imgs">""")
            for lab,caption in zip(VARIANTS,captions,strict=True):
                rel=f'{k}/{i:02d}-{lab}.png'
                assert sha(out/rel)==files[k,i,lab]['png']
                enc=base64.b64encode((out/rel).read_bytes()).decode('ascii')
                html.append(f"""<div><a href="{rel}"><img src="data:image/png;base64,{enc}" alt="{k} {i} {caption}"></a>{caption}<br>{arm['scores'][lab]:.3f}</div>""")
                n+=1
            html.append('</div></figure>')
        html.append('</div></section>')
    html.append('''<footer>每列数字为整组分数，单图无 MMD²。不同初始化共用一次纯词频结果。
<a href="scores.json">配对分数</a> · <a href="marginals.csv">像素边际</a> · <a href="frozen.csv">费用</a></footer>
<script>
const list=document.getElementById('panel'),all=document.getElementById('all');
function redraw(multi){
 document.querySelectorAll('section').forEach(s=>s.hidden=!multi && s.id!==list.value);
 all.textContent=multi?'仅当前组':'展开九组';
 all.setAttribute('aria-pressed',String(multi));window.scrollTo(0,0);
}
list.onchange=()=>redraw(false);all.onclick=()=>redraw(all.getAttribute('aria-pressed')!=='true');redraw(false);
</script></html>''')
    assert n==432
    write(out/'review.html','\n'.join(html).encode())
    print(n,sha(out/'review.html'))


FUN.update(review=review)
if __name__=='__main__':main()
