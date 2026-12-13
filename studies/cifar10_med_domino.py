"""Measure the interaction of native MED and horizontal/vertical byte pairs."""
from collections import Counter
from pathlib import Path
import gc
import itertools
import struct
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cifar10_med_residual_codec as med
import cifar10_rect_attention as rect
import cifar10_rect_domino as old
import cifar10_rect_draw as draw
from cifar10_rect_attention import (att,pack,setup,guard,save,read,rows,write_rows,sha,
                                    COORD,ADDR,N,V,HEADER)
from cifar10_fm_visible_mask import archive

BASE=Path('tmp/2026-12-13-cifar-domino/run-r01')
PRIOR=old.PRIOR
LAYOUT=rect.OLD
TAGS={'raw':b'RGB1','rgb_hv':b'R2D1','med':b'MED1','med_hv':b'M2D1'}
QUOTA=(784,225)
FORBIDDEN=(0,-2,-2)
PHASES={}


def main():
    out,stage=setup()
    guard()
    PHASES[stage](out)


def original():
    table,rules=rect.dictionary(PRIOR/'rect.dict','rect')
    reserved=[i for i,x in enumerate(table) if x[:2]==(2,2)]
    assert len(reserved)==15
    masked=[FORBIDDEN if t in reserved else rule for t,rule in enumerate(rules,256)]
    assert all(max(a,b)<256 for _,a,b in masked)
    assert tuple(sum(a>=0 and d==axis for d,a,b in masked) for axis in (0,1))==QUOTA
    return table,masked,reserved


def train_pairs(scans,reserved):
    # The two directions share a pool of currently unclaimed literal slots.
    assert scans.shape==(80,N) and scans.dtype==np.uint8
    source=scans.ravel().astype(np.int32)
    neighbors=rect.neighbors(80)
    axis,left=np.where(neighbors>=0)
    right=neighbors[axis,left]
    assert len(left)==80*32*31*3*2 and (left<right).all()
    codes=(axis*65536+source[left]*256+source[right]).astype(np.int32)
    order=np.argsort(codes,kind='stable')
    weights=np.bincount(codes,minlength=131072)
    ends=weights.cumsum()
    starts=ends-weights
    remaining=list(QUOTA)
    present=np.ones(len(left),bool)
    # Incident edges at each endpoint include opposite-direction competitors.
    incident=np.full((source.size,4),len(left),np.int32)
    incident[left,axis]=np.arange(len(left))
    incident[right,axis+2]=np.arange(len(left))
    grid=source.copy()
    records=[]
    rules=[]
    for token in range(256,V):
        if token in reserved:
            rules.append(FORBIDDEN)
            continue
        if token%32==0:guard()
        lo=0 if remaining[0] else 65536
        hi=131072 if remaining[1] else 65536
        key=lo+int(weights[lo:hi].argmax())
        d,payload=divmod(key,65536)
        a,b=divmod(payload,256)
        ids=order[starts[key]:ends[key]]
        valid=ids[present[ids]]
        freq=int(weights[key])
        assert len(valid)==freq and remaining[d]>0
        if freq<2:raise ValueError('insufficient fit-side frequency')
        accepted=[]
        for j in valid:
            u,v=left[j],right[j]
            if grid[u]==a and grid[v]==b:
                grid[u]=token
                grid[v]=-1
                accepted.extend((u,v))
        affected=np.unique(incident[accepted].ravel())
        affected=affected[affected<len(left)]
        removed=affected[present[affected]]
        np.add.at(weights,codes[removed],-1)
        present[removed]=False
        assert weights[key]==0 and accepted
        remaining[d]-=1
        records.append(dict(token=token,direction=d,left=a,right=b,adjacent=freq,
                            saved=len(accepted)//2,h_left=remaining[0],v_left=remaining[1]))
        rules.append((d,a,b))
    assert remaining==[0,0] and len(records)==sum(QUOTA)
    np.testing.assert_array_equal(weights,np.bincount(codes[present],minlength=131072))
    return rules,records,grid.reshape(80,N)


def dictionary(data,reserved):
    if len(data)!=4232 or rect.DICTIONARY.unpack_from(data)!=(b'DD01',256,1024):
        raise ValueError('dictionary header')
    table=rect.basis()
    rules=[]
    for i in range(1024):
        a,b=struct.unpack_from('<HH',data,8+4*i)
        d=(data[4104+i//8]>>(i%8))&1
        if 256+i in reserved:
            if (d,a,b)!=(0,65535,65535):raise ValueError('bad reserved slot')
            table.append((0,0,b''))
            rules.append(FORBIDDEN)
        else:
            if max(a,b)>=256:raise ValueError('not two literals')
            table.append((1+d,2-d,bytes((a,b))))
            rules.append((d,a,b))
    if len(set(table))!=1266:raise ValueError('duplicate pair')
    if tuple(sum(a>=0 and d==k for d,a,b in rules) for k in (0,1))!=QUOTA:
        raise ValueError('axis quota')
    return table,rules


def fit(out):
    # No development pixel path is constructed here.
    meta=read(PRIOR/'lock.json')
    assert not meta['formal'] and sha(PRIOR/'rect.dict')==meta['side']['rect']
    assert len(meta['fit'])==len(set(meta['fit']))==80
    _,_,reserved=original()
    scans=[]
    paths=[Path(m.__file__) for m in (med,rect,old,att,draw,pack)]
    paths+=[PRIOR/'lock.json',PRIOR/'rect.dict',out.parent/'protocol.md']
    for i in range(80):
        src=LAYOUT/'wire'/f'{i}.rgbscan'
        paths.append(src)
        rgb=pack.unscan(rect.source(i,meta['fit']),32,32)
        coded=med.residual(rgb,'med')
        np.testing.assert_array_equal(med.restore(coded,'med'),rgb)
        scans.append(pack.scan(coded))
    x=np.stack(scans)
    rules,ledger,grid=train_pairs(x,reserved)
    data=rect.DICTIONARY.pack(b'DD01',256,1024)
    data+=b''.join(struct.pack('<HH',65535,65535) if a<0 else struct.pack('<HH',a,b) for d,a,b in rules)
    data+=np.packbits([d for d,a,b in rules],bitorder='little').tobytes()
    old.put(out/'med.dict',data)
    _,stored=dictionary((out/'med.dict').read_bytes(),reserved)
    assert rules==stored
    np.testing.assert_array_equal(rect.apply_rules(x,stored),grid)
    write_rows(out/'rules.csv',ledger)
    save(out/'fit.json',dict(fit=meta['fit'],fit_scans=[att.digest(y) for y in x],
         quota=QUOTA,forbidden=reserved,inputs={str(f):sha(f) for f in paths},formal=False,
         ledger=sha(out/'rules.csv'),side=sha(out/'med.dict'),heads=[256,V],
         kept=int((grid>=0).sum()),torch=rect.torch.__version__,numpy=np.__version__))
    print('fit frozen',len(ledger),len(data),'bytes',sha(out/'med.dict'),'last',ledger[-1])


PHASES['fit']=fit


def locked(out):
    lock=read(out/'fit.json')
    assert not lock['formal'] and lock['side']==sha(out/'med.dict') and lock['ledger']==sha(out/'rules.csv')
    assert all(sha(Path(k))==v for k,v in lock['inputs'].items())
    tab,rule,blocked=original()
    assert lock['forbidden']==blocked
    mt,mr=dictionary((out/'med.dict').read_bytes(),blocked)
    return lock,{'med_hv':(mt,mr),'rgb_hv':(tab,rule)}



def encode(arm,ids):
    pair=arm.endswith('_hv')
    if not 0<len(ids)<=N or (not pair and len(ids)!=N):raise ValueError('count')
    top=V if pair else 256
    if np.min(ids)<0 or np.max(ids)>=top:raise ValueError('class range')
    return HEADER.pack(TAGS[arm],32,32,0,11 if pair else 8,len(ids)) + (
        pack.pack(ids) if pair else np.asarray(ids,dtype='u1').tobytes())


def decode(frame,books,banned):
    if len(frame)<HEADER.size:raise ValueError('short header')
    tag,h,w,flag,bits,n=HEADER.unpack_from(frame)
    arm={t:k for k,t in TAGS.items()}.get(tag)
    if not arm or (h,w,flag)!=(32,32,0):raise ValueError('frame metadata')
    payload=frame[HEADER.size:]
    if arm in books:
        if not 1<=n<=N or bits!=11:raise ValueError('pair header')
        ids=pack.unpack(payload,n)
        if ids.max()>=V or set(map(int,ids)).intersection(banned):raise ValueError('reserved or unknown')
        coded,tokens,anchors=rect.decode(b'R2D1'+frame[4:],'rect',books[arm][0])
        assert np.array_equal(ids,tokens)
    else:
        if (n,bits,len(payload))!=(N,8,N):raise ValueError('literal extent')
        ids=np.frombuffer(payload,dtype=np.uint8)
        coded=pack.unscan(ids,32,32)
        anchors=None
    rgb=med.restore(coded,'med') if arm.startswith('med') else coded
    return arm,rgb,ids,anchors,coded


def validation(out):
    lock,books=locked(out)
    base=old.wires(BASE)
    assert lock['fit']==base['sources'][:80] and len(set(base['sources']))==100
    with np.load(BASE/'source.npz') as x:
        scans=x['scan']
        pairs=x['pairs']
    assert pairs.shape==(50,2) and sorted(pairs[:40].ravel())==list(range(80))
    assert sorted(pairs[40:].ravel())==list(range(80,100))
    return lock,books,base,scans,pairs


def wire(out):
    lock,books,base,raw,pairs=validation(out)
    residual=np.stack([pack.scan(med.residual(pack.unscan(x,32,32),'med')) for x in raw])
    assert [att.digest(x) for x in residual[:80]]==lock['fit_scans']
    grids={a:rect.apply_rules(residual if a=='med_hv' else raw,rules) for a,(_,rules) in books.items()}
    source={(int(x['i']),x['arm']):x for x in rows(BASE/'images.csv')}
    inventory=[]
    usage={}
    (out/'wire').mkdir(exist_ok=True)
    tensors={}
    masks=[]
    for i in range(100):
        guard()
        role='fit' if i<80 else 'dev'
        digest=base['sources'][i]
        input_rgb=pack.unscan(raw[i],32,32)
        assert att.digest(input_rgb)==digest
        owners={}
        for arm in TAGS:
            literal=residual[i] if arm.startswith('med') else raw[i]
            if arm in grids:
                g=grids[arm][i]
                seq=g[g>=0]
            else:seq=literal
            data=encode(arm,seq)
            if arm=='rgb_hv':
                archived=BASE/'wire'/f'{i}.hvg'
                assert sha(archived)==source[i,'hvg']['sha'] and data==archived.read_bytes()
            path=out/'wire'/f'{i}.{arm}'
            if path.exists():
                assert path.read_bytes()==data
            else:
                old.put(path,data)
            name,img,ids,anc,coded=decode(path.read_bytes(),books,lock['forbidden'])
            assert name==arm and att.digest(img)==digest and encode(arm,ids)==data
            np.testing.assert_array_equal(ids,seq)
            np.testing.assert_array_equal(pack.scan(coded),literal)
            np.testing.assert_array_equal(img,input_rgb)
            counts=Counter(map(int,ids))
            usage.setdefault((role,arm),Counter()).update(counts)
            h=v=0
            if arm in books:
                np.testing.assert_array_equal(anc,np.flatnonzero(g>=0))
                table=books[arm][0]
                h=sum(n for t,n in counts.items() if table[t][1]==2)
                v=sum(n for t,n in counts.items() if table[t][0]==2)
                owners[arm]=rect.ownership(ids,table,anc)
            else:owners[arm]=np.arange(N)
            assert h+v+len(ids)==N
            width=11 if arm in books else 8
            tail=8*(len(data)-HEADER.size)-width*len(ids)
            assert 0<=tail<8
            inventory.append(dict(i=i,role=role,arm=arm,rgb=digest,scan=att.digest(literal),tokens=len(ids),
                 h=h,v=v,literals=N-2*(h+v),distinct=len(counts),full_head=V if width==11 else 256,
                 header=HEADER.size,word_bits=width*len(ids),tail=tail,byte_count=len(data),
                 side=4232 if width==11 else 0,sha=sha(path),valid=True))
            tensors[arm+str(i)]=ids.astype('<u2')
        # Shared physical mask in the new MED pair. This is not a quality test.
        owner=owners['med_hv']
        for arm in ('med','med_hv'):
            target=tensors[arm+str(i)]
            keep=np.random.default_rng([131217,i]).random(N)[owner]<.5
            visible=np.zeros(len(target),bool)
            visible[owners[arm]]=keep
            assert np.array_equal(visible[owners[arm]],keep)
            width=V if arm=='med_hv' else 256
            z=np.random.default_rng([131217,i,width]).integers(width,size=len(target))
            noisy=np.where(visible,target,z).astype('<u2')
            tensors[arm+'_input'+str(i)]=noisy
            masks.append(dict(i=i,arm=arm,keep=att.digest(keep),visible=int(keep.sum()),noisy=att.digest(noisy)))
    assert sum(x['tokens'] for x in inventory if x['role']=='fit' and x['arm']=='med_hv')==lock['kept']
    types=[]
    for arm in TAGS:
        for t in range(V if arm in books else 256):
            blocked=t in lock['forbidden']
            h,w,b=(books[arm][0][t] if arm in books else (1,1,bytes([t])))
            fit=usage['fit',arm][t]
            dev=usage['dev',arm][t]
            if blocked:assert not fit+dev
            types.append(dict(arm=arm,id=t,kind='disabled' if blocked else 'literal' if t<256 else 'H' if w==2 else 'V',
                              value='' if blocked else b.hex(),fit=fit,dev=dev))
    for x in rows(out/'rules.csv'):
        assert usage['fit','med_hv'][int(x['token'])]==int(x['saved'])
    write_rows(out/'types.csv',types)
    write_rows(out/'images.csv',inventory)
    write_rows(out/'masks.csv',masks)
    archive(out/'tensors.npz',tensors)
    save(out/'wire.json',dict(frames=len(inventory),failed=0,formal=False,fit=sha(out/'fit.json'),
        old_lock=sha(BASE/'lock.json'),source=sha(BASE/'source.npz'),
        files={k:sha(out/k) for k in ('types.csv','images.csv','masks.csv','tensors.npz')}))
    print('frames',len(inventory),'archived RGB pairs identical 100','byte exact all')


PHASES['wire']=wire


def bound(out):
    result=validation(out)
    w=read(out/'wire.json')
    assert w['fit']==sha(out/'fit.json') and w['frames']==400 and w['failed']==0
    assert all(sha(out/k)==v for k,v in w['files'].items())
    return result

def bill(out):
    *_,pairs=bound(out)
    old_ledger=rows(BASE/'b2.csv')
    assert sha(BASE/'b2.csv')==read(BASE/'traces.json')['files']['b2.csv']
    prior={(r['name'],r['arm']):r for r in old_ledger}
    jobs=[]
    index={(int(x['i']),x['arm']):x for x in rows(out/'images.csv')}
    line=[]
    for ix,pair in enumerate(pairs):
        role='fit' if ix<40 else 'dev'
        for arm in TAGS:
            x,y=[index[int(i),arm] for i in pair]
            batch=old.shape_rows(pair,role,ix,arm,int(x['tokens']),int(y['tokens']),int(x['full_head']))
            jobs.append(batch)
            if arm in ('raw','rgb_hv'):
                prev=prior[batch['name'],'raw' if arm=='raw' else 'hvg']
                assert all(str(v)==prev[k] for k,v in batch.items() if k!='arm')
            for cur,other in ((x,y),(y,x)):
                word_count=int(cur['tokens'])
                line.append(dict(**cur,name=batch['name'],partner=other['i'],pad=batch['L']-word_count,
                   paid=batch['L'],logits=batch['L']*batch['V'],head=batch['head']//2,
                   interactions=(batch['qk']+batch['av'])//2,total=batch['total']//2))
    write_rows(out/'positions.csv',line)
    write_rows(out/'b2.csv',jobs)
    save(out/'bill.json',dict(count=len(jobs),paired=len(line),formal=False,wire=sha(out/'wire.json'),
        files={k:sha(out/k) for k in ('b2.csv','positions.csv')}))
    print(len(jobs),'B2',len(line),'charged rows',flush=True)


PHASES['bill']=bill


def billed(out):
    bound(out)
    receipt=read(out/'bill.json')
    assert receipt['wire']==sha(out/'wire.json') and receipt['count']==200
    assert all(sha(out/k)==h for k,h in receipt['files'].items())
    return rows(out/'b2.csv')


def probe(out):
    jobs=billed(out)
    prior={}
    for origin,tag in [(PRIOR,'raw'),(BASE,'hvg')]:
        trace=origin/'traces.csv'
        if origin==PRIOR:assert sha(trace)==read(origin/'report.json')['traces']
        else:assert sha(trace)==read(origin/'traces.json')['files']['traces.csv']
        for rec in rows(trace):
            if rec['arm']==tag:prior[rec['name'],tag]=rec
    assert len(prior)==100
    with np.load(out/'tensors.npz') as z:data=dict(z)
    results=[]
    with patch.dict(att.ARMS,{'med':256,'med_hv':V},clear=True):
        for j in jobs:
            guard()
            name=j['name']
            arm=j['arm']
            pair=[int(j['left']),int(j['right'])]
            if arm in ('med','med_hv'):
                f=out/(name+'-global-'+arm+'.json')
                if not f.exists():
                    gc.collect()
                    detail=att.experiment(out,data,name,pair,'global',arm)
                    if not detail['executed']:raise MemoryError('4 GiB guard failed')
            else:
                origin,tag=(PRIOR,'raw') if arm=='raw' else (BASE,'hvg')
                f=origin/(name+'-global-'+tag+'.json')
                assert prior[name,tag]['proof']==sha(f)
            d=read(f)
            assert d['executed'] and d['indices']==pair and d['mode']=='global'
            assert d['arm']==('hvg' if arm=='rgb_hv' else arm)
            assert int(j['active'])==d['active']
            assert all(str(v)==j[k] for k,v in d['specs'].items())
            peak=max(m['bytes'] for m in d['peaks'].values())
            assert int(j['peak'])==peak
            assert len(d['matmul'])==21 and sum(z['flop'] for z in d['matmul'])==int(j['total'])
            results.append(dict(**j,observed_peak=peak,trunk=d['trunk_hash'],params=d['params_bytes'],
               peak_rss=d['rss_sampled_max'],free=d['available_min'],path=str(f),proof=sha(f),reused=int(f.parent!=out)))
    assert len(results)==200 and len(set(t['trunk'] for t in results))==1
    write_rows(out/'traces.csv',results)
    new=[t for t in results if not t['reused']]
    save(out/'probe.json',dict(new=len(new),reused=len(results)-len(new),formal=False,updates=0,
                trace=sha(out/'traces.csv'),bill=sha(out/'bill.json'),free=min(t['free'] for t in new),
                peak_rss=max(t['peak_rss'] for t in new),trunk=new[0]['trunk']))
    print('validated',len(results),'traces',len(new),'new, no updates')


PHASES['probe']=probe

def verified(out):
    jobs=billed(out)
    proof=read(out/'probe.json')
    assert proof['trace']==sha(out/'traces.csv') and proof['bill']==sha(out/'bill.json')
    assert len(jobs)==200 and proof['new']==proof['reused']==100 and proof['updates']==0
    for f,j in zip(rows(out/'traces.csv'),jobs,strict=True):
        assert sha(Path(f['path']))==f['proof']
        assert all(f[k]==v for k,v in j.items())
    return jobs


def report(out):
    jobs=verified(out)
    frames={(x['i'],x['arm']):x for x in rows(out/'images.csv')}
    for (i,a),meta in frames.items():
        path=out/'wire'/f'{i}.{a}'
        assert sha(path)==meta['sha'] and path.stat().st_size==int(meta['byte_count'])
    types=rows(out/'types.csv')
    summaries=[]
    effects=[]
    interaction=[]
    gates=[]
    contrasts=[('raw','rgb_hv'),('med','med_hv'),('rgb_hv','med_hv'),('raw','med')]
    keys=['active','pad','paid','qkv','project','expand','contract','qk','av','head','total']
    for role,n in [('fit',40),('dev',10)]:
        ids=np.random.default_rng(131219).integers(n,size=(4096,n))
        cols={}
        for arm in TAGS:
            batches=[x for x in jobs if x['arm']==arm and x['role']==role]
            assert len(batches)==n
            records=[v for v in frames.values() if v['arm']==arm and v['role']==role]
            counts=np.array([int(v[role]) for v in types if v['arm']==arm])
            side=int(records[0]['side'])
            cols[arm]={k:np.asarray([int(t[k]) for t in batches]) for k in keys+['peak']}
            cols[arm]['files']=np.asarray([sum(int(frames[b[k],arm]['byte_count']) for k in ('left','right')) for b in batches])
            heavy=max(int(b['peak']) for b in batches)
            tied=[b['name'] for b in batches if int(b['peak'])==heavy]
            item=dict(role=role,arm=arm,images=len(records),classes=len(counts),used=int((counts>0).sum()),
                used_pairs=int((counts[256:]>0).sum()),maxL=max(int(b['L']) for b in batches),peak=heavy,
                heaviest=tied[0],peak_ties=len(tied),side=side,
                **{k:int(cols[arm][k].sum()) for k in keys+['files']},
                **{k:sum(int(z[k]) for z in records) for k in ('h','v','literals','tail','word_bits','header')})
            assert item['active']==counts.sum()==N*len(records)-item['h']-item['v']
            assert item['files']*8==8*item['header']+item['word_bits']+item['tail']
            item.update(shared=item['files']+side,private=item['files']+side*len(records),
                        logits=len(counts)*item['paid'],interactions=item['qk']+item['av'])
            summaries.append(item)
        for base,new in contrasts:
            for k in ('active','pad','paid','total','head','qk','peak','files'):
                a,b=cols[base][k],cols[new][k]
                reduce=np.max if k=='peak' else np.sum
                before,after=map(lambda x:int(reduce(x)),(a,b))
                dx=reduce(a[ids],axis=1)-reduce(b[ids],axis=1)
                lo,hi=np.quantile(dx,[.025,.975])
                pct=[None,None,None]
                if before and np.all(reduce(a[ids],axis=1)>0):
                    pct=[1-after/before,*np.quantile(dx/reduce(a[ids],axis=1),[.025,.975])]
                effects.append(dict(role=role,base=base,new=new,metric=k,before=before,after=after,
                     saved=before-after,lo=lo,hi=hi,ratio=pct[0],low=pct[1],high=pct[2],
                     wins=int((a>b).sum()),tied=int((a==b).sum()),losses=int((a<b).sum())))
        for k in ('active','pad','paid','total','head','qk','peak','files'):
            raw,rgb,med0,both=[cols[arm][k] for arm in TAGS]
            reduce=np.max if k=='peak' else np.sum
            def aggregate(a):return int(reduce(a)),reduce(a[ids],axis=1)
            a,b,c,d=map(aggregate,(raw,rgb,med0,both))
            mass=(c[0]-d[0])-(a[0]-b[0])
            boot=(c[1]-d[1])-(a[1]-b[1])
            assert mass==(b[0]-d[0])-(a[0]-c[0])
            lo,hi=np.quantile(boot,[.025,.975])
            interaction.append(dict(role=role,metric=k,gain_rgb=a[0]-b[0],gain_med=c[0]-d[0],
                                    interaction=mass,lo=lo,hi=hi))
        for base in ('med','rgb_hv'):
            a,b=cols[base],cols['med_hv']
            gates.append(dict(role=role,base=base,flop=bool(100*b['total'].sum()<=95*a['total'].sum()),
                          peak=bool(b['peak'].max()<=a['peak'].max()),images=len(records)))
        print(role,'gain',[(z['base'],round(z['ratio']*100,3)) for z in effects if z['role']==role and z['metric']=='total'])
    write_rows(out/'summary.csv',summaries)
    write_rows(out/'effects.csv',effects)
    write_rows(out/'interaction.csv',interaction)
    ok=all(t['peak'] and t['flop'] for t in gates)
    save(out/'gate.json',dict(passed_cost=ok,gates=gates,formal=False,training=0,source=sha(out/'probe.json'),
         check={k:sha(out/k) for k in ('summary.csv','effects.csv','interaction.csv')}))
    print(gates,ok,flush=True)


PHASES['report']=report

def axes(out):
    # One shuffle per channel and picture. Same donor index before/after MED.
    lock,books,_,raw,pairs=bound(out)
    targets={(int(z['i']),z['arm']):z for z in rows(out/'images.csv')}
    frequencies={(v['arm'],int(v['id'])):int(v['fit']) for v in rows(out/'types.csv')}
    coords=np.asarray(COORD)
    shuffles=np.asarray([[np.random.default_rng([131220,i,c]).permutation(1024)
                          for c in range(3)] for i in range(100)],dtype='<u2')
    assert np.all(np.sort(shuffles,axis=-1)==np.arange(1024))
    archive(out/'donors.npz',dict(donors=shuffles))
    bodies=[]
    batch=[]
    relation=[]
    frequency=[]
    frame_dir=out/'diagnostics'
    frame_dir.mkdir(exist_ok=True)
    for arm,(table,rules) in books.items():
        lid=np.zeros((2,65536),np.int32)
        for t,(d,a,b) in enumerate(rules,256):
            if a>=0:lid[d,a*256+b]=t
        support=[np.flatnonzero(m) for m in lid]
        assert list(map(len,support))==list(QUOTA)
        top10=sorted((t for t in range(256,V) if t not in lock['forbidden']),
                  key=lambda t:(-frequencies[arm,t],t))[:10]
        rgb=np.stack([pack.unscan(x,32,32) for x in raw])
        orig=np.stack([med.residual(x,'med') for x in rgb]) if arm=='med_hv' else rgb
        source=np.swapaxes(orig.reshape(100,1024,3),1,2)
        perm=np.take_along_axis(source,shuffles,axis=2)
        assert np.array_equal(np.sort(source,axis=2),np.sort(perm,axis=2))
        moved=np.swapaxes(perm,1,2).reshape(orig.shape)
        for domain,samples in [('real',orig),('shuffled',moved)]:
            guard()
            scans=np.stack([pack.scan(x) for x in samples])
            grids={}
            for mode,axes_allowed in [('HV',(0,1)),('H',(0,)),('V',(1,))]:
                chosen=[r if r[0] in axes_allowed else FORBIDDEN for r in rules]
                g=rect.apply_rules(scans,chosen)
                grids[mode]=g
                lengths=[]
                for i,grid in enumerate(g):
                    seq=grid[grid>=0]
                    n=len(seq)
                    lengths.append(n)
                    contents=encode(arm,seq)
                    if domain=='real' and mode=='HV':
                        dest=out/'wire'/f'{i}.{arm}'
                        assert dest.read_bytes()==contents and n==int(targets[i,arm]['tokens'])
                    else:
                        dest=frame_dir/f'{i}.{arm}.{domain}.{mode}'
                        if dest.exists():assert dest.read_bytes()==contents
                        else:old.put(dest,contents)
                    label,img,tokens,anchors,coded=decode(dest.read_bytes(),books,lock['forbidden'])
                    assert label==arm and np.array_equal(coded,samples[i])
                    assert np.array_equal(tokens,seq) and np.array_equal(np.flatnonzero(grid>=0),anchors)
                    if domain=='real':assert np.array_equal(img,rgb[i])
                    elif arm=='med_hv':assert np.array_equal(med.residual(img,'med'),coded)
                    counts=Counter(map(int,seq[seq>=256]))
                    h=sum(z for t,z in counts.items() if table[t][0]==1)
                    v=sum(counts.values())-h
                    assert h+v==N-n and not ((mode=='H' and v) or (mode=='V' and h))
                    bodies.append(dict(i=i,role='fit' if i<80 else 'dev',arm=arm,domain=domain,mode=mode,
                        tokens=n,h=h,v=v,frame=len(contents),path=str(dest),wire_sha=sha(dest),coded=att.digest(coded)))
                for ix,pair in enumerate(pairs):
                    data=old.shape_rows(pair,'fit' if ix<40 else 'dev',ix,arm,
                         *(lengths[i] for i in pair),V)
                    batch.append(dict(**data,domain=domain,mode=mode,measured=domain=='real' and mode=='HV'))
            for i,img in enumerate(samples):
                role='fit' if i<80 else 'dev'
                grid=grids['HV'][i]
                g1=grids['H'][i]
                g2=grids['V'][i]
                for c in range(3):
                    vals=img[:,:,c].astype(np.int64)
                    hist=np.bincount(vals.ravel(),minlength=256)
                    for d in (0,1):
                        axis='HV'[d]
                        a,b=(vals[:-1,:],vals[1:,:]) if d else (vals[:,:-1],vals[:,1:])
                        joint=256*a+b
                        available=lid[d,joint]>0
                        l,h=support[d]//256,support[d]%256
                        expectation=992*int(np.sum(hist[l]*(hist[h]-(l==h))))/(1024*1023)
                        delta=np.abs(a-b)
                        chosen=grid[(coords[:,2]==c)&(grid>=256)]
                        count=Counter(int(t) for t in chosen if rules[t-256][0]==d)
                        single=(g2 if d else g1)
                        solo=int(np.count_nonzero((coords[:,2]==c)&(single>=256)))
                        codes,n=np.unique(joint,return_counts=True)
                        na=np.bincount(a.ravel())[codes//256]
                        nb=np.bincount(b.ravel())[codes%256]
                        empirical=float(np.sum(n*np.log2(n*992/(na*nb)))/992)
                        relation.append(dict(i=i,role=role,arm=arm,domain=domain,channel=c,axis=axis,edges=a.size,
                            equal=int((delta==0).sum()),distance=int(np.minimum(delta,256-delta).sum()),
                            candidates=int(available.sum()),null_expected=expectation,
                            selected=sum(count.values()),solo=solo,mutual_info_bits=empirical,
                            zeros=int((joint==0).sum()),selected_00=count[int(lid[d,0])],
                            zero_values=int(hist[0]),top10=sum(count[t] for t in top10),
                            rare=sum(z for t,z in count.items() if frequencies[arm,t]<=10)))
                uses=Counter(map(int,grid[grid>=256]))
                for t,z in uses.items():
                    frequency.append(dict(i=i,role=role,arm=arm,domain=domain,token=t,
                                          axis='HV'[rules[t-256][0]],fit=frequencies[arm,t],
                                          top10=int(t in top10),selected=z))
    write_rows(out/'direction.csv',bodies)
    write_rows(out/'direction_b2.csv',batch)
    write_rows(out/'neighbors.csv',relation)
    write_rows(out/'usage.csv',frequency)
    save(out/'direction.json',dict(real_frames=600,permuted_frames=600,failures=0,formal=False,
        files={k:sha(out/k) for k in ('direction.csv','direction_b2.csv','neighbors.csv','usage.csv','donors.npz')}))
    print('axes',len(bodies),len(batch),len(relation),len(frequency),flush=True)


PHASES['axes']=axes

def reader_for(table,blocked):
    # The 15 reserved columns never enter a categorical support, even at an empty 2x2.
    kinds=[-1 if t in blocked else draw.SHAPES.index(e[:2]) for t,e in enumerate(table)]
    assert kinds[:256]==[0]*256 and 3 not in kinds
    support={code:np.array([j for j,k in enumerate(kinds) if k>=0 and code&(1<<k)],dtype=np.int64)
             for code in (1,3,5,7)}
    assert [len(a) for a in support.values()]==[256,1040,481,1265]
    return SimpleNamespace(mode='rect',v=V,table=table,kinds=kinds,
              geom=draw.grid(32,32,3),support=support)


def legal_step(state,token):
    if not 0<=token<V or state.reader.kinds[token]<0:
        raise ValueError('reserved')
    if not state.available()&(1<<state.reader.kinds[token]):
        raise ValueError('boundary or overlap')
    state.place(token)


def empty_start(arm,reader,pattern):
    # Geometry fixtures use only the public canvas and a fixed rule. No target slot count.
    state=draw.Canvas(reader)
    trace=[]
    by_kind={k:np.flatnonzero(np.asarray(reader.kinds)==k) for k in range(3)}
    while state.cursor<N:
        j=len(trace)
        at=state.cursor
        code=state.available()&7
        k=(j%3) if pattern=='mix' else int(pattern)
        k=k if code&(1<<k) else 0
        token=int(by_kind[k][(37*j+11)%len(by_kind[k])])
        old_size=state.written
        legal_step(state,token)
        assert state.written==old_size+1+int(k>0) and state.cursor>at
        trace.append(dict(arm=arm,pattern=pattern,j=j,anchor=at,mask=code,allowed=len(reader.support[code]),
                     token=token,kind=k,written=state.written))
    values=state.stop()
    image=med.restore(values,'med') if arm=='med_hv' else values
    if arm=='med_hv':np.testing.assert_array_equal(med.residual(image,'med'),values)
    assert N//2<=len(trace)<=N and state.written==state.probes==N
    return trace,image,state


def grammar(out):
    lock,books=locked(out)
    blocked=lock['forbidden']
    errors={}
    def reject(case,op):
        try:op()
        except ValueError as e:errors[case]=str(e)
        else:raise AssertionError('did not reject '+case)
    def parse(frame):return decode(frame,books,blocked)
    # The DD01 file must reject a duplicated or disabled entry and changed direction budget.
    buf=(out/'med.dict').read_bytes()
    for name,index in [('short',-1),('reserved',8+4*(blocked[0]-256)),('direction',4104),('forward',9)]:
        b=bytearray(buf)
        if index<0:b.pop()
        elif name=='forward':b[index]=1
        else:b[index]^=1
        reject('DD01 '+name,lambda:dictionary(bytes(b),blocked))
    summary=[]
    steps=[]
    (out/'fixtures').mkdir(exist_ok=True)
    for arm,(table,_) in books.items():
        rdr=reader_for(table,blocked)
        for pattern in ('0','1','2','mix'):
            trace,img,state=empty_start(arm,rdr,pattern)
            ids=np.asarray([x['token'] for x in trace])
            data=encode(arm,ids)
            frame=out/'fixtures'/f'{arm}-{pattern}.bin'
            target=out/'fixtures'/f'{arm}-{pattern}.rgb8'
            for path,content in ((frame,data),(target,img.tobytes())):
                if path.exists():assert path.read_bytes()==content
                else:old.put(path,content)
            label,recovered,tokens,anchors,_=parse(frame.read_bytes())
            assert label==arm and np.array_equal(tokens,ids)
            assert np.array_equal(anchors,[x['anchor'] for x in trace])
            assert recovered.tobytes()==target.read_bytes()
            assert all(x['mask'] in rdr.support for x in trace)
            if pattern!='mix':assert all(x['kind']==int(pattern) for x in trace)
            reject(f'{arm} {pattern} after end',lambda:legal_step(state,0))
            reject(f'{arm} {pattern} truncated',lambda:parse(data[:-1]))
            reject(f'{arm} {pattern} tail',lambda:parse(data+b'x'))
            summary.append(dict(arm=arm,pattern=pattern,words=len(trace),labels=sum(x['allowed'] for x in trace),
                 h=sum(x['kind']==1 for x in trace),v=sum(x['kind']==2 for x in trace),
                 head_elements=len(trace)*V,frame_bytes=len(data),rgb=sha(target),frame=sha(frame),
                 written=state.written,mask_bytes=sum(x.nbytes for x in rdr.support.values()),
                 occupancy=len(state.filled),canvas=len(state.scan)))
            steps.extend(trace)
        c=draw.Canvas(rdr)
        reject(arm+' premature end',c.stop)
        for t in [*blocked,-1,V]:
            reject(f'{arm} blocked {t}',lambda:legal_step(c,t))
        assert c.written==0
        tH=next(t for t,k in enumerate(rdr.kinds) if k==1)
        tV=next(t for t,k in enumerate(rdr.kinds) if k==2)
        for case,seq in [('right',[0]*int(ADDR[0,31,0])+[tH]),('bottom',[0]*int(ADDR[31,0,0])+[tV]),
              ('overlap',[0,0,0,tV,0,0,tH]),('banned',[blocked[0]]),('incomplete',[0]),
              ('overflow',[tH]+[0]*(N-1))]:
            reject(arm+' frame '+case,lambda:parse(encode(arm,np.asarray(seq))))
            if case in ('right','bottom','overlap'):
                state=draw.Canvas(rdr)
                for t in seq[:-1]:legal_step(state,t)
                reject(arm+' mask '+case,lambda:legal_step(state,seq[-1]))
    write_rows(out/'fixtures.csv',summary)
    write_rows(out/'fixture_steps.csv',steps)
    save(out/'grammar.json',dict(tests=len(summary),reject=errors,source=sha(Path(draw.__file__)),
         full_canvas=True,trained=False,model_draws=0,target_inputs=0,
         support_sizes=[256,1040,481,1265],fixture=sha(out/'fixtures.csv'),trace=sha(out/'fixture_steps.csv')))
    print('fixed empty starts',len(summary),'legal steps',len(steps),'rejections',len(errors))


PHASES['grammar']=grammar

def edge_moments(counts, shapes, h, w):
    """Finite population null for eligible edge counts, including shared endpoints."""
    n=int(counts.sum())
    assert h*w==n and n>=4
    m=np.array([h*(w-1),(h-1)*w])
    # neighbors[d,r][a,b]: anchor value a at endpoint r can use a neighbor of value b.
    def allowed(matrix):
        return matrix@counts-np.diagonal(matrix).astype(np.int64)
    endpoints=[[matrix,matrix.T] for matrix in shapes]
    neighbors=[[allowed(mat) for mat in both] for both in endpoints]
    ordered=[int(counts@x[0]) for x in neighbors]
    n2=n*(n-1)
    n3=n2*(n-2)
    n4=n3*(n-3)
    exp=m*np.asarray(ordered)/n2
    cov=np.zeros((2,2))
    for d in range(2):
        for e in range(d,2):
            same=int(m[d]) if d==e else 0
            total=int(m[d]*m[e])
            # Two distinct edges with the same endpoints (same or reverse order)
            # are possible in the population, not in the right/down canvas graph.
            aligned=int(counts@allowed(shapes[d]&shapes[e]))
            reverse=int(counts@allowed(shapes[d]&shapes[e].T))
            four=ordered[d]*ordered[e]-aligned-reverse
            both=same*aligned/n2
            remaining=total-same
            for a,b in itertools.product(range(2),repeat=2):
                overlap=allowed(endpoints[d][a]&endpoints[e][b])
                triple=int(counts@(neighbors[d][a]*neighbors[e][b]-overlap))
                if d!=e:shared=(h-1)*(w-1)
                elif a==b:shared=0
                else:shared=(h*(w-2) if d==0 else w*(h-2))
                four-=triple
                both+=shared*triple/n3
                remaining-=shared
            assert four>=0 and remaining>=0
            both+=remaining*four/n4
            cov[d,e]=cov[e,d]=both-exp[d]*exp[e]
    assert np.linalg.eigvalsh(cov).min()>-1e-7
    return exp,cov


def exhaustive():
    # Permute six distinct addresses, including repeated values.
    results=[]
    for values in ((0,0,1,1,2,2),(2,2,2,2,2,2),(0,2,1,0,1,0)):
        assignments=np.asarray(list(itertools.permutations(values))).reshape(-1,2,3)
        for mode in ('all','none','asymmetric','identical','symmetric','one_axis'):
            a,b=np.indices((3,3))
            horizontal={'all':a>=0,'none':a<0,'asymmetric':a<b,'identical':a==b,
                        'symmetric':a+b==2,'one_axis':a<2}[mode]
            vertical={'all':a>=0,'none':a<0,'asymmetric':(a==1)|(b==0),'identical':a==b,
                      'symmetric':a!=b,'one_axis':a<0}[mode]
            x,y=horizontal[assignments[:,:,:-1],assignments[:,:,1:]],vertical[assignments[:,:-1],assignments[:,1:]]
            scores=np.stack((x.sum((1,2)),y.sum((1,2))))
            expected,cov=edge_moments(np.bincount(values,minlength=3),[horizontal,vertical],2,3)
            np.testing.assert_allclose(expected,scores.mean(1),atol=1e-11,rtol=0)
            np.testing.assert_allclose(cov,np.cov(scores,ddof=0),atol=1e-11,rtol=0)
            results.append(dict(grid=''.join(map(str,values)),mode=mode,permutations=720,
                          H=expected[0],V=expected[1],var_H=cov[0,0],var_V=cov[1,1],cov=cov[0,1]))
    return results


def moments(out):
    lock,books,_,_,_=bound(out)
    proof=read(out/'direction.json')
    assert all(sha(out/k)==h for k,h in proof['files'].items())
    tests=exhaustive()
    print('null checks',len(tests),'x720 arrangements',flush=True)
    reference={(int(x['i']),x['arm'],int(x['channel']),x['axis'],x['domain']):x
               for x in rows(out/'neighbors.csv')}
    records=[]
    for arm,(table,rules) in books.items():
        ok=np.zeros((2,256,256),bool)
        for d,a,b in rules:
            if a>=0:ok[d,a,b]=True
        assert ok.sum()==sum(QUOTA)
        for i in range(100):
            if i%10==0:guard()
            label,rgb,ids,anc,grid=decode((out/'wire'/f'{i}.{arm}').read_bytes(),books,lock['forbidden'])
            assert arm==label
            for c in range(3):
                cnt=np.bincount(grid[:,:,c].ravel(),minlength=256)
                expected,cov=edge_moments(cnt,ok,32,32)
                for axis in ('H','V','HV'):
                    real=[reference[i,arm,c,d,'real'] for d in axis]
                    null=[reference[i,arm,c,d,'shuffled'] for d in axis]
                    seen=sum(int(x['candidates']) for x in real)
                    once=sum(int(x['candidates']) for x in null)
                    obs=sum(float(x['null_expected']) for x in real)
                    expected_one=expected.sum() if axis=='HV' else expected['HV'.index(axis)]
                    assert abs(obs-expected_one)<1e-8
                    variance=cov.sum() if axis=='HV' else cov['HV'.index(axis),'HV'.index(axis)]
                    records.append(dict(i=i,role=real[0]['role'],arm=arm,channel=c,axis=axis,
                        edges=992*len(axis),observed=seen,shuffled=once,expectation=obs,
                        variance=max(0,variance),covariance=cov[0,1] if axis=='HV' else 0))
    write_rows(out/'exhaustive.csv',tests)
    write_rows(out/'moments.csv',records)
    for role,arm in itertools.product(['fit','dev'],books):
        cut=[x for x in records if x['role']==role and x['axis']=='HV' and x['arm']==arm]
        print(role,arm,'observed, permuted, expected, sd, hv_cov',
              *(sum(x[k] for x in cut) for k in ('observed','shuffled','expectation')),
              np.sqrt(sum(x['variance'] for x in cut)),sum(x['covariance'] for x in cut))


PHASES['moments']=moments

def prefix(out):
    lock,books,_,_,_=bound(out)
    verified(out)
    info={(int(t['i']),t['arm']):t for t in rows(out/'images.csv')}
    analysis=[]
    state_cost=[]
    # Compare actual matched pixels with and without a second direction.
    index={(int(t['i']),t['arm'],t['mode']):t for t in rows(out/'direction.csv') if t['domain']=='real'}
    for arm,(table,rules) in books.items():
        rdr=reader_for(table,lock['forbidden'])
        for i in range(100):
            if i%10==0:guard()
            sets={}
            for mode in ('HV','H','V'):
                row=index[i,arm,mode]
                frame=Path(row['path'])
                assert sha(frame)==row['wire_sha']
                label,img,ids,anc,coded=decode(frame.read_bytes(),books,lock['forbidden'])
                assert label==arm and att.digest(img)==info[i,arm]['rgb']
                selected=set()
                if mode=='HV':
                    state=draw.Canvas(rdr)
                    permitted=checks=steps=0
                    codes=Counter()
                for t,j in zip(map(int,ids),anc,strict=True):
                    if t>=256:
                        d=rules[t-256][0]
                        y,x,c=COORD[j]
                        neighbor=int(ADDR[y+d,x+1-d,c])
                        selected.add((j,neighbor,d))
                    if mode=='HV':
                        assert state.cursor==j
                        code=state.available()&7
                        codes[code]+=1
                        permitted+=len(rdr.support[code])
                        checks+=sum(int(bool(rdr.geom[j][axis])) for axis in (1,2))
                        legal_step(state,t)
                        steps+=1
                if mode=='HV':
                    assert state.written==N and state.probes==N
                    assert np.array_equal(state.stop(),coded)
                    state_cost.append(dict(i=i,role=row['role'],arm=arm,anchors=steps,shape_tests=2*steps,
                           neighbor_reads=checks,allowed_labels=permitted,dense_mask=steps*V,
                           only_literal=codes[1],plus_h=codes[3],plus_v=codes[5],both=codes[7],
                           anchor_visits=state.probes,occupied_writes=state.written,
                           inverse_med=int(arm=='med_hv'),reserved=len(lock['forbidden'])))
                assert len(selected)==N-len(ids)
                sets[mode]=selected
            combined=sets['HV']
            for k,mode in enumerate(('H','V')):
                old_set=sets[mode]
                old_slots={s for u,v,d in old_set for s in (u,v)}
                assert len(old_slots)==2*len(old_set)
                same=len(old_set&combined)
                new_axis=[(u,v) for u,v,d in combined if d!=k]
                conflict=Counter((u in old_slots)+(v in old_slots) for u,v in new_axis)
                retained_axis=len(combined)-len(new_axis)
                displacement=len(old_set)-retained_axis
                assert len(new_axis)-displacement==len(combined)-len(old_set)
                analysis.append(dict(i=i,role=row['role'],arm=arm,base=mode,single=len(old_set),
                      retained_axis=retained_axis,unchanged=same,rerouted=retained_axis-same,
                      displaced_net=displacement,added_orientation=len(new_axis),
                      free=conflict[0],one=conflict[1],two=conflict[2],net=len(combined)-len(old_set)))
    for row in state_cost:
        assert row['anchors']==int(info[row['i'],row['arm']]['tokens'])
    archived=rows(BASE/'prefix.csv')
    for z in archived:
        if z['arm']!='hvg':continue
        t=next(t for t in state_cost if t['arm']=='rgb_hv' and t['i']==int(z['i']))
        for k in ('anchors','shape_tests','neighbor_reads','allowed_labels','dense_mask'):
            assert t[k]==int(z[k])
    write_rows(out/'conflicts.csv',analysis)
    write_rows(out/'prefix.csv',state_cost)
    print('200 full legal prefix scans and 400 direction contrasts')
    for arm in books:
        use=[x for x in analysis if x['role']=='dev' and x['base']=='H' and x['arm']==arm]
        print(arm,{k:sum(x[k] for x in use) for k in list(use[0])[4:]})


PHASES['prefix']=prefix

def anchor(out):
    # Only consume the existing literal training inputs and allowed development RGB.
    prior=Path('tmp/2026-12-08-cifar-med-byte-flow/run-r01')
    meta=read(prior/'protocol.json')
    assert meta['classes']==256 and not meta['formal_data_read']
    path=prior/'inputs.npz'
    assert sha(path)==meta['sources'][str(path)]
    fitted,tables,base,scans,_=bound(out)
    assert meta['fit']==fitted['fit'] and meta['reference']==base['sources'][80:]
    audit=[]
    with np.load(path,allow_pickle=False) as x:
        assert x['raw_fit'].shape==x['med_fit'].shape==(80,N)
        raw,encoded,dev=x['raw_fit'],x['med_fit'],x['reference']
    for i in range(100):
        if i<80:
            scan=raw[i]
            rgb=pack.unscan(scan,32,32)
            target=encoded[i]
        else:
            rgb=dev[i-80]
            scan=pack.scan(rgb)
            target=pack.scan(med.residual(rgb,'med'))
        assert att.digest(rgb)==base['sources'][i] and np.array_equal(scan,scans[i])
        for arm in ('raw','med'):
            frame=(out/'wire'/f'{i}.{arm}').read_bytes()
            label,image,ids,_,_=decode(frame,tables,fitted['forbidden'])
            assert label==arm and np.array_equal(rgb,image)
            gold=target if arm=='med' else scan
            assert ids.dtype==gold.dtype==np.uint8 and ids.tobytes()==gold.tobytes()
            audit.append(dict(i=i,arm=arm,role='fit' if i<80 else 'dev',
                         provenance='frozen_80_inputs' if i<80 else 'locked_20_reference_transform',
                         rgb=att.digest(image),symbols=att.digest(gold),size=len(ids)))
    write_rows(out/'anchor.csv',audit)
    save(out/'anchor.json',dict(protocol=sha(prior/'protocol.json'),inputs=sha(path),table=sha(out/'anchor.csv'),
        frozen_rows=160,reference_checks=40,training=False,formal=False))
    print('literal anchors: 160 exact archived rows, 40 reference transforms')


PHASES['anchor']=anchor


def mechanism(out):
    jobs=verified(out)
    evidence=read(out/'direction.json')
    assert all(sha(out/k)==v for k,v in evidence['files'].items())
    body=rows(out/'direction.csv')
    assert all(sha(Path(x['path']))==x['wire_sha'] for x in body)
    near=rows(out/'neighbors.csv')
    mom=rows(out/'moments.csv')
    trials=rows(out/'direction_b2.csv')
    prefixes=rows(out/'prefix.csv')
    total=[]
    channel=[]
    contrasts=[]
    comp=[]
    dirs=[]
    for role,n in [('fit',40),('dev',10)]:
        ids=np.random.default_rng(131219).integers(n,size=(4096,n))
        series={}
        for arm in ('rgb_hv','med_hv'):
            geometry=[x for x in prefixes if x['role']==role and x['arm']==arm]
            dirs.append(dict(role=role,arm=arm,**{k:sum(int(x[k]) for x in geometry) for k in (
                    'anchors','shape_tests','neighbor_reads','allowed_labels','dense_mask','only_literal',
                    'plus_h','plus_v','both','anchor_visits','occupied_writes')}))
            for domain in ('real','shuffled'):
                z=[x for x in near if x['arm']==arm and x['role']==role and x['domain']==domain]
                for axis in ('H','V','HV'):
                    a=[x for x in trials if x['role']==role and x['arm']==arm and x['domain']==domain and x['mode']==axis]
                    assert len(a)==n
                    assert [x['name'] for x in a]==[x['name'] for x in jobs if x['role']==role and x['arm']==arm]
                    item=dict(role=role,arm=arm,domain=domain,axis=axis)
                    for k in ('active','pad','paid','total','head','peak'):
                        v=np.array([int(x[k]) for x in a])
                        series[arm,domain,axis,k]=v
                        item[k]=int(v.max() if k=='peak' else v.sum())
                    item['selected']=2*n*N-item['active']
                    frames=[x for x in body if x['role']==role and x['arm']==arm and x['domain']==domain and x['mode']==axis]
                    assert sum(int(x['tokens']) for x in frames)==item['active']
                    item['frames']=sum(int(x['frame']) for x in frames)
                    item['h']=sum(int(x['h']) for x in frames)
                    item['v']=sum(int(x['v']) for x in frames)
                    item['measured']=domain=='real' and axis=='HV'
                    total.append(item)
                    for c in ('0','1','2','all'):
                        cut=[x for x in z if (c=='all' or x['channel']==c) and x['axis'] in axis]
                        null=[x for x in mom if x['role']==role and x['arm']==arm and x['axis']==axis and
                                                 (c=='all' or x['channel']==c)]
                        def aggregate(k):return sum(int(x[k]) for x in cut)
                        ng=aggregate('edges')
                        record=dict(role=role,arm=arm,domain=domain,axis=axis,channel=c,edges=ng,
                            **{k:aggregate(k) for k in ('equal','candidates','selected','solo','zeros','selected_00','top10','rare')},
                            equal_rate=aggregate('equal')/ng,mean_distance=aggregate('distance')/ng,
                            mean_mi=float(np.mean([float(x['mutual_info_bits']) for x in cut])),
                            null_mean=sum(float(x['expectation']) for x in null),
                            null_sd=np.sqrt(sum(float(x['variance']) for x in null)))
                        assert abs(record['null_mean']-sum(float(x['null_expected']) for x in cut))<1e-6
                        if c=='all':
                            assert record['selected' if axis=='HV' else 'solo']==item['selected']
                        channel.append(record)
            for k in ('active','paid','total'):
                for baseline in ('H','V','shuffle'):
                    x=series[arm,'shuffled','HV',k] if baseline=='shuffle' else series[arm,'real',baseline,k]
                    y=series[arm,'real','HV',k]
                    d=x-y
                    lo,hi=np.quantile(d[ids].sum(1),[.025,.975])
                    contrasts.append(dict(role=role,arm=arm,base=baseline,metric=k,net=int(d.sum()),
                        lo=lo,hi=hi,better=int((d>0).sum()),ties=int((d==0).sum()),worse=int((d<0).sum())))
        for k in ('active','paid','total'):
            a,b=[series['rgb_hv',d,'HV',k]-series['med_hv',d,'HV',k] for d in ('real','shuffled')]
            low,high=np.quantile((a-b)[ids].sum(1),[.025,.975])
            comp.append(dict(role=role,metric=k,real=int(a.sum()),permuted=int(b.sum()),
                 difference=int((a-b).sum()),lo=low,hi=high))
    for filename,records in [('axis_cost',total),('mechanism',channel),('axis_contrasts',contrasts),
                             ('layout',comp),('prefix_totals',dirs)]:
        write_rows(out/(filename+'.csv'),records)
    for x in comp:print(x)


PHASES['mechanism']=mechanism

def shipping(out):
    from io import BytesIO
    from hashlib import sha256
    from math import comb
    import cifar10_med_domino_read as independent
    verified(out)
    rows_all=rows(out/'images.csv')
    side={'raw':b'','med':b'','rgb_hv':(PRIOR/'rect.dict').read_bytes(),
          'med_hv':(out/'med.dict').read_bytes()}
    folder=out/'packages'
    folder.mkdir(exist_ok=True)
    delivered=[]
    bad={}
    def rejected(name,data):
        try:list(independent.read_archive(BytesIO(data)))
        except ValueError as exc:bad[name]=str(exc)
        else:raise AssertionError(name)
    def check(dest,items):
        arm=items[0]['arm']
        frames=[(out/'wire'/(v['i']+'.'+arm)).read_bytes() for v in items]
        content=side[arm]+b''.join(frames)
        if dest.exists():assert dest.read_bytes()==content
        else:old.put(dest,content)
        expected=len(side[arm])+sum(int(x['byte_count']) for x in items)
        assert dest.stat().st_size==expected
        with dest.open('rb') as reader:
            for image,spec in zip(independent.read_archive(reader),items,strict=True):
                assert sha256(image).hexdigest()==spec['rgb'] and len(image)==N
        delivered.append(dict(role=items[0]['role'],arm=arm,first=items[0]['i'],images=len(items),
                      side=len(side[arm]),physical=expected,path=str(dest),sha=sha(dest)))
        return content
    for role in ('fit','dev'):
        for arm in TAGS:
            guard()
            items=[v for v in rows_all if v['arm']==arm and v['role']==role]
            assert len(items)==(80 if role=='fit' else 20)
            shared=check(folder/(role+'.'+arm+'.stream'),items)
            for item in items:
                check(folder/(item['i']+'.'+arm+'.single'),[item])
            key=role+' '+arm
            rejected(key+' tail',shared[:-1])
            rejected(key+' extra',shared+b'X')
            rejected(key+' no frame',side[arm])
            if side[arm]:
                rejected(key+' no book',shared[len(side[arm]):])
                k=4232+HEADER.size
                blocked=next(int(t['id']) for t in rows(out/'types.csv') if t['arm']==arm and t['kind']=='disabled')
                bad_id=struct.pack('<H',blocked|(int.from_bytes(shared[k:k+2],'little')&0xf800))
                rejected(key+' disabled',shared[:k]+bad_id+shared[k+2:])
            shorter=shared[:-int(items[-1]['byte_count'])]
            assert len(list(independent.read_archive(BytesIO(shorter))))==len(items)-1
    for t in rows(out/'summary.csv'):
        subset=[v for v in delivered if v['role']==t['role'] and v['arm']==t['arm']]
        assert int(t['shared'])==sum(x['physical'] for x in subset if x['images']>1)
        assert int(t['private'])==sum(x['physical'] for x in subset if x['images']==1)
    write_rows(out/'packages.csv',delivered)
    # Exact counts over the 2^20 subsets, with one dictionary per nonempty package.
    gains=[3086-int(v['byte_count']) for v in rows_all if v['arm']=='med_hv' and v['role']=='dev']
    assert len(gains)==20
    by_size=[Counter() for _ in range(21)]
    by_size[0][0]=1
    for j,gain in enumerate(gains):
        for count in range(j+1,0,-1):
            for total,n in by_size[count-1].items():
                by_size[count][total+gain]+=n
    amortization=[]
    for count,hist in enumerate(by_size[1:],1):
        n=comb(20,count)
        assert sum(hist.values())==n
        wins=sum(v for k,v in hist.items() if k>4232)
        amortization.append(dict(images=count,sets=n,wins=wins,ties=hist[4232],losses=n-wins-hist[4232],
              first_saved=sum(gains[:count])-4232,minimum_saved=min(hist)-4232,
              mean_saved=sum(k*v for k,v in hist.items())/n-4232,maximum_saved=max(hist)-4232))
    write_rows(out/'amortization.csv',amortization)
    save(out/'shipping.json',dict(reader=sha(Path(independent.__file__)),files=len(delivered),
        recovered=sum(t['images'] for t in delivered),rejections=bad,eof_between_frames='valid shorter file',
        bytes_table=sha(out/'packages.csv'),subsets=sha(out/'amortization.csv')))
    print('bundles',len(delivered),'rejections',len(bad),'first possible / positive mean / all positive',
         *[next(x['images'] for x in amortization if x[k]>0) for k in ('maximum_saved','mean_saved','minimum_saved')])


PHASES['shipping']=shipping

def support_tokens(out,arm,i,books,banned,valid):
    _,_,seq,anchors,_=decode((out/'wire'/f'{i}.{arm}').read_bytes(),books,banned)
    table=books[arm][0]
    owner=rect.ownership(seq,table,anchors)
    if arm=='med_hv':
        physical=owner
        proof=next(t['keep'] for t in rows(out/'masks.csv') if t['i']==str(i) and t['arm']==arm)
    else:
        masks=rows(BASE/'masks.csv')
        assert sha(BASE/'masks.csv')==read(BASE/'traces.json')['files']['masks.csv']
        maps={}
        for a in old.MODES:
            _,ids,at=old.restricted((BASE/'wire'/f'{i}.{a}').read_bytes(),table,a)
            maps[a]=rect.ownership(ids,table,at)
        physical=rect.components(maps)
        proof=masks[i]['mask']
    keep=np.random.default_rng([131217,i]).random(N)[physical]<.5
    assert att.digest(keep)==proof
    use=keep[np.asarray(anchors)]
    assert np.array_equal(use[owner],keep)
    noise=valid[np.random.default_rng([131217,i,V]).integers(len(valid),size=len(seq))]
    noisy=np.where(use,seq,noise).astype('<u2')
    assert not np.isin(noisy,banned).any() and not np.isin(seq,banned).any()
    return seq,noisy


def stress_batch(job,tensors,banned,out):
    import torch
    from torch.nn import functional as F
    guard()
    b=2
    length=int(job['L'])
    assert rect.psutil.virtual_memory().available>4*2**30+4*int(job['matrix_bytes'])+512*2**20+5*int(job['logit_bytes'])
    spec=att.paid(b,length,V,'global')
    arm=job['arm']
    pair=[int(job['left']),int(job['right'])]
    with patch.dict(att.ARMS,{arm:V},clear=True):
        x,y,active=att.inputs(tensors,pair,arm)
    model=att.Denoiser(V)
    before=[p._version for p in model.parameters()]
    forbidden=rect.torch.tensor(banned,dtype=torch.long)
    log=att.Ledger()
    log.track('parameters',list(model.parameters()))
    log.track('batch',[x,y,active,forbidden])
    with log:
        z=model(x,active,'global')
        z.index_fill_(-1,forbidden,float('-inf'))
        loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')/active.sum()
        log.phase='backward'
        loss.backward()
    assert before==[p._version for p in model.parameters()]
    assert int(active.sum())==int(job['active']) and len(log.mats)==21
    assert sum(x['flop'] for x in log.mats)==spec['total']==int(job['total'])
    assert torch.isfinite(loss) and torch.isneginf(z[:,:,forbidden]).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(not torch.count_nonzero(p.grad[forbidden]) for p in (
            model.head.weight,model.head.bias,model.embedding.weight))
    assert torch.count_nonzero(model.head.weight.grad)>0
    peak=max(log.peaks.values(),key=lambda t:t['bytes'])
    f=out/(job['name']+'-'+arm+'-support.json')
    save(f,dict(name=job['name'],arm=arm,pair=pair,spec=spec,mats=log.mats,peaks=log.peaks,
         events=log.history,disabled=banned,blocked_gradients_zero=True,loss=float(loss.detach()),
         weights_updated=False,free=log.memory_min,rss=log.rss_max))
    return dict(role=job['role'],arm=arm,batch=job['name'],L=length,valid=int(active.sum()),
        paid=spec['paid'],blocked_elements=len(banned)*spec['paid'],projection=spec['paid']*V,
        original=int(job['peak']),masked=peak['bytes'],extra=peak['bytes']-int(job['peak']),
        peak_event=peak['op'],total=spec['total'],proof=sha(f))


def support(out):
    jobs=verified(out)
    lock,books,_,_,_=bound(out)
    forbidden=lock['forbidden']
    valid=np.setdiff1d(np.arange(V),forbidden)
    assert len(valid)==1265
    detail=[]
    thresholds=[]
    tensors={}
    for role,n in [('fit',40),('dev',10)]:
        sub=[x for x in jobs if x['role']==role]
        for arm in books:
            gc.collect()
            job=max((x for x in sub if x['arm']==arm),key=lambda x:int(x['peak']))
            for i in map(int,(job['left'],job['right'])):
                tensors[arm+str(i)],tensors[arm+'_input'+str(i)]=support_tokens(out,arm,i,books,forbidden,valid)
            res=stress_batch(job,tensors,forbidden,out)
            print(res,flush=True)
            detail.append(res)
        summary=rows(out/'summary.csv')
        for anchor in ('med','rgb_hv'):
            ref=next(x for x in summary if x['role']==role and x['arm']==anchor)
            permitted=int(ref['total'])*95//100
            ceiling=int(ref['peak'])
            # Analytic upper L for constant padding on the original unmasked shape contract.
            fitted=[att.paid(2,L,V,'global') for L in range(N//2,N+1)]
            maxcost=max(x['L'] for x in fitted if n*x['total']<=permitted)
            maxpeak=max(x['L'] for x in fitted if rect.peak(x)<=ceiling)
            chosen=min(maxcost,maxpeak)
            at=att.paid(2,chosen,V,'global')
            after=att.paid(2,chosen+1,V,'global')
            assert n*at['total']<=permitted and rect.peak(at)<=ceiling
            assert n*after['total']>permitted or rect.peak(after)>ceiling
            thresholds.append(dict(role=role,base=anchor,max_flop_L=maxcost,max_peak_L=maxpeak,max_L=chosen,
                 base_flop=ref['total'],base_peak=ceiling,at_flop=n*at['total'],at_peak=rect.peak(at),
                 next_flop=n*after['total'],next_peak=rect.peak(after),
                 literal_flop=n*fitted[-1]['total'],literal_peak=rect.peak(fitted[-1])))
    archive(out/'support.npz',tensors)
    write_rows(out/'support.csv',detail)
    write_rows(out/'ceiling.csv',thresholds)


PHASES['support']=support

def replay(out):
    lock,books=locked(out)
    fit=np.stack([rect.source(i,lock['fit']) for i in range(80)])
    assert sha(PRIOR/'rules.csv')==read(PRIOR/'lock.json')['rules']
    events=[]
    # Fixed-choice direct recount; no new vocabulary or changed quota.
    for arm,(table,rules) in books.items():
        path=out/'rules.csv' if arm=='med_hv' else PRIOR/'rules.csv'
        entries={int(x['token']):x for x in rows(path)}
        x=fit if arm=='rgb_hv' else np.stack([pack.scan(med.residual(pack.unscan(y,32,32),'med')) for y in fit])
        expected=rect.apply_rules(x,rules)
        symbols=x.ravel().astype(np.int32)
        at=rect.neighbors(80)
        d,a=np.where(at>=0)
        b=at[d,a]
        code=(d*65536+256*symbols[a]+symbols[b]).astype(np.int32)
        sites=np.ones(len(symbols),bool)
        quota=list(QUOTA)
        grid=symbols.copy()
        for t,(orientation,u,v) in enumerate(rules,256):
            if u<0:continue
            if t%64==0:guard()
            possible=sites[a]&sites[b]
            hits=np.bincount(code[possible],minlength=131072).reshape(2,65536)
            eligible=hits.copy()
            for direction in (0,1):
                if not quota[direction]:eligible[direction]=0
            k=65536*orientation+256*u+v
            freq=int(eligible.ravel()[k])
            assert int(np.argmax(eligible))==k and freq==int(entries[t]['adjacent']) and freq>=2
            assert (orientation,u,v)==tuple(int(entries[t][field]) for field in ('direction','left','right'))
            selected=0
            for j in np.flatnonzero(possible&(code==k)):
                p,q=a[j],b[j]
                if sites[p] and sites[q]:
                    sites[p]=sites[q]=False
                    grid[p],grid[q]=t,-1
                    selected+=1
            assert selected==int(entries[t]['saved'])
            quota[orientation]-=1
            events.append(dict(arm=arm,token=t,axis='HV'[orientation],H_left=quota[0],V_left=quota[1],
                 best_h=int(hits[0].max()),best_v=int(hits[1].max()),frequency=freq,
                 ties=int((eligible==freq).sum()),used=selected,restricted=int(hits.max()>freq),
                 best_unrestricted_axis='HV'[int(hits.argmax())//65536]))
        assert quota==[0,0]
        np.testing.assert_array_equal(grid.reshape(80,N),expected)
        ours=[r for r in events if r['arm']==arm]
        print(arm,'priority verified',len(ours),'strictly limited',sum(x['restricted'] for x in ours),
              'ties',sum(x['ties']>1 for x in ours),'last H,V',[max(x['token'] for x in ours if x['axis']==k) for k in 'HV'])
    write_rows(out/'priority.csv',events)


PHASES['replay']=replay

def finish(out):
    jobs=verified(out)
    gate=read(out/'gate.json')
    assert gate['source']==sha(out/'probe.json') and all(sha(out/k)==v for k,v in gate['check'].items())
    assert read(out/'anchor.json')['frozen_rows']==160
    assert read(out/'shipping.json')['recovered']==800
    assert read(out/'grammar.json')['tests']==8
    summary={(d['role'],d['arm']):d for d in rows(out/'summary.csv')}
    masked={(d['role'],d['arm']):d for d in rows(out/'support.csv')}
    proof=[]
    for role in ['fit','dev']:
        candidate=summary[role,'med_hv']
        for base in ('med','rgb_hv'):
            ref=summary[role,base]
            candidate_peak=int(masked[role,'med_hv']['masked'])
            other_peak=int(ref['peak'] if base=='med' else masked[role,base]['masked'])
            js={x['name']:x for x in jobs if x['role']==role and x['arm']==base}
            js2={x['name']:x for x in jobs if x['role']==role and x['arm']=='med_hv'}
            relative={k:1-int(js2[k]['total'])/int(t['total']) for k,t in js.items()}
            worst=min(relative,key=relative.get)
            p=dict(role=role,base=base,net=int(ref['total'])-int(candidate['total']),
                 fraction=1-int(candidate['total'])/int(ref['total']),
                 min_batch=worst,min_saving=relative[worst],screen_pass=candidate_peak<=other_peak,
                 actual_peak_with_columns_blocked=candidate_peak,control_peak=other_peak,
                 min_frame_saved=min(int(x['byte_count'])-int(y['byte_count'])
                                     for x,y in zip([t for t in rows(out/'images.csv') if t['role']==role and t['arm']==base],
                                                    [t for t in rows(out/'images.csv') if t['role']==role and t['arm']=='med_hv'],strict=True)))
            proof.append(p)
    result=gate['passed_cost'] and all(p['screen_pass'] for p in proof)
    save(out/'decision.json',dict(eligible_for_future_check=result,measured=proof,training=False,
          formal=False,generated_images=0,gate=sha(out/'gate.json'),support=sha(out/'support.csv'),
          evidence={k:sha(out/k) for k in ('priority.csv','summary.csv','interaction.csv','positions.csv',
               'mechanism.csv','moments.csv','prefix.csv','axis_cost.csv','packages.csv','usage.csv','ceiling.csv')}))
    print(proof,'eligible',result)


PHASES['finish']=finish
if __name__=='__main__':main()
