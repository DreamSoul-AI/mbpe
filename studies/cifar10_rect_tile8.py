"""CPU-only 16 independently terminating 8x8 RGB tiles, with a compact active batch."""
from pathlib import Path
from time import perf_counter_ns as clock
import hashlib
import json
import numpy as np
import torch
import torch.nn.functional as F

import cifar10_rect_draw as old
from cifar10_rect_draw import codec, net, guard, read, save, setup, sha, rows, write_rows

DRAW=Path('tmp/2026-12-13-cifar-rect-draw/run-r01')
PRIOR=old.PRIOR
V,S,Q=1280,192,16
ZONE=np.arange(Q).reshape(4,4).repeat(8,0).repeat(8,1)
LOC=codec.pack.scan(ZONE[:,:,None].repeat(3,2))
ORDER=np.argsort(LOC,kind='stable').reshape(Q,S)
GEOM=old.grid(8,8,3)
PHASES={}


def frame(tokens):
    return codec.HEADER.pack(b'T8R1',32,32,8,11,len(tokens))+codec.pack.pack(tokens)


def image(buf):
    # Each 192 byte group uses the original local 2x2 block order.
    return np.frombuffer(buf,np.uint8).reshape(4,4,4,4,2,2,3).transpose(
        0,2,4,1,3,5,6).reshape(32,32,3)


class Zone:
    def __init__(self):
        self.at=0
        self.used=bytearray(S)
        self.data=bytearray(S)

    def mask(self):
        if self.at>=S:
            raise ValueError('finished')
        return old.legal(GEOM[self.at],self.used)

    def write(self,t,table,kinds):
        if self.at>=S or not 0<=t<V:
            raise ValueError('invalid ID or finished')
        cells=GEOM[self.at][kinds[t]]
        if not cells:
            raise ValueError('tile boundary')
        if any(self.used[j] for j in cells):
            raise ValueError('overlap')
        for j,b in zip(cells,table[t][2],strict=True):
            self.used[j]=1
            self.data[j]=b
        while self.at<S and self.used[self.at]:
            self.at+=1


def decode(buf,table,kinds):
    if len(buf)<14:
        raise ValueError('short header')
    *form,n=codec.HEADER.unpack_from(buf)
    if form!=[b'T8R1',32,32,8,11] or not 768<=n<=3072:
        raise ValueError('frame metadata')
    ids=codec.pack.unpack(buf[14:],n).tolist()
    p=0
    payload=bytearray()
    count=[]
    for _ in range(Q):
        z=Zone()
        start=p
        while z.at<S:
            if p==n:
                raise ValueError('premature end')
            z.write(ids[p],table,kinds)
            p+=1
        payload.extend(z.data)
        count.append(p-start)
    if p!=n:
        raise ValueError('unused suffix')
    return image(payload),count


def bad(table,kinds):
    h,v=kinds.index(1),kinds.index(2)
    raw=[1]*3072
    cases={'right':frame([0]*int(codec.ADDR[0,7,0])+[h]+[0]*900),
           'bottom':frame([0]*int(codec.pack.offset_inverse(np.arange(S),8,8)[7,0,0])+[v]+[0]*900),
           'overlap':frame([0]*3+[v,0,0,h]+[0]*900),'premature':frame(raw[:-1]),
           'extra':frame([h]+raw[:-1]),'unknown':frame([V]+raw[:-1]),
           'cut':frame(raw)[:-1],'wrong':codec.frame(raw,'rect')}
    errors={}
    for k,buf in cases.items():
        try:
            decode(buf,table,kinds)
        except ValueError as e:
            errors[k]=str(e)
        else:
            raise AssertionError(k)
    assert errors['right']==errors['bottom']=='tile boundary' and errors['overlap']=='overlap'
    for kind,n in enumerate((192,96,96,48)):
        tok=kinds.index(kind)
        _,lens=decode(frame([tok]*(n*Q)),table,kinds)
        assert lens==[n]*Q
    z=Zone()
    for _ in range(S):
        z.write(7,table,kinds)
    for k,fn in [('read_full',z.mask),('write_full',lambda:z.write(7,table,kinds))]:
        try:
            fn()
        except ValueError as e:
            errors[k]=str(e)
        else:
            raise AssertionError(k)
    return errors


def retokenize(scan,rules):
    # Same rule order and tie-break as the original implementation. No cross-tile edge.
    idx=scan.astype(np.int32).ravel()
    end=codec.neighbors(len(scan))
    region=np.tile(LOC,len(scan))
    end[:, :]=np.where(region[end]==region[None,:],end,-1)
    for t,(axis,left,right) in enumerate(rules,256):
        a=np.flatnonzero(idx==left)
        b=end[axis,a]
        ok=(b>=0)&(idx[b]==right)
        for u,v in zip(a[ok],b[ok],strict=True):
            if idx[u]==left and idx[v]==right:
                idx[u],idx[v]=t,-1
    return idx.reshape(-1,3072)


def shape_rows(lengths,role,source):
    shaped=[]
    for j in rows(PRIOR/'shapes.csv'):
        if j['role']!=role or j['arm']!='raw':
            continue
        i,k=int(j['left']),int(j['right'])
        a,b=lengths[i],lengths[k]
        for policy,l in [('concat',max(sum(a),sum(b))),('fixed_lanes',16*max(max(a),max(b)))]:
            cost=net.paid(2,l,V,'global')
            shaped.append(dict(source=source,role=role,pair=j['name'],i=i,j=k,policy=policy,
                         left=sum(a),right=sum(b),max_zone=max(max(a),max(b)),
                         pad=2*l-sum(a)-sum(b),peak=codec.peak(cost),**cost))
    return shaped


def summary(items):
    groups={}
    for policy in ('concat','fixed_lanes'):
        group=[j for j in items if j['policy']==policy]
        groups[policy]={k:sum(j[k] for j in group) for k in ('paid','total','pad','head')}
        groups[policy].update(peak=max(j['peak'] for j in group),longest=max(j['L'] for j in group))
    return groups


def compare(g,ref):
    peak=ref.get('peak_formula',ref.get('peak'))
    return dict(saved=1-g['total']/ref['total'],peak_saved=1-g['peak']/peak,
                ok=g['total']*100<=ref['total']*95 and g['peak']<=peak)


def prepare(out):
    oldinfo=read(DRAW/'lock.json')
    assert not oldinfo['formal'] and oldinfo['panel']==list(old.PANEL)
    assert sha(PRIOR/'images.csv')==read(PRIOR/'wire.json')['images']
    assert sha(DRAW/'weights.npz')==oldinfo['weights']
    for a in ('rect','linear'):
        assert sha(DRAW/(a+'.dict'))==oldinfo['side'][a]
    table,rules=codec.dictionary(DRAW/'rect.dict','rect')
    kinds=[old.SHAPES.index(t[:2]) for t in table]
    cases=bad(table,kinds)
    images=rows(PRIOR/'images.csv')
    ids=[x['rgb'] for x in images]
    assert len(ids)==len(set(ids))==100
    records=[]
    shapes=[]
    lengths={}
    directory=out/'real'
    directory.mkdir()
    start=clock()
    costs={}
    for role,indices in [('fit',range(80)),('dev',range(80,100))]:
        guard()
        original=np.stack([codec.source(i,ids) for i in indices])
        merged=retokenize(original,rules)
        for i,scan,grid in zip(indices,original,merged,strict=True):
            a=images[i]
            assert a['role']==role and int(a['i'])==i
            regions=grid[ORDER]
            lens=(regions>=0).sum(1).tolist()
            tokens=regions[regions>=0].tolist()
            path=directory/f'{i}.t8'
            path.write_bytes(frame(tokens))
            actual,size=decode(path.read_bytes(),table,kinds)
            assert size==lens and net.digest(actual)==ids[i]
            assert np.array_equal(codec.pack.scan(actual),scan)
            oldframe=PRIOR/f'wire/{i}.rect'
            assert sha(oldframe)==a['rect_sha']
            _,prev,anchors=codec.decode(oldframe.read_bytes(),'rect',table)
            cuts=0
            for t,p in zip(prev,anchors,strict=True):
                y,x,c=codec.COORD[p]
                h,w,_=table[t]
                cuts+=int(y//8!=(y+h-1)//8 or x//8!=(x+w-1)//8)
            lengths[i]=lens
            records.append(dict(i=i,role=role,rgb=ids[i],prior=len(prev),linear=int(a['linear']),
                 crossed=cuts,n=len(tokens),delta=len(tokens)-len(prev),longest=max(lens),
                 lanes_pad=Q*max(lens)-len(tokens),wire=path.stat().st_size,sha=sha(path),
                 **{f'q{k}':n for k,n in enumerate(lens)}))
        batch=shape_rows(lengths,role,'real')
        shapes.extend(batch)
        costs[role]=summary(batch)
    write_rows(out/'real.csv',records)
    write_rows(out/'real-b2.csv',shapes)
    base=read(PRIOR/'report.json')['roles']['dev']
    checks={a:compare(costs['dev']['concat'],base[a]) for a in ('raw','linear','rect')}
    proof=dict(protocol=sha(out.parent/'protocol.md'),head=oldinfo['weights'],side=oldinfo['side'],
               old=sha(DRAW/'report.json'),keys=sha(PRIOR/'images.csv'),images=sha(out/'real.csv'),
               costs=costs,comparison=checks,cases=cases,success=100,failed=0,
               elapsed_ns=clock()-start,passed=checks['raw']['ok'] and checks['linear']['ok'])
    save(out/'real.json',proof)
    print('real',costs,checks,cases)





def sources(i):
    if i not in old.PANEL:
        raise ValueError('panel')
    return [(np.random.default_rng([131222,i,0,q]),np.random.default_rng([131222,i,1,q]))
            for q in range(Q)]


def masks_for(reader):
    valid=np.zeros((16,V),bool)
    for code,idx in reader.masks.items():
        valid[code,idx]=True
    return valid


def vector_draw(scores,valid,u):
    """One inverse CDF per active zone. Gaps in the ID support have zero weight."""
    if not np.isfinite(scores).all() or not ((u>=0)&(u<1)).all() or not valid.any(1).all():
        raise ValueError('bad input')
    high=np.max(scores,axis=1,where=valid,initial=-np.inf)
    prob=np.exp(np.where(valid,scores-high[:,None],-np.inf))
    cdf=prob.cumsum(1)
    if (cdf[:,0]==0).any() or ((cdf[:,1:]==cdf[:,:-1])&valid[:,1:]).any():
        raise ValueError('lost positive support')
    total=cdf[:,-1]
    ids=(cdf<=(u*total)[:,None]).sum(1)
    if (ids>=V).any():
        raise ValueError('upper endpoint')
    j=np.arange(len(ids))
    if not valid[j,ids].all():
        raise ValueError('invalid token')
    return ids,np.where(ids==0,0.,cdf[j,ids-1]/total),cdf[j,ids]/total,total,high


def batch_checks(reader,valid):
    sample=np.zeros((8,V))
    masks=valid[1::2]
    u=np.array([0,0.25,0.5,0.75,0.99,0.001,0.27,np.nextafter(1.,0.)])
    token,lo,hi,_,_=vector_draw(sample,masks,u)
    for j,ok in enumerate(masks):
        assert old.draw(sample[j],np.flatnonzero(ok),u[j])[:3]==(token[j],lo[j],hi[j])
    bad={}
    for k,x,m,d in [('empty',sample,np.zeros_like(masks),u),('bounds',sample,masks,np.ones(8)),
                    ('nonfinite',sample+np.inf,masks,u),('underflow',sample-1000*(np.arange(V)>0),masks,u)]:
        try:
            vector_draw(x,m,d)
        except ValueError as exc:
            bad[k]=str(exc)
        else:
            raise AssertionError(k)
    return bad


def fingerprint(gens):
    return hashlib.sha256(json.dumps([rng.bit_generator.state for rng in gens],sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def request(reader,valid,i,batch):
    start=clock()
    gens=sources(i)
    zones=[Zone() for _ in range(Q)]
    trace=[[] for _ in zones]
    batches=[]
    time=[0]*6
    live=list(range(Q))
    while live:
        t0=clock()
        group=live if batch else live[:1]
        codes=[zones[q].mask() for q in group]
        if batch:
            allowed=valid[codes]
        else:
            allowed=reader.masks[codes[0]]
        t1=clock()
        if batch:
            h=np.stack([gens[q][0].standard_normal(24,dtype=np.float32) for q in group])
            scores=F.linear(torch.from_numpy(h),reader.w,reader.b).numpy()+reader.prior
        else:
            scores=old.classify(reader,gens[group[0]][0])
        t2=clock()
        if batch:
            u=np.array([gens[q][1].random() for q in group])
        else:
            u=gens[group[0]][1].random()
        t3=clock()
        if batch:
            tokens,lo,hi,total,high=vector_draw(scores,allowed,u)
            ts=tokens.tolist()
        else:
            token,lo,hi,total,high=old.draw(scores,allowed,u)
            ts=[token]
        t4=clock()
        where=[zones[q].at for q in group]
        for q,t in zip(group,ts,strict=True):
            zones[q].write(t,reader.table,reader.kinds)
        if batch:
            live=[q for q in group if zones[q].at<S]
        elif zones[group[0]].at==S:
            live.pop(0)
        t5=clock()
        if batch:
            full=scores.max(1)
            masses=total*np.exp(high-full)/np.exp(scores-full[:,None]).sum(1)
            for j,q in enumerate(group):
                trace[q].append((ts[j],where[j],u[j],codes[j],lo[j],hi[j],masses[j]))
        else:
            full=scores.max()
            mass=float(total*np.exp(high-full)/np.exp(scores-full).sum())
            trace[group[0]].append((token,where[0],u,codes[0],lo,hi,mass))
        batches.append(len(group))
        time[0]+=t1-t0
        time[1]+=t2-t1
        time[2]+=t3-t2
        time[3]+=t4-t3
        time[4]+=t5-t4
        time[5]+=clock()-t5
    pixels=image(b''.join(z.data for z in zones))
    t=clock()
    buf=frame([x[0] for seq in trace for x in seq])
    tp=clock()
    rgb,lens=decode(buf,reader.table,reader.kinds)
    end=clock()
    assert all(all(z.used) and z.at==S for z in zones)
    assert lens==list(map(len,trace)) and np.array_equal(rgb,pixels)
    assert batches==([sum(k>p for k in lens) for p in range(max(lens))] if batch else [1]*sum(lens))
    times=dict(zip(('mask_ns','noise_and_head_ns','uniform_ns','cdf_ns','write_ns','audit_ns'),time))
    times.update(pack_ns=tp-t,read_ns=end-tp,other_ns=t-start-sum(time),request_ns=end-start)
    fields=('token','anchor','u','mask','lo','hi','mass')
    values=zip(*(x for seq in trace for x in seq),strict=True)
    data={k:np.array(col,dtype=d) for k,col,d in zip(fields,values,('u2','u1','f8','u1','f8','f8','f8'),strict=True)}
    data.update(lens=np.array(lens,'u1'),calls=np.array(batches,'u1'),rng=np.array(list(map(fingerprint,gens))))
    assert ((data['lo']<=data['u'])&(data['u']<data['hi'])).all()
    return buf,pixels,data,times


def compare_trace(s,b):
    errors={}
    for k in ('lens','rng','token','anchor','mask','u','lo','hi','mass'):
        if k in ('lo','hi','mass'):
            errors[k]=float(np.abs(s[k]-b[k]).max())
            assert errors[k]<=2e-6
        else:
            np.testing.assert_array_equal(s[k],b[k],strict=True)
    return errors


def checked(out):
    proof=read(out/'real.json')
    assert proof['passed'] and proof['protocol']==sha(out.parent/'protocol.md')
    assert proof['head']==sha(DRAW/'weights.npz')
    for arm,h in proof['side'].items():
        assert h==sha(DRAW/(arm+'.dict'))
    assert sha(DRAW/'report.json')==proof['old']
    assert sha(DRAW/'requests.csv')==read(DRAW/'report.json')['requests']
    return proof


def generate(out):
    proof=checked(out)
    clockrefs={int(row['i']):row for row in rows(DRAW/'requests.csv') if row['arm']=='linear'}
    for folder in ('wire','rgb','steps'):
        (out/folder).mkdir()
    allowed,access=old.guard_files(DRAW)
    t=clock()
    readers=old.fixed(DRAW)
    model=readers['rect']
    valid=masks_for(model)
    load=clock()-t
    tests=batch_checks(model,valid)
    for r in (readers['linear'],model):
        old.classify(r,np.random.default_rng([131222,99,8]))
    F.linear(torch.zeros(16,24),model.w,model.b)
    records=[]
    delta=[]
    for k,i in enumerate(old.PANEL):
        pair={}
        for j in range(3):
            guard()
            name=('linear','serial','batch')[(k+j)%3]
            try:
                if name=='linear':
                    buf,rgb,trace,times,_=old.request(readers[name],i)
                    assert net.digest(rgb)==clockrefs[i]['rgb']
                    assert hashlib.sha256(buf).hexdigest()==clockrefs[i]['frame_sha']
                else:
                    buf,rgb,trace,times=request(model,valid,i,name=='batch')
                    pair[name]=(buf,rgb,trace)
                tag=f'{i}.{name}'
                paths=[out/'wire'/tag,out/'rgb'/(tag+'.rgb'),out/'steps'/(tag+'.npz')]
                paths[0].write_bytes(buf)
                paths[1].write_bytes(rgb.tobytes())
                allowed.update(p.resolve() for p in paths)
                net.archive(paths[2],trace)
                n=len(trace['token'])
                calls=trace.get('calls',np.ones(n,'u1'))
                assert int(calls.sum())==n and times['request_ns']==sum(v for key,v in times.items() if key!='request_ns')
                records.append(dict(i=i,arm=name,order=j,n=n,calls=len(calls),max_live=int(calls.max()),
                     full_lane_pad=Q*len(calls)-n if name=='batch' else 0,head_cells=n*V,flop=n*V*48,
                     bytes=len(buf),frame=sha(paths[0]),rgb=sha(paths[1]),trace=sha(paths[2]),**times))
                allowed.difference_update(p.resolve() for p in paths)
            except Exception as exc:
                save(out/'failure.json',dict(i=i,arm=name,done=len(records),denominator=60,error=repr(exc)))
                raise
        x,y=pair['serial'],pair['batch']
        errors=compare_trace(x[2],y[2])
        assert x[0]==y[0] and np.array_equal(x[1],y[1])
        delta.append(dict(i=i,**errors))
        print(i,[(a['arm'],a['n'],a['request_ns']) for a in records[-3:]],errors)
    write_rows(out/'requests.csv',records)
    write_rows(out/'errors.csv',delta)
    allowed.update((out/k).resolve() for k in ('requests.csv','errors.csv'))
    save(out/'generated.json',dict(requests=sha(out/'requests.csv'),errors=sha(out/'errors.csv'),
           files=sorted(access),loaded_ns=load,geometry=old.objects_size(GEOM),mask_bytes=valid.nbytes,
           sampled=60,failures=0,controls=tests,trained=False))


def collect(out):
    info=checked(out)
    assert info['images']==sha(out/'real.csv')
    req=rows(out/'requests.csv')
    oldproof={int(x['i']):x for x in rows(DRAW/'requests.csv') if x['arm']=='linear'}
    assert len(req)==60 and len(rows(out/'errors.csv'))==20
    model=old.fixed(DRAW)
    reader=model['rect']
    valid=masks_for(reader)
    tests=batch_checks(reader,valid)
    complete=0
    for j,x in enumerate(rows(out/'real.csv')):
        path=out/f'real/{j}.t8'
        assert sha(path)==x['sha'] and int(x['i'])==j
        rgb,counts=decode(path.read_bytes(),reader.table,reader.kinds)
        assert net.digest(rgb)==x['rgb'] and counts==[int(x[f'q{q}']) for q in range(Q)]
        complete+=1
    assert complete==100
    cases=[]
    for k,i in enumerate(old.PANEL):
        guard()
        trio=req[k*3:(k+1)*3]
        fixed={}
        for j,x in enumerate(trio):
            arm=x['arm']
            assert int(x['i'])==i and int(x['order'])==j and arm==('linear','serial','batch')[(k+j)%3]
            assert int(x['request_ns'])==sum(int(v) for key,v in x.items() if key.endswith('_ns') and key!='request_ns')
            tag=f'{i}.{arm}'
            framepath=out/'wire'/tag
            pixels=out/'rgb'/(tag+'.rgb')
            log=out/'steps'/(tag+'.npz')
            assert sha(framepath)==x['frame'] and sha(pixels)==x['rgb'] and sha(log)==x['trace']
            data=framepath.read_bytes()
            with np.load(log) as z:
                a=dict(z)
            n=len(a['token'])
            assert n==int(x['n']) and int(x['flop'])==n*48*V and len(data)==int(x['bytes'])
            if arm=='linear':
                assert x['rgb']==oldproof[i]['rgb'] and x['frame']==oldproof[i]['frame_sha']
                assert old.to_pixels(data,model[arm]).tobytes()==pixels.read_bytes()
            else:
                rgb,counts=decode(data,reader.table,reader.kinds)
                assert counts==a['lens'].tolist() and rgb.tobytes()==pixels.read_bytes()
                assert frame(a['token'])==data
                assert a['calls'].tolist()==([sum(v>r for v in counts) for r in range(max(counts))]
                                            if arm=='batch' else [1]*n)
                assert int(a['calls'].sum())==n and len(a['calls'])==int(x['calls'])
                fixed[arm]=a
        e=compare_trace(fixed['serial'],fixed['batch'])
        assert all(float(rows(out/'errors.csv')[k][key])==v for key,v in e.items())
        cases.append(e)
    save(out/'validated.json',dict(requests=sha(out/'requests.csv'),errors=sha(out/'errors.csv'),
           real=complete,checked=len(req),controls=tests,geometry_bytes=old.objects_size(GEOM),
           mask_bytes=valid.nbytes,max_abs={key:max(c[key] for c in cases) for key in cases[0]},
           main_summary_exists=(out/'generated.json').exists(),main_clock_repeated=False))
    print('verified frames',complete,len(req),tests)


def challenge(out):
    checked(out)
    ids=[v['rgb'] for v in rows(PRIOR/'images.csv')]
    fixtures=[]
    for i in old.PANEL:
        a=codec.pack.unscan(codec.source(i,ids),32,32)
        with np.load(out/f'steps/{i}.batch.npz') as z:
            data=dict(z)
        fixtures.append((i,a,data,(out/f'wire/{i}.batch').read_bytes(),(out/f'rgb/{i}.batch.rgb').read_bytes()))
    # No image or stream may be opened after this point in the replay.
    allowed,access=old.guard_files(DRAW)
    model=old.fixed(DRAW)['rect']
    valid=masks_for(model)
    allowed.clear()
    res=[]
    for i,a,original,wire,pix in fixtures:
        guard()
        b=255-a
        assert (a!=b).all() and old.public(i,a)==old.public(i,b)
        idx,shape=old.public(i,b)
        assert shape==(32,32,3)
        rec,rgb,trace,_=request(model,valid,idx,True)
        assert rec==wire and rgb.tobytes()==pix
        assert original.keys()==trace.keys() and all(np.array_equal(original[k],trace[k]) for k in trace)
        res.append(dict(i=i,source=net.digest(a),flipped=net.digest(b),rgb=net.digest(rgb),
                        tokens=len(trace['token']),exact=True,all_bytes_changed=True))
    assert len(access)==3
    write_rows(out/'challenge.csv',res)
    save(out/'challenge.json',dict(assets=sorted(access),changed=20,unchanged_streams=20))
    print('counterfactuals',len(res),sorted(access))


def probe(out):
    """Development shapes only. No optimizer, no learned parameters, no score."""
    from unittest.mock import patch
    import gc
    assert checked(out)['images']==sha(out/'real.csv')
    jobs=[row for row in rows(out/'real-b2.csv') if row['role']=='dev' and row['policy']=='concat']
    trace=[]
    data={}
    for i in old.PANEL:
        framebytes=(out/f'real/{i}.t8').read_bytes()
        ids=codec.pack.unpack(framebytes[14:],codec.HEADER.unpack_from(framebytes)[-1])
        rng=np.random.default_rng([131217,i,V])
        x=np.where(rng.random(len(ids))<.5,ids,rng.integers(V,size=len(ids))).astype('u2')
        data[f'tile{i}']=ids
        data[f'tile_input{i}']=x
    net.archive(out/'probe.npz',data)
    with patch.dict(net.ARMS,{'tile':V},clear=True):
        for j in jobs:
            gc.collect()
            a,b=int(j['i']),int(j['j'])
            g=net.experiment(out,data,j['pair'],[a,b],'global','tile')
            assert g['executed'] and all(int(j[k])==v for k,v in g['specs'].items())
            assert g['active']==int(j['left'])+int(j['right'])
            peak=max(k['bytes'] for k in g['peaks'].values())
            assert peak==int(j['peak'])
            file=j['pair']+'-global-tile.json'
            trace.append(dict(pair=j['pair'],active=g['active'],peak=peak,rows=g['specs']['paid'],
                total=g['specs']['total'],head=g['specs']['head'],extra_one=net.paid(2,int(j['L'])+1,V,'global')['total'],
                file=file,sha=sha(out/file),rss=g['rss_sampled_max'],free=g['available_min']))
    assert len(trace)==10
    write_rows(out/'probe.csv',trace)
    print(sum(j['total'] for j in trace),sum(j['extra_one'] for j in trace))

@torch.inference_mode()
def boundary(out):
    """All CDF edges, conditioned on the actual paired prefixes; no new time trial."""
    checked(out)
    reader=old.fixed(DRAW)['rect']
    valid=masks_for(reader)
    by_image=[]
    witness=None
    for i in old.PANEL:
        guard()
        with np.load(out/f'steps/{i}.batch.npz') as z:
            b=dict(z)
        with np.load(out/f'steps/{i}.serial.npz') as z:
            s=dict(z)
        rng=sources(i)
        offsets=np.r_[0,b['lens'].cumsum()[:-1]].astype(int)
        cdfmax=pmax=tvmax=dmax=dsum=0.
        diff=tot=0
        nearest=1.
        for step,lanes in enumerate(b['calls']):
            q=np.flatnonzero(b['lens']>step)
            assert len(q)==lanes
            at=offsets[q]+step
            u=np.array([rng[j][1].random() for j in q])
            assert np.array_equal(u,b['u'][at])
            h=np.stack([rng[j][0].standard_normal(24,dtype=np.float32) for j in q])
            many=F.linear(torch.from_numpy(h),reader.w,reader.b).numpy()+reader.prior
            one=np.stack([F.linear(torch.from_numpy(row[None,:]),reader.w,reader.b).numpy()[0]
                          for row in h])+reader.prior
            select=valid[b['mask'][at]]
            laws=[]
            for a,scores in [(s,one),(b,many)]:
                high=np.max(scores,axis=1,where=select,initial=-np.inf)
                w=np.exp(np.where(select,scores-high[:,None],-np.inf))
                cdf=w.cumsum(1)
                cdf/=cdf[:,[-1]]
                left=np.column_stack((np.zeros(len(q)),cdf[:,:-1]))
                jj=(np.arange(len(q)),a['token'][at])
                assert np.array_equal(cdf[jj],a['hi'][at]) and np.array_equal(left[jj],a['lo'][at])
                nearest=min(nearest,float(np.minimum(cdf[jj]-u,u-left[jj]).min()))
                laws.append((left,cdf))
            (l1,r1),(l2,r2)=laws
            delta=np.abs((r1-l1)-(r2-l2))
            pmax=max(pmax,float(delta.max()))
            tvmax=max(tvmax,float(delta.sum(1).max()/2))
            gap=np.abs(r1-r2)
            cdfmax=max(cdfmax,float(gap.max()))
            mismatch=1-np.maximum(0,np.minimum(r1,r2)-np.maximum(l1,l2)).sum(1)
            dmax=max(dmax,float(mismatch.max()))
            dsum+=float(mismatch.sum())
            diff+=int((gap.max(1)>0).sum())
            tot+=len(q)
            if witness is None and gap.max()>1e-10:
                j,k=np.unravel_index(gap.argmax(),gap.shape)
                test=float((r1[j,k]+r2[j,k])/2)
                side=old.draw(one[j],np.flatnonzero(select[j]),test)[0]
                fake=u.copy()
                fake[j]=test
                other=int(vector_draw(many,select,fake)[0][j])
                assert side!=other
                witness=dict(i=i,zone=int(q[j]),step=step,batch=len(q),edge=int(k),
                             serial_edge=float(r1[j,k]),batch_edge=float(r2[j,k]),u=test,
                             serial_token=side,batch_token=other,original_u=float(u[j]))
        by_image.append(dict(i=i,rows=tot,numeric_differences=diff,max_class=pmax,
           max_tv=tvmax,max_cdf=cdfmax,min_margin=nearest,max_disagreement=dmax,
           mean_disagreement=dsum/tot))
    write_rows(out/'edges.csv',by_image)
    result={k:max(j[k] for j in by_image) for k in ('max_class','max_tv','max_cdf','max_disagreement')}
    result.update(rows=sum(j['rows'] for j in by_image),edge_case=witness,
                  min_margin=min(j['min_margin'] for j in by_image))
    save(out/'edges.json',result)
    print(result)

def report(out):
    real=checked(out)
    receipt=read(out/'validated.json')
    assert receipt['checked']==60 and sha(out/'requests.csv')==receipt['requests']
    assert read(out/'challenge.json')['unchanged_streams']==20
    data=rows(out/'requests.csv')
    perf={}
    times={}
    lens={}
    zones=[]
    for name in ('linear','serial','batch'):
        selected=[a for a in data if a['arm']==name]
        assert [int(a['i']) for a in selected]==list(old.PANEL)
        fields=[k for k in selected[0] if k.endswith('_ns') or k in
                ('calls','n','flop','head_cells','bytes','full_lane_pad')]
        perf[name]={k:sum(int(a[k]) for a in selected) for k in fields}
        times[name]=np.array([[int(a['request_ns']),int(a['request_ns'])-int(a['audit_ns'])]
                               for a in selected])
        if name=='batch':
            for a in selected:
                i=int(a['i'])
                with np.load(out/f'steps/{i}.batch.npz') as z:
                    lengths=z['lens'].tolist()
                    calls=z['calls'].tolist()
                lens[i]=lengths
                assert max(lengths)==len(calls)
                zones.append(dict(i=i,longest=max(lengths),shortest=min(lengths),words=sum(lengths),
                           full=sum(m==16 for m in calls),tail=sum(m!=16 for m in calls),
                           theoretical_slack=len(calls)*Q-sum(lengths),
                           **{f'q{q}':n for q,n in enumerate(lengths)}))
    write_rows(out/'zones.csv',zones)
    shape=shape_rows(lens,'dev','generated')
    write_rows(out/'generated-b2.csv',shape)
    natural=summary(shape)
    olddev=read(PRIOR/'report.json')['roles']['dev']
    previous=read(DRAW/'report.json')['arms']
    natural_tests={prefix+'_'+a:compare(natural['concat'],base)
                       for a in ('linear','raw') for prefix,base in
                       [('natural',previous[a]['shape_only']),('real',olddev[a])]}
    tests=np.random.default_rng(131223).integers(20,size=(4096,20))
    savings={}
    for arm in ('serial','linear'):
        for col,which in enumerate(('request','minus_audit')):
            x,y=times['batch'][:,col],times[arm][:,col]
            savings[arm+'_'+which]=dict(faster=int((x<y).sum()),saved=1-x.sum()/y.sum(),
                    paired=np.quantile(1-x[tests].sum(1)/y[tests].sum(1),[.025,.975]).tolist())
    perf_pass=(perf['batch']['request_ns']<perf['serial']['request_ns'] and
               perf['batch']['request_ns']<=perf['linear']['request_ns'])
    probes=rows(out/'probe.csv')
    for j in probes:
        assert sha(out/j['file'])==j['sha']
    used=sum(int(j['total']) for j in probes)
    cost=real['costs']['dev']['concat']
    assert cost['total']==used and max(int(j['peak']) for j in probes)==cost['peak']
    unit=olddev['raw']['total']//10
    extra=sum(int(j['extra_one']) for j in probes)
    omit=[1-(used-int(j['total']))/(9*unit) for j in probes]
    controls=dict(single_extra_total=extra,saved_extra=1-extra/(unit*10),
                headroom=.95*10*unit-used,leave_pair_out=omit,passes_omit=sum(v>=.05 for v in omit),
                own_pass=sum(int(j['total'])<=.95*unit for j in probes))
    detail={}
    for role in ('fit','dev'):
        sample=[v for v in rows(out/'real.csv') if v['role']==role]
        detail[role]={k:sum(int(v[k]) for v in sample) for k in ('prior','n','delta','wire','crossed','linear')}
        detail[role]['images']=len(sample)
    edges=read(out/'edges.json')
    assert edges['rows']==perf['batch']['n'] and edges['max_cdf']<2e-6
    accepted=(real['passed'] and all(t['ok'] for t in natural_tests.values()) and perf_pass)
    result=dict(real=detail,development=real['comparison'],slack=controls,draws=perf,
        timing=savings,natural=natural,vs_base=natural_tests,accepted=accepted,
        measured_real=used,trained=False,formal=False,archive=receipt,
        expected=60,failed=0,batch_occupancy=perf['batch']['n']/(16*perf['batch']['calls']),
        max_rounds=max(x['longest'] for x in zones),min_rounds=min(x['longest'] for x in zones))
    save(out/'report.json',result)
    print('gates',accepted,controls,natural_tests,savings)


def archival_test(out):
    # Isolated check of the read guard fixes, with no new sampling or time trial.
    temp=out/'guard-check'
    temp.mkdir()
    allowed,_=old.guard_files(DRAW)
    paths=[temp/'file',temp/'rgb',temp/'step.npz']
    paths[0].write_bytes(b'x')
    paths[1].write_bytes(b'y')
    allowed.update(p.resolve() for p in paths)
    net.archive(paths[2],dict(token=np.array([1],dtype='u2')))
    proof=[sha(p) for p in paths]
    allowed.difference_update(p.resolve() for p in paths)
    for file in ('requests.csv','errors.csv'):
        write_rows(temp/file,[{'evidence':'test only'}])
    allowed.update((temp/k).resolve() for k in ('requests.csv','errors.csv'))
    assert sha(temp/'requests.csv')==sha(temp/'errors.csv')
    for p in paths:
        try:
            sha(p)
        except PermissionError:
            continue
        raise AssertionError('guard escaped')
    save(temp/'result.json',dict(positive=proof,revoked=len(paths),measured=False))
    print('guard checks passed')

def pairing(values):
    # Ascending lengths. Match a closing item to ANY previously open item.
    # A closure costs exactly the longer length, even for a tie.
    import math
    ascending=sorted(map(int,values))
    costs=[net.paid(2,x,V,'global')['total'] for x in ascending]
    n=len(costs)
    assert n==20
    dist={}
    def visit(k,unmatched,mult,total):
        if k==n:
            assert unmatched==0
            dist[total]=dist.get(total,0)+mult
            return
        if unmatched<n-k:
            visit(k+1,unmatched+1,mult,total)
        if unmatched:
            visit(k+1,unmatched-1,mult*unmatched,total+costs[k])
    visit(0,0,1,0)
    denom=math.prod(range(1,n,2))
    assert sum(dist.values())==denom
    assert sum(v*f for v,f in dist.items())==sum(k*x for k,x in enumerate(costs))*(denom//(n-1))
    raw=net.paid(2,3072,256,'global')['total']*(n//2)
    good=sum(f for v,f in dist.items() if v*100<=raw*95)
    return dict(pairings=denom,good=good,fraction=good/denom,
                average_saving=1-sum(v*f for v,f in dist.items())/(raw*denom),
                min_saving=1-max(dist)/raw,max_saving=1-min(dist)/raw)


def stress(out):
    from unittest.mock import patch
    checked(out)
    assert read(out/'validated.json')['checked']==60
    reader=old.fixed(DRAW)['rect']
    streams=sources(80)
    streams[0]=(np.random.default_rng([131222,80,0,0,1]),np.random.default_rng([131222,80,1,0,1]))
    log=[]
    original=F.linear
    def tracked(h,w,b):
        assert tuple(w.shape)==(1280,24) and h.shape[1]==24
        log.append(int(h.shape[0]))
        return original(h,w,b)
    with patch.dict(globals(),{'sources':lambda i:streams}),patch.object(F,'linear',tracked):
        framebytes,rgb,values,_=request(reader,masks_for(reader),80,True)
    assert log==values['calls'].tolist()
    with np.load(out/'steps/80.batch.npz') as rec:
        a=dict(rec)
    pix=np.frombuffer((out/'rgb/80.batch.rgb').read_bytes(),np.uint8).reshape(32,32,3)
    assert np.array_equal(rgb[ZONE!=0],pix[ZONE!=0]) and (rgb[ZONE==0]!=pix[ZONE==0]).any()
    for key in ('token','u','anchor','mask'):
        assert np.array_equal(a[key][a['lens'][0]:],values[key][values['lens'][0]:])
    assert np.array_equal(a['rng'][1:],values['rng'][1:]) and a['rng'][0]!=values['rng'][0]
    (out/'stress.t8').write_bytes(framebytes)
    (out/'stress.rgb').write_bytes(rgb.tobytes())
    net.archive(out/'stress.npz',values)
    panels={'real':pairing([v['n'] for v in rows(out/'real.csv') if v['role']=='dev']),
            'natural':pairing([v['words'] for v in rows(out/'zones.csv')])}
    save(out/'stress.json',dict(pairing=panels,id=80,changed_zone=0,
         before=int(a['lens'][0]),after=int(values['lens'][0]),equal_other=15,
         changed_pixels=int(np.any(rgb!=pix,axis=2).sum()),actual_calls=log,actual_rows=sum(log),
         new_stream=net.digest(rgb),timing_used=False))
    print('stress',sum(log),len(log),panels)

def repack(out):
    """Exercise actual guarded writer from saved requests. No repeat draw or replacement timing."""
    from unittest.mock import patch
    import shutil
    checked(out)
    baseline=read(out/'validated.json')
    assert sha(out/'requests.csv')==baseline['requests']
    archive_only=out.parent/(out.name+'-archive-only')
    archive_only.mkdir()
    shutil.copyfile(out/'real.json',archive_only/'real.json')
    cached={}
    for x in rows(out/'requests.csv'):
        tag=x['i']+'.'+x['arm']
        p=out/'steps'/(tag+'.npz')
        assert sha(p)==x['trace']
        with np.load(p) as z:
            trace=dict(z)
        rgb=np.frombuffer((out/'rgb'/(tag+'.rgb')).read_bytes(),np.uint8).reshape(32,32,3)
        buf=(out/'wire'/tag).read_bytes()
        ns={k:int(v) for k,v in x.items() if k.endswith('_ns')}
        cached[int(x['i']),x['arm']]=(buf,rgb,trace,ns)
    def from_archive(reader,valid,i,batch):
        return cached.pop((i,'batch' if batch else 'serial'))
    def from_linear(reader,i):
        return (*cached.pop((i,'linear')),None)
    original_save=save
    def label(path,obj):
        if path.name=='generated.json':
            assert obj['requests']==baseline['requests'] and obj['errors']==baseline['errors']
            assert len(obj['files'])==185 and not cached
            obj.update(archive_only=True,sampled=0,repacked=60,original_times_reused=True)
        original_save(path,obj)
    print('archive-only replay of original measurements, no new draws')
    with patch.dict(globals(),{'request':from_archive,'save':label}),patch.object(old,'request',from_linear):
        generate(archive_only)

PHASES.update(prepare=prepare,generate=generate,collect=collect,challenge=challenge,probe=probe,boundary=boundary,report=report,archival_test=archival_test,stress=stress,repack=repack)
if __name__=='__main__':
    out,phase=setup()
    guard()
    PHASES[phase](out)
