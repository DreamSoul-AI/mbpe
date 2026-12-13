"""Untrained local categorical draws on an empty RGB canvas. CPU only."""
import csv
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import psutil
import torch
import torch.nn.functional as F

import cifar10_rect_attention as codec
import cifar10_attention_cross as net
from cifar10_fm_visible_mask import archive, guard, read, save, setup, sha, write_rows

PRIOR=Path('tmp/2026-12-13-cifar-rect-attention/run-r01')
SHAPES=((1,1),(1,2),(2,1),(2,2))
N=3072
ARMS=('raw','linear','rect')
PANEL=range(80,100)


def rows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def prepare(out):
    old=read(PRIOR/'lock.json')
    assert not old['formal'] and read(PRIOR/'report.json')['passed']
    assert sha(PRIOR/'images.csv')==read(PRIOR/'wire.json')['images']
    assert sha(Path(net.__file__))==old['attention']
    tables={}
    for a,checksum in old['side'].items():
        src=PRIOR/f'{a}.dict'
        assert sha(src)==checksum
        with (out/src.name).open('xb') as f:
            f.write(src.read_bytes())
        tables[a]=codec.dictionary(src,a)[0]
    weights={}
    stats={}
    tick=clock()
    for arm in ARMS:
        v=codec.ARMS[arm]
        counts=np.zeros(v,dtype=np.int64)
        for i,expected in enumerate(old['fit']):
            if arm=='raw':
                buf=(codec.OLD/f'wire/{i}.rgbscan').read_bytes()
                seq=np.frombuffer(buf,np.uint8)
                rgb=codec.pack.unscan(seq,32,32)
            else:
                buf=(PRIOR/f'wire/{i}.{arm}').read_bytes()
                rgb,seq,_=codec.decode(buf,arm,tables[arm])
            assert net.digest(rgb)==expected
            counts+=np.bincount(seq,minlength=v)
        assert i==79 and counts.min()>0
        model=net.Denoiser(v)
        w,b=model.head.weight.detach().numpy(),model.head.bias.detach().numpy()
        prior=np.log1p(counts.astype(np.float64))
        weights.update({arm+'_w':w,arm+'_b':b,arm+'_prior':prior})
        stats[arm]=dict(weight=w.nbytes+b.nbytes,prior=prior.nbytes,fit_rows=int(counts.sum()),
                        count_hash=net.digest(counts))
    build_ns=clock()-tick
    archive(out/'weights.npz',weights)
    save(out/'lock.json',dict(side=old['side'],protocol=sha(out.parent/'protocol.md'),
        weights=sha(out/'weights.npz'),cpu_threads=torch.get_num_threads(),torch=torch.__version__,
        np=np.__version__,stats=stats,build_ns=build_ns,panel=list(PANEL),formal=False))
    print('ready',stats)


def fixed(out):
    # No raw image, source sequence, target lengths or target identifiers in this interface.
    with np.load(out/'weights.npz') as z:
        weights=dict(z)
    tables={'raw':codec.basis()}
    for name in ('linear','rect'):
        tables[name]=codec.dictionary(out/f'{name}.dict',name)[0]
    return {arm:Readout(arm,tables[arm],weights) for arm in ARMS}


def grid(height,width,channels):
    # Public block raster, without sentinels in clipped outer blocks.
    points=[(y,x,c) for by in range(0,height,2) for bx in range(0,width,2)
            for y in range(by,min(height,by+2)) for x in range(bx,min(width,bx+2))
            for c in range(channels)]
    address={p:j for j,p in enumerate(points)}
    def footprint(p,h,w):
        y,x,c=p
        if y+h>height or x+w>width:
            return ()
        return tuple(address[y+i,x+j,c] for i in range(h) for j in range(w))
    return tuple(tuple(footprint(p,*s) for s in SHAPES) for p in points)


def legal(footprints,used):
    code=1
    for bit,cells in zip((2,4,8),footprints[1:]):
        if cells and not any(used[j] for j in cells[1:]):
            code|=bit
    return code


class Readout:
    def __init__(self,arm,table,weights):
        self.mode=arm
        self.table=table
        self.w=torch.from_numpy(weights[arm+'_w'])
        self.b=torch.from_numpy(weights[arm+'_b'])
        self.prior=weights[arm+'_prior']
        self.v=len(table)
        assert self.w.shape==(self.v,24) and self.b.shape==self.prior.shape==(self.v,)
        self.geom=grid(32,32,3) if arm=='rect' else ()
        if arm=='rect':
            self.kinds=[SHAPES.index((h,w)) for h,w,_ in table]
            bits=1<<np.asarray(self.kinds)
            self.masks={i:np.flatnonzero(bits&i) for i in range(1,16,2)}
        else:
            self.widths=np.array([len(t[2]) for t in table])
            self.limit=int(self.widths.max())
            self.masks={i:np.flatnonzero(self.widths<=i) for i in range(1,self.limit+1)}
        self.support_bytes=sum(m.nbytes for m in self.masks.values())
        assert all(len(m)>=256 and np.array_equal(m[:256],np.arange(256)) for m in self.masks.values())


class Canvas:
    """Only occupied cells and committed bytes are mutable state of a prefix."""
    def __init__(self,reader):
        self.reader=reader
        self.cursor=0
        self.filled=bytearray(N) if reader.mode=='rect' else None
        self.scan=bytearray(N)
        self.probes=0
        self.written=0

    def stop(self):
        if self.cursor!=N or self.written!=N:
            raise ValueError('premature EOS')
        return codec.pack.unscan(np.frombuffer(self.scan,np.uint8),32,32)

    def available(self):
        if self.cursor==N:
            raise ValueError('empty canvas')
        r=self.reader
        if self.filled is None:
            return min(r.limit,N-self.cursor)
        return legal(r.geom[self.cursor],self.filled)

    def place(self,t):
        r=self.reader
        if self.cursor==N:
            raise ValueError('extra word')
        if not 0<=t<r.v:
            raise ValueError('unknown ID or EOS')
        values=r.table[t][2]
        if self.filled is None:
            end=self.cursor+len(values)
            if end>N:
                raise ValueError('overflow')
            self.scan[self.cursor:end]=values
            self.cursor=end
        else:
            slots=r.geom[self.cursor][r.kinds[t]]
            if not slots:
                raise ValueError('boundary')
            if any(self.filled[j] for j in slots):
                raise ValueError('occupied')
            for j,v in zip(slots,values,strict=True):
                self.filled[j]=1
                self.scan[j]=v
            while self.cursor<N and self.filled[self.cursor]:
                self.cursor+=1
                self.probes+=1
        self.written+=len(values)


def draw(scores,allowed,u):
    if not (0<=u<1) or not len(allowed):
        raise ValueError('random domain or empty support')
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite scores')
    x=scores[allowed]
    w=np.exp(x-x.max())
    cdf=np.cumsum(w)
    if not w.min()>0 or not (cdf[1:]>cdf[:-1]).all():
        raise ValueError('lost positive support')
    z=cdf[-1]
    k=int(np.searchsorted(cdf,u*z,side='right'))
    if k>=len(cdf):
        raise ValueError('rounding at upper endpoint')
    low=cdf[k-1]/z if k else 0.
    return int(allowed[k]),low,cdf[k]/z,z,x.max()


def small():
    result={}
    for h,w,c in [(1,1,1),(2,2,1),(2,3,1),(2,2,3),(4,4,1)]:
        geom=grid(h,w,c)
        n=len(geom)
        weights=(2,3,5,7)
        @lru_cache(None)
        def visit(occ):
            if occ==(1<<n)-1:
                return 1,Fraction(1),1,0,0
            flags=[(occ>>j)&1 for j in range(n)]
            q=flags.index(0)
            mask=legal(geom[q],flags)
            ok=[k for k,p in enumerate(geom[q]) if p and all(not flags[j] for j in p)]
            assert mask==sum(1<<k for k in ok) and mask&1
            count=leaves=0
            mass=Fraction(0)
            shortest=n+1
            longest=0
            for k in ok:
                nxt=occ+sum(1<<j for j in geom[q][k])
                total,p,ways,lo,hi=visit(nxt)
                count+=total
                mass+=p*Fraction(weights[k],sum(weights[i] for i in ok))
                leaves+=ways*(2 if k==0 else 1)
                shortest=min(shortest,lo+1)
                longest=max(longest,hi+1)
            assert mass==1 and shortest>=1 and longest<=n
            return count,mass,leaves,shortest,longest
        count,mass,ways,lo,hi=visit(0)
        result[f'{h}x{w}x{c}']=dict(tilings=count,probability=str(mass),with_two_literals=ways,
            minimum=lo,maximum=hi,states=visit.cache_info().currsize)
    return result


def checks(out):
    lock=read(out/'lock.json')
    assert lock['weights']==sha(out/'weights.npz') and lock['protocol']==sha(out.parent/'protocol.md')
    assert all(sha(out/(a+'.dict'))==v for a,v in lock['side'].items())
    reader=fixed(out)['rect']
    cases={}
    def reject(name,fn):
        try:
            fn()
        except ValueError as e:
            cases[name]=str(e)
            return
        raise AssertionError(name)
    a=Canvas(reader)
    reject('unfilled',a.stop)
    reject('early_eos',lambda:a.place(reader.v))
    reject('negative',lambda:a.place(-1))
    for _ in range(N):
        a.place(7)
    assert np.all(a.stop()==7) and a.probes==N
    reject('draw_after_full',a.available)
    reject('write_after_full',lambda:a.place(0))
    repeats={}
    for s in range(4):
        b=Canvas(reader)
        t=reader.kinds.index(s)
        k=0
        while b.cursor<N:
            assert (b.available()>>s)&1
            b.place(t)
            k+=1
        assert k*len(reader.table[t][2])==N
        np.testing.assert_array_equal(b.stop(),codec.decode(codec.frame([t]*k,'rect'), 'rect',reader.table)[0])
        repeats[str(s)]=k
    h,v=reader.kinds.index(1),reader.kinds.index(2)
    coll=Canvas(reader)
    for t in [0,0,0,v,0,0]:
        coll.place(t)
    assert not coll.available()&2
    reject('collision',lambda:coll.place(h))
    wrong=(PRIOR/'rejected-swap.r2d').read_bytes()
    assert sha(PRIOR/'rejected-swap.r2d')==read(PRIOR/'directions.json')['rejected']
    seq=codec.pack.unpack(wrong[14:],codec.HEADER.unpack_from(wrong)[-1])
    assert sum(len(reader.table[t][2]) for t in seq)==N
    old=Canvas(reader)
    for p,t in enumerate(seq):
        if old.available()&(1<<reader.kinds[t]):
            old.place(int(t))
        else:
            reject('equal_area_old',lambda:old.place(int(t)))
            break
    assert p==165 and cases['equal_area_old']=='boundary'
    reject('bad_u',lambda:draw(np.zeros(2),[0,1],1.))
    reject('unsupported',lambda:draw(np.zeros(2),[],0.))
    reject('nonfinite',lambda:draw(np.array([np.nan]),[0],0.))
    reject('underflow',lambda:draw(np.array([0.,-1000]),[0,1],.5))
    for u,t in [(0.,0),(.5,1),(np.nextafter(1.,0.),1)]:
        assert draw(np.zeros(2),[0,1],u)[0]==t
    assert draw(np.array([0.]),[0],.9)[0]==0
    enumerated=small()
    save(out/'small.json',dict(enumerated=enumerated,rejected=cases,constant=7,repeat=repeats,
             equal_area_invalid_at=p,old_prefix=old.cursor,single_mass_ok=True))
    print(enumerated,cases)


def streams(i):
    return (np.random.default_rng([131222,i,0]),np.random.default_rng([131222,i,1]))


def classify(reader,generator):
    h=generator.standard_normal((1,24),dtype=np.float32)
    return F.linear(torch.from_numpy(h),reader.w,reader.b).numpy()[0]+reader.prior


def to_pixels(buf,reader):
    if reader.mode=='raw':
        if len(buf)!=N:
            raise ValueError('raw byte length')
        return codec.pack.offset_inverse(np.frombuffer(buf,np.uint8),32,32)
    return codec.decode(buf,reader.mode,reader.table)[0]


def continuation(reader,prefix,h_rng,u_rng,history):
    state=Canvas(reader)
    for t in prefix:
        state.place(int(t))
    if state.cursor==N:
        raise ValueError('complete prefix')
    # No target n. Keep audit buffers outside the sampler's decisions.
    stage=[0]*6
    while state.cursor<N:
        begin=clock()
        anchor=state.cursor
        code=state.available()
        allowed=reader.masks[code]
        t1=clock()
        logits=classify(reader,h_rng)
        t2=clock()
        u=u_rng.random()
        t3=clock()
        token,lo,hi,z,maximum=draw(logits,allowed,u)
        t4=clock()
        state.place(token)
        t5=clock()
        # Unmasked normalization only for reporting the retained probability mass.
        full=logits.max()
        mass=float(z*np.exp(maximum-full)/np.exp(logits-full).sum())
        history.append((token,anchor,u,len(allowed),code,mass,lo,hi))
        stage[0]+=t1-begin
        stage[1]+=t2-t1
        stage[2]+=t3-t2
        stage[3]+=t4-t3
        stage[4]+=t5-t4
        stage[5]+=clock()-t5
    return state,stage


@torch.inference_mode()
def request(reader,i):
    start=clock()
    h_rng,u_rng=streams(i)
    history=[]
    state,stage=continuation(reader,(),h_rng,u_rng,history)
    rgb=state.stop()
    t=clock()
    ids=[row[0] for row in history]
    buf=bytes(ids) if reader.mode=='raw' else codec.frame(ids,reader.mode)
    t2=clock()
    pixels=to_pixels(buf,reader)
    end=clock()
    assert np.array_equal(pixels,rgb) and pixels.dtype==np.uint8 and pixels.shape==(32,32,3)
    assert len(ids)<=N and all(q[6]<=q[2]<q[7] and 0<q[5]<=1+1e-12 for q in history)
    times=dict(zip(('mask_ns','noise_and_head_ns','uniform_ns','cdf_ns','write_ns','audit_ns'),stage))
    times.update(pack_ns=t2-t,read_ns=end-t2,other_ns=t-start-sum(stage),request_ns=end-start)
    assert sum(v for k,v in times.items() if k!='request_ns')==end-start
    data={key:np.asarray(vals,dtype=dtype) for key,vals,dtype in zip(
        ('token','anchor','u','legal','mask','mass','lo','hi'),zip(*history),
        ('<u2','<u2','<f8','<u2','<u2','<f8','<f8','<f8'),strict=True)}
    return buf,pixels,data,times,state.probes


def guard_files(out):
    # Once enabled in the draw process, deny repository data reads other than
    # shared assets. Each just-written output is permitted only for verification.
    import sys
    root=Path.cwd().resolve()
    allowed={(out/f).resolve() for f in ('weights.npz','linear.dict','rect.dict')}
    opens=set()
    def check(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):
            return
        import os
        path=Path(os.fsdecode(args[0])).resolve()
        mode=args[1] or ''
        if not path.is_relative_to(root) or any(t in mode for t in 'wax'):
            return
        if path.suffix in ('.py','.pyc','.pyd'):
            return
        if path not in allowed:
            raise PermissionError(str(path))
        opens.add(str(path.relative_to(root)))
    sys.addaudithook(check)
    return allowed,opens


def objects_size(obj):
    import sys
    seen=set()
    def count(x):
        if id(x) in seen:
            return 0
        seen.add(id(x))
        return sys.getsizeof(x)+(sum(map(count,x)) if isinstance(x,(list,tuple)) else 0)
    return count(obj)


def generate(out):
    info=read(out/'lock.json')
    assert info['weights']==sha(out/'weights.npz') and info['panel']==list(PANEL)
    assert info['protocol']==sha(out.parent/'protocol.md') and len(read(out/'small.json')['rejected'])==11
    assert all(sha(out/(a+'.dict'))==v for a,v in info['side'].items())
    for folder in ('wire','rgb','steps'):
        (out/folder).mkdir()
    allowed,opened=guard_files(out)
    start=clock()
    readers=fixed(out)
    setup_ns=clock()-start
    metadata={}
    for a,r in readers.items():
        # One warm head invocation with a separate random domain, no panel draw.
        classify(r,np.random.default_rng([131222,99,8]))
        metadata[a]=dict(mask_indices_bytes=r.support_bytes,geometry_python_bytes=objects_size(r.geom)
                         if a=='rect' else 0,table_python_bytes=objects_size(r.table),
                         kinds_or_widths_bytes=objects_size(r.kinds) if a=='rect' else r.widths.nbytes,
                         occupied=N if a=='rect' else 0,scan=N,mask_sizes={str(k):len(v) for k,v in r.masks.items()})
    records=[]
    for k,i in enumerate(PANEL):
        for j in range(3):
            guard()
            arm=ARMS[(k+j)%3]
            reader=readers[arm]
            try:
                buf,pixels,data,times,probes=request(reader,i)
            except Exception as exc:
                save(out/'failure.json',dict(request=[i,arm],completed=len(records),expected=60,error=repr(exc)))
                raise
            n=len(data['token'])
            path=out/'wire'/f'{i}.{arm}'
            photo=out/'rgb'/f'{i}.{arm}.rgb'
            trace=out/'steps'/f'{i}.{arm}.npz'
            allowed.update((p.resolve() for p in (path,photo,trace)))
            with path.open('xb') as f:
                f.write(buf)
            with photo.open('xb') as f:
                f.write(pixels.tobytes())
            net.archive(trace,data)
            assert to_pixels(path.read_bytes(),reader).tobytes()==photo.read_bytes()
            allowed.difference_update((p.resolve() for p in (path,photo,trace)))
            rec=dict(i=i,order=j,arm=arm,n=n,draws=n,head_rows=n,classes=reader.v,
                     head_flop=48*n*reader.v,head_cells=reader.v*n,legal_cells=int(data['legal'].sum()),
                     singles=int((data['token']<256).sum()),only_single=int((data['legal']==256).sum()),
                     restricted=int((data['legal']<reader.v).sum()),mean_mass=float(data['mass'].mean()),
                     min_mass=float(data['mass'].min()),written=N,advances=probes,wire=len(buf),
                     frame_sha=net.digest(np.frombuffer(buf,np.uint8)),rgb=net.digest(pixels),
                     trace_bytes=trace.stat().st_size,**times)
            records.append(rec)
            print(i,arm,n,'request_ns',times['request_ns'],flush=True)
    assert len(records)==60
    write_rows(out/'requests.csv',records)
    save(out/'generated.json',dict(shared=metadata,load_ns=setup_ns,read_paths=sorted(opened),
            attempted=60,complete=len(records),failed=0,trained=False,formal=False,
            max_rss_sample=psutil.Process().memory_info().rss))


def public(i,hidden):
    # Only the canvas dimensions and public ordinal survive the test fixture.
    if i not in PANEL or hidden.shape!=(32,32,3) or hidden.dtype!=np.uint8:
        raise ValueError('invalid fixture')
    return i,tuple(hidden.shape)


@torch.inference_mode()
def challenge(out):
    info=read(out/'generated.json')
    assert info['complete']==60
    base=out.relative_to(Path('.'))
    allowed={str(base/name) for name in ('weights.npz','linear.dict','rect.dict')}
    for i in PANEL:
        for a in ARMS:
            allowed.update(str(base/folder/f'{i}.{a}{ext}') for folder,ext in
                           [('wire',''),('rgb','.rgb'),('steps','.npz')])
    assert set(info['read_paths'])==allowed
    reader=fixed(out)['rect']
    proofs=[]
    originals=rows(PRIOR/'images.csv')
    for i in PANEL:
        guard()
        raw=np.frombuffer((codec.OLD/f'wire/{i}.rgbscan').read_bytes(),np.uint8)
        old=codec.pack.offset_inverse(raw,32,32)
        assert originals[i]['role']=='dev' and net.digest(old)==originals[i]['rgb']
        other=np.bitwise_not(old)
        assert np.count_nonzero(old!=other)==N and public(i,old)==public(i,other)
        with np.load(out/f'steps/{i}.rect.npz') as trace:
            full={key:trace[key] for key in trace.files}
        old_frame=(out/f'wire/{i}.rect').read_bytes()
        old_rgb=(out/f'rgb/{i}.rect.rgb').read_bytes()
        for hidden in (old,other):
            idx,shape=public(i,hidden)
            assert shape==(32,32,3)
            frame,pixels,trace,_,_=request(reader,idx)
            assert frame==old_frame and pixels.tobytes()==old_rgb
            for key in full:
                np.testing.assert_array_equal(full[key],trace[key],strict=True)
        # Restart at the first prefix having covered at least half of all bytes.
        areas=np.asarray([len(reader.table[t][2]) for t in full['token']])
        split=int(np.searchsorted(areas.cumsum(),N//2))+1
        prefix=full['token'][:split]
        h_rng,u_rng=streams(i)
        for _ in prefix:
            h_rng.standard_normal((1,24),dtype=np.float32)
            u_rng.random()
        suffix=[]
        state,_=continuation(reader,prefix,h_rng,u_rng,suffix)
        for key,values in zip(('token','anchor','u','legal','mask','mass','lo','hi'),zip(*suffix),strict=True):
            np.testing.assert_array_equal(full[key][split:],values)
        assert state.stop().tobytes()==old_rgb
        extra=False
        try:
            continuation(reader,full['token'],h_rng,u_rng,[])
        except ValueError as exc:
            assert str(exc)=='complete prefix'
            extra=True
        assert extra
        proofs.append(dict(i=i,source=net.digest(old),counterfactual=net.digest(other),
            differ=N,output=net.digest(pixels),tokens=len(full['token']),both_unchanged=True,
            cut_words=split,cut_area=int(areas[:split].sum()),remaining_draws=len(suffix),
            suffix_identical=True,completed_refused=True))
    write_rows(out/'counterfactual.csv',proofs)
    save(out/'challenge.json',dict(controls=len(proofs),requests=2*len(proofs),
         restart_draws=sum(x['remaining_draws'] for x in proofs),charged_to_main=False,
         fingerprint=sha(out/'counterfactual.csv'),permitted_reads=len(allowed)))
    print('counterfactual, prefix continuation, full-prefix refusal',len(proofs))


def report(out):
    receipt=read(out/'generated.json')
    assert receipt['complete']==60 and not receipt['failed'] and read(out/'challenge.json')['controls']==20
    reqs=rows(out/'requests.csv')
    arms={a:sorted([x for x in reqs if x['arm']==a],key=lambda x:int(x['i'])) for a in ARMS}
    specs=[j for j in rows(PRIOR/'shapes.csv') if j['role']=='dev' and j['arm']=='raw']
    assert len(specs)==10
    results={}
    pairwork=[]
    traces=[]
    readers=fixed(out)
    for a,req in arms.items():
        v=readers[a].v
        assert [int(j['i']) for j in req]==list(PANEL)
        counts={}
        mask_hist=Counter()
        weighted=0.
        kinds=Counter()
        for j in req:
            i=int(j['i'])
            name=f'{i}.{a}'
            count=counts[i]=int(j['n'])
            assert count==int(j['draws'])==int(j['head_rows']) and count<=N
            assert int(j['head_flop'])==48*v*count
            wire=out/'wire'/name
            rgb=out/'rgb'/(name+'.rgb')
            path=out/'steps'/(name+'.npz')
            assert sha(wire)==j['frame_sha'] and sha(rgb)==j['rgb']
            assert to_pixels(wire.read_bytes(),readers[a]).tobytes()==rgb.read_bytes()
            assert wire.stat().st_size==(N if a=='raw' else 14+(count*11+7)//8)
            with np.load(path) as z:
                assert all(len(z[k])==count for k in z.files)
                assert (z['anchor'][1:]>z['anchor'][:-1]).all()
                assert (z['lo']<=z['u']).all() and (z['u']<z['hi']).all()
                mask_hist.update(map(int,z['mask']))
                weighted+=float(z['mass'].sum())
                kinds.update(str(readers[a].table[t][:2]) for t in z['token'])
            traces.append(dict(i=i,arm=a,sha=sha(path),file=path.name))
        billed=[]
        for pair in specs:
            l,r=int(pair['left']),int(pair['right'])
            shape=net.paid(2,max(counts[l],counts[r]),v,'global')
            billed.append(dict(pair=pair['name'],left=l,right=r,arm=a,n1=counts[l],n2=counts[r],
                    pad=abs(counts[l]-counts[r]),peak_formula=codec.peak(shape),**shape))
        pairwork.extend(billed)
        summary={key:sum(int(j[key]) for j in req) for key in req[0] if key.endswith('_ns') or key in (
            'n','head_rows','draws','head_flop','head_cells','legal_cells','singles','only_single',
            'restricted','written','advances','trace_bytes','wire')}
        assert summary['request_ns']==sum(val for key,val in summary.items() if key.endswith('_ns')
                                         and key!='request_ns')
        side=0 if a=='raw' else (out/f'{a}.dict').stat().st_size
        assert sum(mask_hist.values())==summary['n']
        summary.update(min_n=min(counts.values()),max_n=max(counts.values()),
            payload_bits=summary['n']*(8 if a=='raw' else 11),headers=0 if a=='raw' else 14*len(req),
            dictionary=side,frames_shared=summary['wire']+side,
            mean_mass=weighted/summary['n'],min_mass=min(float(j['min_mass']) for j in req),
            codes={str(k):v for k,v in mask_hist.items()},tokens_by_shape=dict(kinds))
        predicted={k:sum(j[k] for j in billed) for k in ('paid','pad','edges','qk','av','total','head')}
        predicted['peak_formula']=max(j['peak_formula'] for j in billed)
        results[a]=dict(actual=summary,shape_only=predicted)
    write_rows(out/'b2.csv',pairwork)
    write_rows(out/'proofs.csv',traces)
    prior=read(PRIOR/'report.json')['roles']['dev']
    candidate=results['rect']['shape_only']
    comparisons={}
    for a in ARMS:
        for label,base in [('new',results[a]['shape_only']),('prior',prior[a])]:
            peak=base.get('peak_formula',base.get('peak'))
            comparisons[label+'_'+a]=dict(saving=1-candidate['total']/base['total'],
                  peak_saving=1-candidate['peak_formula']/peak,passes=bool(
                     candidate['peak_formula']<=peak and 100*candidate['total']<=95*base['total']))
    passed=all(comparisons[k+'_'+a]['passes'] for a in ('raw','linear') for k in ('prior','new'))
    times={}
    sample=np.random.default_rng(131223).integers(20,size=(4096,20))
    for a in ('linear','raw'):
        for drop in (False,True):
            def ns(arm):
                return np.array([int(j['request_ns'])-drop*int(j['audit_ns']) for j in arms[arm]])
            x,y=ns('rect'),ns(a)
            delta=x[sample].sum(1)/y[sample].sum(1)-1
            times[a+('_excluding_audit' if drop else '_full')]=dict(overhead=float(x.sum()/y.sum()-1),
                   ci=np.quantile(delta,[.025,.975]).tolist(),faster=int((x<y).sum()))
    cpu=times['linear_full']['overhead']<=0
    save(out/'report.json',dict(arms=results,comparison=comparisons,paired_timing=times,
          geometry_passed=True,shape_passed=passed,serial_passed=cpu,nominate=passed and cpu,
          requests=sha(out/'requests.csv'),proofs=sha(out/'proofs.csv'),b2=sha(out/'b2.csv'),
          formal=False,training_updates=0))
    print('geometry OK. B2 formula',passed,'serial',cpu,times['linear_full'])


if __name__=='__main__':
    out,phase=setup()
    guard()
    {'prepare':prepare,'checks':checks,'generate':generate,'challenge':challenge,'report':report}[phase](out)
