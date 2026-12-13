"""MED zero runs. Research-only lossless wire and CPU shape diagnostics, no updates."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from collections import Counter
from time import perf_counter
import csv
import json
import struct
import sys

import psutil
import numpy as np

import cifar10_med_zero_read as reader
import cifar10_med_domino_read as previous

OLD=Path('tmp/2026-12-13-cifar-med-domino/run-r01')
DRAW=Path('tmp/2026-12-13-cifar-med-domino-draw/run-r01')
LOCK='5fc817b391c1389f94718d7bcc932409ba0f3aa03f21f4f1a45e5148bd4a1e84'
RULE='953512e53ed1b81d52e3a519f02e64386925042c2b2a4d9c25b09ce646ec8eef'
ORDER=tuple(previous.ORDER)
N=3072
BAND=192
GIB=2**30
COLS={'med':256,'med_hv':1280,'zr':256}
TASKS={}


def sha(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def check(f,h):
    if sha(f)!=h:
        raise ValueError(f'input changed {f}')


def read(f):
    return json.loads(Path(f).read_text(encoding='utf-8-sig'))


def save(f,obj):
    with f.open('x',encoding='utf8') as s:
        json.dump(obj,s,indent=2,ensure_ascii=False,allow_nan=False)


def rows(f):
    with f.open(encoding='utf-8-sig') as s:
        return list(csv.DictReader(s))


def table(f,data):
    with f.open('x',newline='',encoding='utf8') as s:
        w=csv.DictWriter(s,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def guard():
    free=psutil.virtual_memory().available
    if free<4*GIB:
        raise MemoryError('4 GiB host reserve')
    return free


def blob(f,x):
    with f.open('xb') as s:
        s.write(x)


def origin():
    check(OLD.parent/'manifest.json',LOCK)
    manifest=read(OLD.parent/'manifest.json')['sha256']
    def check_old(path):
        check(path,manifest[path.as_posix()])
    for f in ['images.csv','med.dict','b2.csv','summary.csv','fit.json']:
        check_old(OLD/f)
    assert ORDER==reader.ORDER and len(set(ORDER))==N
    return check_old


def pack(data):
    if not 192<=len(data)<=4608:
        raise ValueError('wrong action count')
    return struct.pack('<4sHHBBI',b'ZR01',32,32,0,8,len(data))+bytes(data)


def encode(grid):
    # Compute horizontal runs in physical HWC space, serialize only their start in 2x2 order.
    if grid.shape!=(32,32,3) or grid.dtype!=np.uint8:
        raise ValueError('only one uint8 32x32x3 grid')
    a=grid.reshape(-1)
    values=bytearray()
    stats=Counter()
    for addr in ORDER:
        value=int(a[addr])
        if value:
            values.append(value)
            continue
        col=addr//3%32
        if col and a[addr-3]==0:
            continue
        length=1
        while col+length<32 and not a[addr+length*3]:
            length+=1
        values.extend((0,length-1))
        stats[length]+=1
    return pack(values),stats


def inspect_rows(i,role,grid):
    obs=[]
    for c in range(3):
        for y in range(32):
            line=grid[y,:,c].tobytes()
            z=line.count(0)
            freq=Counter()
            run=0
            for val in line+b'\x01':
                if val==0:
                    run+=1
                elif run:
                    freq[run]+=1
                    run=0
            m=sum(freq.values())
            assert sum(n*t for n,t in freq.items())==z
            assert int(z>0)<=m<=min(z,33-z)
            obs.append(dict(i=i,role=role,c=c,y=y,zeros=z,runs=m,isolated=freq[1],neutral=freq[2],
                    saving=sum(t*(n-2) for n,t in freq.items() if n>2),maxrun=max(freq,default=0),
                    actions=32-z+2*m,minimum=32-z+2*int(z>0),maximum=32-z+2*min(z,33-z),
                    expected=32-z+2*z*(33-z)/32,ends_zero=int(line[-1]==0)))
    return obs


def wire(out):
    verify=origin()
    import cifar10_med_residual_codec as med
    outwire=out/'wire'
    outwire.mkdir()
    rgbdir=out/'rgb'
    rgbdir.mkdir()
    book=(OLD/'med.dict').read_bytes()
    idx={(int(q['i']),q['arm']):q for q in rows(OLD/'images.csv')}
    result=[]
    physical=[]
    hist=[]
    packages=[]
    for i in range(100):
        guard()
        role='fit' if i<80 else 'dev'
        rgb=None
        for arm in ('med','med_hv'):
            f=OLD/'wire'/f'{i}.{arm}'
            verify(f)
            x=idx[i,arm]
            check(f,x['sha'])
            assert x['role']==role
            prefix=book if arm=='med_hv' else b''
            image,=previous.read_archive(BytesIO(prefix+f.read_bytes()))
            assert len(image)==N and sha256(image).hexdigest()==x['rgb']
            if rgb is None:
                rgb=image
            assert rgb==image
            packages.append(dict(i=i,role=role,arm=arm,rgb=x['rgb'],tokens=int(x['tokens']),
                    header=14,body=f.stat().st_size-14,frame=f.stat().st_size,table=len(prefix),
                    tail_bits=int(x['tail']),sha=sha(f)))
        raw=np.frombuffer(rgb,np.uint8).reshape(32,32,3)
        grid=med.residual(raw,'med')
        scan=grid.reshape(-1)[list(ORDER)].tobytes()
        assert scan==(OLD/'wire'/f'{i}.med').read_bytes()[14:]
        frame,stats=encode(grid)
        f=outwire/f'{i}.zr'
        blob(f,frame)
        decoded=reader.read_frame(f.read_bytes())
        assert decoded==rgb==med.restore(grid,'med').tobytes()
        blob(rgbdir/f'{i}.rgb',decoded)
        assert encode(med.residual(np.frombuffer(decoded,np.uint8).reshape(32,32,3),'med'))[0]==frame
        packages.append(dict(i=i,role=role,arm='zr',rgb=x['rgb'],tokens=len(frame)-14,
                    header=14,body=len(frame)-14,frame=len(frame),table=0,tail_bits=0,sha=sha(f)))
        physical_rows=inspect_rows(i,role,grid)
        physical.extend(physical_rows)
        def tot(k):
            return sum(q[k] for q in physical_rows)
        assert tot('actions')==len(frame)-14==N-tot('zeros')+2*sum(stats.values())
        assert tot('runs')==sum(stats.values())
        assert N-tot('actions')==tot('saving')-tot('isolated')
        assert tot('maximum')<=4608 and tot('minimum')>=192
        for n in range(1,33):
            hist.append(dict(i=i,role=role,length=n,count=stats[n],net=stats[n]*(n-2)))
        result.append(dict(i=i,role=role,rgb=x['rgb'],scan=sha256(scan).hexdigest(),sha=sha(f),
            **{k:tot(k) for k in ('zeros','runs','isolated','neutral','saving','actions','minimum','maximum','expected','ends_zero')},
            nonzero=N-tot('zeros'),length_slots=tot('runs'),leads=tot('runs'),
            escapes_end=sum(q['ends_zero'] for q in physical_rows),maxrun=max(stats,default=0)))
    assert len(set(x['rgb'] for x in result))==100
    tables={'images':result,'lines':physical,'runs':hist,'packages':packages}
    for k,d in tables.items():
        table(out/(k+'.csv'),d)
    save(out/'wire.json',dict(n=100,failed=0,matched_archives=200,manifest=LOCK,protocol=RULE,
        reader=sha(reader.__file__),old_reader=sha(previous.__file__),formula=sha(med.__file__),
        tables={k:sha(out/(k+'.csv')) for k in tables},updates=0,formal=False))
    print('100 RGB8 / 300 frames. fit/dev count',sum(x['actions'] for x in result[:80]),
          sum(x['actions'] for x in result[80:]))


TASKS['wire']=wire



def checked(out):
    verify=origin()
    lock=read(out/'wire.json')
    assert lock['protocol']==RULE and lock['manifest']==LOCK
    check(reader.__file__,lock['reader'])
    check(previous.__file__,lock['old_reader'])
    for k,h in lock['tables'].items():
        check(out/(k+'.csv'),h)
    return verify


def bill(out):
    verify=checked(out)
    import cifar10_rect_domino as dom
    import torch
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    prior={(q['name'],q['arm']):q for q in rows(OLD/'b2.csv')}
    labels={(int(q['i']),q['arm']):q for q in rows(out/'packages.csv')}
    details={int(q['i']):q for q in rows(out/'images.csv')}
    jobs=[]
    terms=[]
    perfile=[]
    seen=set()
    for k,q in enumerate(x for x in prior.values() if x['arm']=='med'):
        guard()
        pair=[int(q[key]) for key in ('left','right')]
        name,role=q['name'],q['role']
        assert name==role+str(k) and all((i<80)==(role=='fit') for i in pair)
        assert len(set(pair))==2 and not seen.intersection(pair)
        seen.update(pair)
        for arm,v in COLS.items():
            files=[labels[i,arm] for i in pair]
            lengths=[int(x['tokens']) for x in files]
            z=dom.shape_rows(pair,role,k,arm,*lengths,v)
            if arm!='zr':
                assert all(str(val)==prior[name,arm][key] for key,val in z.items())
                f=OLD/f'{name}-global-{arm}.json'
                verify(f)
                real=read(f)
                assert real['executed'] and real['indices']==pair
                assert sum(x['flop'] for x in real['matmul'])==z['total']
                assert max(x['bytes'] for x in real['peaks'].values())==z['peak']
            for i,item,l in zip(pair,files,lengths):
                singleton=dom.att.paid(1,l,v,'global')
                perfile.append(dict(**item,name=name,batch_L=z['L'],V=v,paid=z['L'],
                          pad=z['L']-l,logits=z['L']*v,head=z['head']//2,total=z['total']//2,
                          no_pad=singleton['total'],pad_cost=z['total']//2-singleton['total']))
            z['nopad']=sum(x['no_pad'] for x in perfile[-2:])
            z['extra_pad']=z['total']-z['nopad']
            z['logits']=z['paid']*v
            z['interactions']=z['qk']+z['av']
            jobs.append(z)
        zz=jobs[-1]
        line=dict(name=name,role=role,left=pair[0],right=pair[1],real=zz['total'])
        for col in ('minimum','maximum'):
            sizes=[int(details[i][col]) for i in pair]
            line[col]=dom.att.paid(2,max(sizes),256,'global')['total']
        assert line['minimum']<=line['real']<=line['maximum']
        line['med']=jobs[-3]['total']
        line['hv']=jobs[-2]['total']
        terms.append(line)
    assert seen==set(range(100))
    summary=[]
    for role in ('fit','dev'):
        for arm,v in COLS.items():
            group=[x for x in jobs if x['role']==role and x['arm']==arm]
            files=[x for x in perfile if x['role']==role and x['arm']==arm]
            heaviest=max(group,key=lambda x:x['peak'])
            q=dict(role=role,arm=arm,V=v,images=len(files),batches=len(group),heaviest=heaviest['name'],
                   maxL=heaviest['L'],peak=heaviest['peak'])
            for col in ('paid','active','pad','total','nopad','extra_pad','head','qkv','project',
                        'expand','contract','qk','av','interactions','logits'):
                q[col]=sum(x[col] for x in group)
            for col in ('body','header','frame','tail_bits'):
                q[col]=sum(int(x[col]) for x in files)
            q['table']=int(files[0]['table'])
            q['shared']=q['frame']+q['table']
            q['private']=q['frame']+len(files)*q['table']
            assert q['active']==sum(int(x['tokens']) for x in files)
            assert q['paid']==q['active']+q['pad']
            if arm!='zr':
                old=next(x for x in rows(OLD/'summary.csv') if x['arm']==arm and x['role']==role)
                assert all(int(old[key])==q[key] for key in ('active','paid','pad','peak','total','shared','private'))
            print(role,arm,q['paid'],q['total'],q['peak'],q['shared'],q['heaviest'])
            summary.append(q)
    tables=dict(b2=jobs,positions=perfile,summary=summary,bounds=terms)
    for k,arr in tables.items():
        table(out/(k+'.csv'),arr)
    base,hv,new=summary[-3:]
    gate=dict(work=100*new['total']<=95*base['total'],peak=new['peak']<=base['peak'])
    save(out/'bill.json',dict(tables={k:sha(out/(k+'.csv')) for k in tables},source=sha(out/'wire.json'),
         cost=sha(dom.att.__file__),selector=sha(dom.__file__),peak_formula=sha(dom.rect.__file__),
         dev=gate,vs_med=new['total']/base['total']-1,vs_hv=new['total']/hv['total']-1,updates=0,
         gate_threshold=.05,formula_only=True))


TASKS['bill']=bill


def billed(out):
    verify=checked(out)
    j=read(out/'bill.json')
    check(out/'wire.json',j['source'])
    for k,v in j['tables'].items():
        check(out/(k+'.csv'),v)
    return verify


def probe(out):
    verify=billed(out)
    from unittest.mock import patch
    import torch
    import cifar10_attention_cross as att
    import gc
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized()
    check(att.__file__,read(out/'bill.json')['cost'])
    tests=[]
    root=out/'static'
    root.mkdir()
    logs=[]
    for z in rows(out/'summary.csv'):
        if z['arm']!='zr':
            continue
        name=z['heaviest']
        q=next(x for x in rows(out/'b2.csv') if x['name']==name and x['arm']=='zr')
        pair=[int(q[k]) for k in ('left','right')]
        batch={}
        for i in pair:
            f=out/'wire'/f'{i}.zr'
            check(f,rows(out/'images.csv')[i]['sha'])
            data=f.read_bytes()
            assert reader.read_frame(data)==(out/'rgb'/f'{i}.rgb').read_bytes()
            y=np.frombuffer(data[14:],dtype='u1').astype('<u2')
            # Pure shape probe: no target-derived visibility mask and no fitted model.
            x=np.random.default_rng([131217,i,256]).integers(256,size=len(y)).astype('<u2')
            batch['zr'+str(i)]=y
            batch['zr_input'+str(i)]=x
        att.archive(root/(name+'.npz'),batch)
        guard()
        gc.collect()
        with patch.dict(att.ARMS,{'zr':256},clear=True):
            rec=att.experiment(root,batch,name,pair,'global','zr')
        if not rec['executed']:
            raise MemoryError('reserve')
        assert all(int(q[key])==v for key,v in rec['specs'].items())
        peak=max(a['bytes'] for a in rec['peaks'].values())
        assert peak==int(q['peak']) and rec['active']==int(q['active'])
        for arm in ('med','med_hv','zr'):
            other=next(x for x in rows(out/'b2.csv') if x['name']==name and x['arm']==arm)
            path=(root if arm=='zr' else OLD)/f'{name}-global-{arm}.json'
            if arm!='zr':
                verify(path)
            snap=read(path)
            assert rec['trunk_hash']==snap['trunk_hash']
            tests.append(dict(name=name,arm=arm,shape=[2,int(other['L']),int(other['V'])],trunk=rec['trunk_hash'],
                       recorded=arm!='zr',peak=int(other['peak']),flop=int(other['total']),sha=sha(path)))
            for op in snap['matmul']:
                logs.append(dict(name=name,arm=arm,**op))
    assert len(tests)==6 and len(logs)==6*21
    table(out/'probe_matrices.csv',logs)
    save(out/'probe.json',dict(records=tests,updates=0,fresh=2,archived=4,source=sha(out/'bill.json'),
        kind='shape only, all x random, no optimizer or generation quality',matrices=sha(out/'probe_matrices.csv')))


TASKS['probe']=probe



class Cursor:
    """First free 2x2-scan address. Length is a second paid action at the same address."""
    def __init__(self,k=0):
        if not 0<=k<=16:
            raise ValueError('band')
        self.at=self.written=BAND*k
        self.occupied=bytearray(N)
        self.next_nonzero=bytearray(N)
        self.values=bytearray(N)
        self.need=False
        self.count=0

    def allowed(self):
        if self.at>=N:
            raise ValueError('past EOS')
        j=ORDER[self.at]
        if self.need:
            return 0,32-j//3%32
        return self.next_nonzero[j],256

    def take(self,t):
        lo,hi=self.allowed()
        if type(t) is not int or not lo<=t<hi:
            raise ValueError('illegal action')
        j=ORDER[self.at]
        self.count+=1
        if not self.need and t==0:
            self.need=True
            return
        length=t+1 if self.need else 1
        if self.need and j//3%32+length<32:
            self.next_nonzero[j+length*3]=1
        for loc in range(j,j+length*3,3):
            if self.occupied[loc] or loc//96!=j//96:
                raise ValueError('spill')
            self.occupied[loc]=1
            self.values[loc]=0 if self.need else t
        self.need=False
        self.written+=length
        while self.at<N and self.occupied[ORDER[self.at]]:
            self.at+=1

    def finish(self):
        if self.need or self.written!=N or self.at!=N or not all(self.occupied):
            raise ValueError('not full')
        return bytes(self.values)


def replay(data):
    c=Cursor()
    fields=[]
    for t in data:
        lo,hi=c.allowed()
        at=c.at
        need=c.need
        c.take(t)
        fields.append((at,need,lo,hi,t,c.at,c.written))
    residual=c.finish()
    assert residual==reader.unpack(data)
    return np.array(fields,np.int32),residual


def test_grammar(out):
    import itertools
    verify=billed(out)
    # Exhaust length distributions with integer multiplicity. Shapes count bytes, not raster pixels.
    # State A = arbitrary first symbol, F = nonzero only. After an introducer only the length is legal.
    counts={0:Counter({0:1})}
    summary=[]
    for width in range(1,33):
        by_size=Counter({n+1:m*255 for n,m in counts[width-1].items()})
        for length in range(1,width+1):
            if length==width:
                by_size[2]+=1
            else:
                for n,m in counts[width-length-1].items():
                    by_size[n+3]+=255*m
        assert sum(by_size.values())==256**width
        counts[width]=by_size
        assert max(by_size)==width+(width+1)//2
        if width<=12:
            literal=Counter()
            for line in itertools.product((0,1),repeat=width):
                size=sum(2 if k==0 else len(list(it)) for k,it in itertools.groupby(line))
                literal[size]+=255**sum(line)
            assert literal==by_size
        for n,m in sorted(by_size.items()):
            summary.append(dict(width=width,slots=n,sources=m,exhausted_binary=width<=12))
    table(out/'row_counts.csv',summary)
    fixtures=out/'fixtures'
    fixtures.mkdir()
    samples={}
    for typ in ('zeros','ones','odd','even','last','first','split','tail'):
        v=np.ones((32,32,3),np.uint8)
        if typ=='zeros':
            v.fill(0)
        if typ=='odd':
            v[:,1::2]=0
        if typ=='even':
            v[:,0::2]=0
        if typ=='last':
            v[-1,-1,-1]=0
        if typ=='first':
            v[0,0,0]=0
        if typ=='split':
            v[0,:3:2,0]=0
        if typ=='tail':
            v[-1,:,2]=0
        f,_=encode(v)
        blob(fixtures/(typ+'.zr'),f)
        trace,g=replay(f[14:])
        assert g==v.tobytes() and reader.read_frame(f)==previous.inverse_med(g)
        samples[typ]=len(trace)
    assert samples==dict(zeros=192,ones=3072,odd=4608,even=4608,last=3073,first=3073,
                          split=3074,tail=3042)
    failures=[]
    def reject(name,fn,*args):
        try:
            fn(*args)
        except ValueError as e:
            failures.append(dict(case=name,reason=str(e)))
            return
        raise AssertionError(name)
    one=(fixtures/'ones.zr').read_bytes()
    end=(fixtures/'last.zr').read_bytes()
    # Corrupt with a matching byte count, so the grammar itself has to reject.
    malformed={
        'lead_eof':end[14:-1], 'length_cross':end[14:-1]+bytes([1]),
        'too_large':b'\0\x20'+one[16:], 'too_long_class':b'\0\xff'+one[16:],
        'underfill':one[14:-1], 'trailing':one[14:]+b'\x01',
        'two_adjacent_zero_runs':b'\0\0\1\1\0\0'+one[18:]}
    for label,data in malformed.items():
        bad=pack(data)
        blob(fixtures/('bad-'+label+'.zr'),bad)
        reject(label,reader.read_frame,bad)
        reject('prefix_'+label,replay,data)
    reject('short_header',reader.read_frame,one[:11])
    reject('tag',reader.read_frame,b'ZR02'+one[4:])
    reject('geometry',reader.read_frame,one[:4]+b'\x1f'+one[5:])
    reject('flag',reader.read_frame,one[:8]+b'\1'+one[9:])
    reject('bits',reader.read_frame,one[:9]+b'\7'+one[10:])
    reject('too_many',reader.read_frame,struct.pack('<4sHHBBI',b'ZR01',32,32,0,8,4609)+bytes(4609))
    reject('past_canvas',Cursor(16).take,1)
    for x in (-1,256,False,1.0):
        reject('not_byte_'+str(x),Cursor().take,x)
    for i in range(len(end)):
        try:
            reader.read_frame(end[:i])
        except ValueError:
            continue
        raise AssertionError('truncated frame accepted')
    # Audit all real actions in the model's forward grammar, retaining liveness and legality by step.
    visits=[]
    packed={}
    for row in rows(out/'images.csv'):
        i=int(row['i'])
        f=out/'wire'/f'{i}.zr'
        check(f,row['sha'])
        trace,g=replay(f.read_bytes()[14:])
        assert previous.inverse_med(g)==(out/'rgb'/f'{i}.rgb').read_bytes()
        assert len(trace)==int(row['actions'])
        assert trace[:,1].sum()==int(row['runs'])
        assert trace[:,0].min()==0 and trace[-1,-1]==3072
        packed[str(i)]=trace.astype('<u2')
        for k in range(16):
            x=trace[trace[:,0]//BAND==k]
            n=len(x)
            assert n>=12 and n<=288 and x[-1,6]==(k+1)*192
            legal=x[:,3]-x[:,2]
            assert np.min(legal)>=1
            visits.append(dict(i=i,role=row['role'],k=k,n=n,lengths=int(x[:,1].sum()),
                     forced_nonzero=int(x[:,2].sum()),legal=int(legal.sum()),masked=int(n*256-legal.sum()),
                     singleton=int((legal==1).sum()),first=int(x[0,0]),last=int(x[-1,0])))
    with (out/'prefix.npz').open('xb') as s:
        np.savez_compressed(s,**packed)
    table(out/'prefix.csv',visits)
    table(out/'reject.csv',failures)
    save(out/'grammar.json',dict(coverage=len(visits),actions=sum(x['n'] for x in visits),samples=samples,
             prefix_sha=sha(out/'prefix.npz'),trace=['scan_index','length_context','lo','hi_exclusive','action',
             'scan_after','filled'],rejected=len(failures),cutoffs=len(end),enumerated=2**13-2,
             max_frame_slots=max(counts[32])*96,min_frame_slots=min(counts[32])*96,updates=0))
    print(read(out/'grammar.json'))


TASKS['grammar']=test_grammar



DRAW_LOCK='e5eb68dad298c113a287cda21f101e8fd4c442dac06e71a6c58b0b765a2c450e'


def check_draw():
    check(DRAW.parent/'manifest.json',DRAW_LOCK)
    hashes=read(DRAW.parent/'manifest.json')['artifacts']
    def verified(f):
        check(DRAW/f,hashes['run-r01/'+f])
    for f in ('public.json','med.prior','med.dict'):
        verified(f)
    return verified


def build_input(key,k,prefix,cdf):
    # This function has no image or target length argument. A later band is always a new row.
    if set(key)!={'identity','flow_seed','constraint_seed'} or not 0<=k<16:
        raise ValueError('nonpublic fields')
    a=k*BAND
    b=a+BAND
    raw=np.random.default_rng([key['flow_seed'],k,0,0]).random(N)
    second=np.random.default_rng([key['flow_seed'],k,1,0]).random(N)
    query=np.column_stack((raw[a:b],second[a:b]))
    x=[t for pos,t,m in prefix]
    pos=[i for i,t,m in prefix]
    mark=[3*m for i,t,m in prefix]
    if any(i>=a for i in pos):
        raise ValueError('future address')
    x.extend((query.ravel()*256).astype('i4').tolist())
    pos.extend(np.repeat(np.arange(a,b),2).tolist())
    mark.extend([1,4]*BAND)
    suffix=cdf.searchsorted(raw[b:]*cdf[-1],side='right').astype('u1')
    # Recut actual provisional MED noise. Suffix always starts at an independent two-row boundary.
    grid=np.ones(N,dtype='u1')
    grid[list(ORDER[b:])]=suffix
    packet=encode(grid.reshape(32,32,3))[0][14+b:]
    mock=Cursor(k+1)
    for t in packet:
        x.append(t)
        pos.append(mock.at)
        mark.append(5 if mock.need else 2)
        mock.take(t)
    assert mock.at==N and not mock.need and mock.written==N
    assert np.array_equal(np.frombuffer(mock.values,'u1')[list(ORDER[b:])],suffix)
    assert len(x)==len(mark)==len(pos)==len(prefix)+BAND*2+len(packet)<=4704
    return dict(x=np.asarray(x,'<u2'),pos=np.asarray(pos,'<u2'),mark=np.asarray(mark,'u1'),
                k=np.array(k,'i4')),suffix


def sample_actions(c,prefix,key,k,logits,select):
    # Pre-indexed draws. No action can read an uncommitted target, even for a forced length.
    rngs=[np.random.default_rng([key['constraint_seed'],k,j,1]).random(BAND) for j in (0,1)]
    a=k*BAND
    b=a+BAND
    if c.at!=a or c.written!=a or c.need:
        raise ValueError('incomplete prefix')
    begin=len(prefix)
    draws=[]
    while c.at<b:
        idx,mode=c.at,int(c.need)
        lower,upper=c.allowed()
        row=begin+(idx-a)*2+mode
        u=float(rngs[mode][idx-a])
        token,lo,hi,_,_=select(logits[row].astype(np.float64),np.arange(lower,upper),u)
        if not lo<=u<hi:
            raise ValueError('unresolved CDF')
        c.take(token)
        prefix.append((idx,token,mode))
        draws.append([idx,row,mode,token,u,float(lo),float(hi),c.written,c.at,lower,upper])
    if c.at!=b or c.written!=b or c.need or not 12<=len(draws)<=288:
        raise ValueError('band did not close')
    return np.array(draws,dtype='f8')


def roll(keys,model,cdf,base):
    actions=[[],[]]
    cursors=[Cursor(),Cursor()]
    proof=[{},{}]
    calls=[]
    steps=[]
    for k in range(16):
        guard()
        start=perf_counter()
        built=[build_input(keys[i],k,actions[i],cdf) for i in range(2)]
        states=[x[0] for x in built]
        batch=base.flow.tensors(states,256)
        L=batch[0].shape[1]
        base.flow.safety(L,2,256)
        log=base.net.Ledger()
        log.track('weights',list(model.parameters()))
        log.track('input',batch)
        before=perf_counter()
        with log:
            output=base.flow.forward(model,*batch)
        after=perf_counter()
        scores=output.numpy()
        assert scores.shape==(2,L,256)
        for i in range(2):
            for j in range(0,L,128):
                assert np.isfinite(scores[i,j:j+128]).all()
        boundary=perf_counter()
        selected=[sample_actions(cursors[i],actions[i],keys[i],k,scores[i],base.draw.draw) for i in range(2)]
        finish=perf_counter()
        rec=base.flow.executed(log,2,L,256,False)
        rec.update(k=k,L=L,first=len(states[0]['x']),second=len(states[1]['x']),
              pad=abs(len(states[0]['x'])-len(states[1]['x'])),state_s=before-start,net_s=after-before,
              scan_s=boundary-after,place_s=finish-boundary,events=log.history,logits=base.net.digest(scores))
        calls.append(rec)
        for i,z in enumerate(selected):
            state=states[i]
            n=len(state['x'])
            for col in ('x','pos','mark'):
                proof[i][f'{k}_{col}']=state[col]
            proof[i][f'{k}_chosen']=z
            proof[i][f'{k}_scores']=scores[i,z[:,1].astype(int)].copy()
            proof[i][f'{k}_suffix']=built[i][1]
            proof[i][f'{k}_occupied']=np.frombuffer(bytes(cursors[i].occupied),'u1')
            m=state['mark']%3
            prev,current,aux=np.bincount(m,minlength=3).tolist()
            assert prev+len(z)==len(actions[i]) and current==2*BAND
            assert len(np.unique(z[:,1]))==len(z) and (state['pos'][z[:,1].astype(int)]==z[:,0]).all()
            assert (state['mark'][z[:,1].astype(int)]==1+3*z[:,2]).all()
            lens=int(z[:,2].sum())
            assert lens==int(((z[:,2]==0)&(z[:,3]==0)).sum())
            num_legal=int((z[:,10]-z[:,9]).sum())
            steps.append(dict(i=i,k=k,identity=keys[i]['identity'],active=n,pad=L-n,paid=L,
                              committed=len(actions[i]),written=cursors[i].written,known=prev,
                              query=current,unused=current-len(z),future=aux,taken=len(z),
                              leads=lens,lengths=lens,nonzero=len(z)-2*lens,
                              forced_nonzero=int(z[:,9].sum()),singleton=int((z[:,10]==1).sum()),
                              legal=num_legal,removed=len(z)*256-num_legal,
                              draw_u=2*BAND,draw_used=len(z),noise_u=2*N,
                              noise_used=2*BAND+len(built[i][1]),done=int(cursors[i].at==N)))
        del states,output,scores,batch,log,selected,built
    result=[]
    for i,c in enumerate(cursors):
        residual=c.finish()
        frame=pack([t for a,t,m in actions[i]])
        assert frame==encode(np.frombuffer(residual,'u1').reshape(32,32,3))[0]
        rgb=reader.read_frame(frame)
        assert previous.inverse_med(residual)==rgb
        result.append((frame,rgb))
    return calls,steps,proof,result


def dynamic(out):
    # Only the old zero-step MED public assets are loaded before the first forward.
    import torch
    import cifar10_med_domino_draw as base
    from PIL import Image
    torch.set_num_threads(1)
    base.guard()
    verified=check_draw()
    cfg=base.public(DRAW)
    keys=cfg['roster'][:2]
    assert keys==[dict(identity=f'med-byte-flow-{i:02}',flow_seed=386000000+i,constraint_seed=386000100+i)
                  for i in range(2)]
    a=base.assets(DRAW,'med',cfg)
    assert not any(p.requires_grad for p in a.model.parameters()) and a.v==256
    assert cfg['seed']==291203
    # Refuse any file open during the entire in-memory roll, including model inputs.
    # Resolve lazy imports before this point without requesting network execution.
    from torch.multiprocessing.reductions import StorageWeakRef
    np.random.default_rng([0,0])
    torch.set_grad_enabled(False)
    folder=out/'dynamic'
    folder.mkdir()
    gate={'on':False}
    def audit(event,args):
        if gate['on'] and event=='open':
            raise RuntimeError('file read or write inside no-answer block: '+str(args[0]))
    sys.addaudithook(audit)
    try:
        gate['on']=True
        calls,steps,proof,result=roll(keys,a.model,a.cdf[1],base)
    except Exception as e:
        gate['on']=False
        save(folder/'failure.json',dict(reason=repr(e),planned=2,complete=0))
        raise
    finally:
        gate['on']=False
    assert base.freeze_weights(a.model)==cfg['init']['med']
    save(folder/'calls.json',calls)
    table(folder/'steps.csv',steps)
    images=[]
    for i,(frame,rgb) in enumerate(result):
        blob(folder/f'{i}.zr',frame)
        blob(folder/f'{i}.rgb',rgb)
        Image.frombytes('RGB',(32,32),rgb).save(folder/f'{i}.png')
        assert Image.open(folder/f'{i}.png').tobytes()==rgb==reader.read_frame((folder/f'{i}.zr').read_bytes())
        base.net.archive(folder/f'{i}.npz',proof[i])
        images.append(dict(i=i,key=keys[i],n=len(frame)-14,wire=sha(folder/f'{i}.zr'),
                      rgb=sha(folder/f'{i}.rgb'),proof=sha(folder/f'{i}.npz')))
    # Old outputs are opened only after closing and writing both new RGB8 images.
    records=[]
    for arm in ('med','med_hv','zr'):
        if arm=='zr':
            rr=calls
            tracks=steps
        else:
            path=f'draw/0.{arm}.json'
            verified(path)
            prior=read(DRAW/path)
            assert prior['keys']==keys and prior['nfe']==16
            rr=prior['calls']
            tracks=prior['steps']
            for i in range(2):
                verified(f'draw/{i}.{arm}.wire')
                verified(f'draw/{i}.{arm}.rgb')
                oldrgb=(DRAW/'draw'/f'{i}.{arm}.rgb').read_bytes()
                wire=(DRAW/'draw'/f'{i}.{arm}.wire').read_bytes()
                book=(DRAW/'med.dict').read_bytes() if arm=='med_hv' else b''
                assert list(previous.read_archive(BytesIO(book+wire)))==[oldrgb]
                if arm=='med':
                    verified(f'draw/{i}.med.npz')
                    with np.load(DRAW/'draw'/f'{i}.med.npz') as data:
                        for k in range(16):
                            old=data[f'{k}_x']
                            x=proof[i][f'{k}_x']
                            mark=proof[i][f'{k}_mark']
                            assert np.array_equal(proof[i][f'{k}_suffix'],old[(k+1)*BAND:])
                            assert np.array_equal(x[mark==1],old[k*BAND:(k+1)*BAND])
        assert len(rr)==16 and len(tracks)==32
        for call in rr:
            assert len(call['matrices'])==7 and call['work']==sum(q['flop'] for q in call['matrices'])
            assert call['peak']==max(x['live'] for x in call['events'])
        rec=dict(arm=arm,fresh=arm=='zr',calls=len(rr),peak=max(q['peak'] for q in rr),
                 rss=max(q['rss'] for q in rr),max_L=max(q['L'] for q in rr))
        for col in ('work','head','paid','pad'):
            rec[col]=sum(q[col] for q in rr)
        for col in ('known','query','unused','future','taken','legal','removed'):
            rec[col]=sum(q[col] for q in tracks)
        assert rec['paid']==rec['known']+rec['query']+rec['future']+rec['pad']
        assert rec['taken']+rec['unused']==rec['query']
        records.append(rec)
        print(rec)
    table(folder/'comparison.csv',records)
    natural,hv,new=records
    save(folder/'panel.json',dict(roster=keys,updates=0,trained=False,formal=False,seed=cfg['seed'],
           nfe=16,denominator=2,failed=0,protocol=RULE,weights=cfg['init']['med'],med_prior=cfg['prior']['med'],
           no_open_during_roll=True,draw_source=DRAW_LOCK,images=images,
           chosen=['index','row','mode','id','u','lo','hi','filled','next','allowed_start','allowed_stop'],
           marks={'0,3':'prefix','1,4':'query','2,5':'provisional','3-5':'length'},
           compare=records,work_gate=100*new['work']<=95*natural['work'],peak_gate=new['peak']<=natural['peak']))


TASKS['dynamic']=dynamic



def run_counts(w,z):
    from math import comb
    if z==0:
        return {0:1}
    return {runs:comb(z-1,runs-1)*comb(w-z+1,runs) for runs in range(1,min(z,w-z+1)+1)}


def matrix(n,v=256,training=True):
    # Per item. For a padded batch pass n=L once per member.
    return (3 if training else 1)*(2*24*(12*24+v)*n+4*24*n*n)


def arrangements(lines):
    # Exact integer weights throughout, including maxima with ties.
    from math import comb
    poly=[1]
    denom=1
    letters=0
    for z in sorted(int(x['zeros']) for x in lines):
        letters+=32-z
        q=run_counts(32,z)
        denom*=comb(32,z)
        if z:
            nxt=[0]*(len(poly)+max(q))
            for n,t in q.items():
                for j,val in enumerate(poly):
                    nxt[j+n]+=t*val
            poly=nxt
    pmf={letters+2*r:t for r,t in enumerate(poly) if t}
    assert sum(pmf.values())==denom
    assert min(pmf)==sum(int(x['minimum']) for x in lines)
    assert max(pmf)==sum(int(x['maximum']) for x in lines)
    assert sum(n*t*32 for n,t in pmf.items())==denom*sum(round(32*float(x['expected'])) for x in lines)
    return pmf


def max_weights(a,b):
    ca=cb=0
    for l in sorted(set(a)|set(b)):
        t=ca*cb
        ca+=a.get(l,0)
        cb+=b.get(l,0)
        yield l,ca*cb-t


def marginals(out):
    from math import comb
    from collections import defaultdict
    from fractions import Fraction
    billed(out)
    meta=read(out/'grammar.json')
    check(out/'prefix.npz',meta['prefix_sha'])
    groups=defaultdict(list)
    for line in rows(out/'lines.csv'):
        groups[int(line['i'])].append(line)
    # Every binary row up to length 12, now stratified by both ones and run counts.
    for width in range(1,13):
        direct=Counter()
        for value in range(2**width):
            bits=bin(value)[2:].zfill(width)
            direct[bits.count('0'),('1'+bits).count('10')]+=1
        for z in range(width+1):
            exact=run_counts(width,z)
            assert sum(exact.values())==comb(width,z)
            assert {p:q for (zz,p),q in direct.items() if zz==z}==exact
    assert len(groups)==100 and all(len(s)==96 for s in groups.values())
    images=rows(out/'images.csv')
    jobs=[x for x in rows(out/'b2.csv') if x['arm']=='zr']
    totals={(x['role'],x['arm']):x for x in rows(out/'summary.csv')}
    pairs=[]
    bounds=[]
    paths=[]
    for row in jobs:
        guard()
        i,j=(int(row[k]) for k in ('left','right'))
        assert [int(images[t]['i']) for t in (i,j)]==[i,j]
        pmf1,pmf2=arrangements(groups[i]),arrangements(groups[j])
        left=sum(pmf1.values())
        right=sum(pmf2.values())
        counts=dict(max_weights(pmf1,pmf2))
        norm=left*right
        assert sum(counts.values())==norm
        dist={l:t for l,t in counts.items() if t}
        ex=sum(l*t for l,t in dist.items())
        cf=sum(2*matrix(l)*t for l,t in dist.items())
        assert 2*matrix(int(row['L']))==int(row['total'])
        free=max(int(images[t]['nonzero']) for t in (i,j))
        known=next(x for x in rows(out/'bounds.csv') if x['name']==row['name'])
        assert 2*matrix(min(dist))==int(known['minimum'])
        assert 2*matrix(max(dist))==int(known['maximum'])
        sample=dict(name=row['name'],role=row['role'],left=i,right=j,real=int(row['L']),
                    real_work=int(row['total']),expected_L=ex/norm,expected_work=cf/norm,
                    free_zero_L=free,free_zero_work=2*matrix(free),
                    bound_min=2*matrix(min(dist)),bound_max=2*matrix(max(dist)))
        pairs.append(sample)
        # Save exact sums for independent verification, no Monte Carlo noise.
        paths.append(dict(name=row['name'],sum_max=str(ex),sum_work=str(cf),denominator=str(norm)))
    for role in ('fit','dev'):
        cohort=[q for q in images if q['role']==role]
        pairs_here=[q for q in pairs if q['role']==role]
        m=len(cohort)
        counts={key:sum(int(x[key]) for x in cohort) for key in
                ('zeros','runs','isolated','neutral','saving','actions','nonzero','ends_zero')}
        assert counts['actions']==m*N+counts['isolated']-counts['saving']
        hv=int(totals[role,'med_hv']['total'])
        base=int(totals[role,'med']['total'])
        assert m*matrix(N)==base
        # Convexity. At a fixed total P over m items the minimal sum is attained by floor/ceil(P/m).
        # This is optimistic even before enforcing common B2 lengths, row constraints or individual parity.
        def optimistic(P):
            q,b=divmod(P,m)
            return (m-b)*matrix(q)+b*matrix(q+1)
        lo,hi=0,m*N
        while lo+1<hi:
            mid=(lo+hi)//2
            if optimistic(mid)*100<=95*base:
                lo=mid
            else:
                hi=mid
        assert optimistic(lo)*100<=95*base<optimistic(lo+1)*100
        max_runs=(lo-counts['nonzero'])//2
        cross=Fraction(0)
        for c in range(3):
            selected=[x for rs in groups.values() for x in rs if x['role']==role and int(x['c'])==c]
            row_sums={k:sum(int(x[k]) for x in selected) for k in
                      ('zeros','runs','isolated','neutral','saving','actions','minimum','maximum')}
            expectation=sum(Fraction(x['expected']) for x in selected)
            cross+=expectation
            bounds.append(dict(role=role,channel=c,**row_sums,expected=float(expectation),
                         delta=row_sums['actions']-len(selected)*32,
                         clustering_saved=float(expectation)-row_sums['actions']))
        sums={k:sum(x[k] for x in pairs_here) for k in
              ('real_work','expected_work','bound_min','bound_max','free_zero_work')}
        assert sums['real_work']==int(totals[role,'zr']['total'])
        c=dict(**counts,**sums,expected_active=float(cross),
               expected_paid=2*sum(x['expected_L'] for x in pairs_here),
               train_gate_ceiling=lo,max_runs=max_runs,min_runs_to_remove=counts['runs']-max_runs,
               free_zero_no_pad=sum(matrix(int(x['nonzero'])) for x in cohort),
               longer=sum(int(x['actions'])>N for x in cohort),
               worse_B2=sum(x['real']>N for x in pairs_here),
               med=base,hv=hv,unpaid_oracle=True)
        print(role,c)
        save(out/(role+'-structure.json'),c)
    table(out/'clustering.csv',bounds)
    table(out/'paired_null.csv',pairs)
    save(out/'null_exact.json',paths)


TASKS['marginals']=marginals



def support_account(out):
    from math import isclose
    import itertools
    import numpy as np
    verified=check_draw()
    path=out/'dynamic'
    calls=read(path/'calls.json')
    steps=rows(path/'steps.csv')
    panel=read(path/'panel.json')
    before=panel['compare'][0]
    actual=panel['compare'][2]
    assert panel['no_open_during_roll'] and panel['failed']==0
    assert len(calls)==16 and len(steps)==32
    # Exact per-batch cost change from two non-padded per-item trajectories.
    # For f(n)=an+bn^2, allocate f(new)-f(old) using the common secant a+b(new+old)
    # on each of prefix, current queries, provisional suffix. Then charge B2 padding.
    terms=[]
    other=[]
    prog=[]
    for k,call in enumerate(calls):
        two=[x for x in steps if int(x['k'])==k]
        assert len(two)==2 and call['k']==k
        coef=2*24*(12*24+256)
        totals=Counter()
        for j,q in enumerate(two):
            assert int(q['i'])==j and int(q['written'])==(k+1)*192
            n=int(q['active'])
            factor=coef+4*24*(N+n)
            pref=int(q['known'])-k*BAND
            query=int(q['query'])-BAND
            aux=int(q['future'])-(15-k)*BAND
            assert n==N+pref+query+aux and n<=4704
            pad=int(q['pad'])
            assert n+pad==call['L']
            add=dict(prefix_rows=pref,query_rows=query,aux_rows=aux,pad_rows=pad,
                     prefix_work=pref*factor,query_work=query*factor,aux_work=aux*factor,
                     pad_work=matrix(n+pad,training=False)-matrix(n,training=False))
            assert sum(v for key,v in add.items() if key.endswith('_work'))==matrix(n+pad,training=False)-matrix(N,training=False)
            terms.append(dict(i=j,k=k,L=n+pad,**add))
            totals.update(add)
        # At fixed realized prefix and suffix, throw away all queried-but-unused rows post hoc.
        # This would require the forward's decisions before calling the network. No resampling.
        clairvoyant=max(int(q['active'])-int(q['unused']) for q in two)
        minimal=max(int(q['future'])+k*12+384 for q in two)
        maximal=max(int(q['future'])+k*288+384 for q in two)
        assert minimal<=call['L']<=maximal<=4704
        assert call['work']==2*matrix(call['L'],training=False)
        other.append(dict(k=k,actual_L=call['L'],actual=call['work'],oracle_L=clairvoyant,
            oracle_work=2*matrix(clairvoyant,training=False),min_L=minimal,max_L=maximal,
            min_work=2*matrix(minimal,training=False),max_work=2*matrix(maximal,training=False),
            fixed_upper=2*matrix(4704,training=False),**totals))
    table(out/'increment.csv',terms)
    table(out/'step_bounds.csv',other)
    dyn={k:sum(x[k] for x in other) for k in other[0] if not(k.endswith('_L') or k=='k')}
    assert dyn['actual']==actual['work']
    assert sum(dyn[k] for k in ('prefix_work','query_work','aux_work','pad_work'))==actual['work']-before['work']
    assert sum(dyn[k] for k in ('prefix_rows','query_rows','aux_rows','pad_rows'))==actual['paid']-before['paid']
    assert other[0]['min_L']==other[0]['max_L']==calls[0]['L']==actual['max_L']
    # Check prefixes in memory. Change all unfinished bytes, re-cut, and rebuild inputs from the two
    # equal prefixes. A full band boundary is also a physical row boundary, including between channels.
    cdf=np.frombuffer((DRAW/'med.prior').read_bytes(),dtype='<u4').cumsum(dtype=np.int64)
    for i,key in enumerate(panel['roster']):
        f=(path/f'{i}.zr').read_bytes()
        g=reader.unpack(f[14:])
        event,back=replay(f[14:])
        assert g==back
        for k in range(16):
            fake=bytearray(g)
            for j in ORDER[k*BAND:]:
                fake[j]^=255
            assert sum(x!=y for x,y in zip(g,fake))==N-k*BAND
            changed=encode(np.frombuffer(fake,'u1').reshape(32,32,3))[0]
            perturbed,_=replay(changed[14:])
            observed=event[event[:,0]<k*BAND]
            altered=perturbed[perturbed[:,0]<k*BAND]
            assert np.array_equal(observed,altered)
            prefix=[(int(q[0]),int(q[4]),int(q[1])) for q in altered]
            inp,suff=build_input(key,k,prefix,cdf)
            with np.load(path/f'{i}.npz') as saved:
                for field in ('x','mark','pos'):
                    assert np.array_equal(inp[field],saved[f'{k}_{field}'])
                assert np.array_equal(suff,saved[f'{k}_suffix'])
            prog.append(dict(i=i,k=k,changed=N-k*BAND,observed_actions=len(observed),changed_frame=len(changed),
                     original_frame=len(f),x=sha256(inp['x'].tobytes()).hexdigest(),positions=sha256(inp['pos'].tobytes()).hexdigest(),
                     mark=sha256(inp['mark'].tobytes()).hexdigest(),verified=True))
    table(out/'unseen.csv',prog)
    cases=[]
    unknown=dict(panel['roster'][0],answer_length=len(event))
    try:
        build_input(unknown,0,[],cdf)
    except ValueError:
        cases.append('length injection')
    try:
        build_input(panel['roster'][0],1,[(192,132,0)],cdf)
    except ValueError:
        cases.append('current byte injection')
    assert len(cases)==2
    # Compare stage counts. No new draw. H/L masks cover the entire target support.
    grammar=read(out/'grammar.json')
    check(out/'prefix.npz',grammar['prefix_sha'])
    diagnostics=[]
    with np.load(out/'prefix.npz') as real:
        for role in ('fit','dev','engineering'):
            if role=='engineering':
                streams=[replay((path/f'{i}.zr').read_bytes()[14:])[0] for i in (0,1)]
            else:
                streams=[real[x['i']] for x in rows(out/'images.csv') if x['role']==role]
            z=np.vstack(streams)
            eligible=(z[:,1]==0)&(z[:,2]==0)
            zeros=eligible&(z[:,4]==0)
            extras=(z[:,1]==1)
            assert zeros.sum()==extras.sum()
            lengths=z[extras,4]+1
            assert (z[:,1]==0).sum()-len(lengths)+lengths.sum()==len(streams)*N
            diagnostics.append(dict(role=role,n=len(streams),actions=len(z),free=int(eligible.sum()),
                     forced=int((z[:,2]==1).sum()),lead=int(zeros.sum()),rate=float(zeros.sum()/eligible.sum()),
                     mean_run=float(lengths.mean()),zeros=int(lengths.sum()),length_slots=int(extras.sum()),
                     valid_logits=int((z[:,3]-z[:,2]).sum()),masked_logits=int(256*len(z)-(z[:,3]-z[:,2]).sum())))
    table(out/'supports.csv',diagnostics)
    receipt=dict(inputs_unchanged=len(prog),rejections=cases,feed=sha(path/'panel.json'),counts=dyn,baseline=before,
         cost_ratio=actual['work']/before['work'],peak_ratio=actual['peak']/before['peak'],
         check_notes=sha(out.parent/'checks.md'),new_model_calls=0,unseen_reference=False)
    save(out/'increments.json',receipt)
    print(dyn,diagnostics[-1],len(prog),'suffix changes without input drift')


TASKS['account']=support_account



def review(out):
    from html import escape
    billed(out)
    report=read(out/'increments.json')
    check(out/'dynamic/panel.json',report['feed'])
    current=read(out/'dynamic/panel.json')
    dev=read(out/'dev-structure.json')
    q=read(out/'bill.json')
    assert not q['dev']['work'] and not q['dev']['peak']
    assert not current['work_gate'] and not current['peak_gate']
    # Immutable record of scope and stopping condition, before making the document.
    records=['bill.json','probe.json','grammar.json','wire.json','dynamic/panel.json','increments.json',
             'fit-structure.json','dev-structure.json','clustering.csv','paired_null.csv','supports.csv']
    state=dict(protocol=RULE,inputs={f:sha(out/f) for f in records},dev=q['dev'],dynamic=
            dict(work=current['work_gate'],peak=current['peak_gate']),nominate=False,
            reason='both static gates failed, dynamic gates failed',models_trained=0,quality=False,formal=False)
    save(out/'decision.json',state)
    def link(f,label):
        assert (out/f).is_file(),f
        return f'<a href="{escape(f)}">{escape(label)}</a>'
    def row(data,t='td'):
        return '<tr>'+''.join(f'<{t}>{x}</{t}>' for x in data)+'</tr>'
    def start(s):
        return '<div class="pane"><table><thead>'+row(s.split('|'),'th')+'</thead><tbody>'
    end='</tbody></table></div>'
    page=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>零游程的成本 · CIFAR-10 已见开发</title>
<style>
body{background:#f3f5f6;color:#172b3b;font:16px/1.55 system-ui;max-width:1130px;margin:auto;padding:16px}
h1{font-size:1.65rem}h2{margin:1.7em 0 .45em;font-size:1.2rem}
.pane{overflow:auto;max-height:61vh;border-radius:7px}table{width:100%;font:14px/1.5 system-ui;font-variant-numeric:tabular-nums;text-align:right;background:white;border-spacing:0;white-space:nowrap}
td,th{padding:.42rem .6rem;border-bottom:1px solid #d8dedb}tr>:first-child{text-align:left}
th{position:sticky;top:0;background:#27465a;color:white}tr:hover{background:#f8f1da}
a{color:#145f7d}strong,.pos{color:#a43e1b}.neg{color:#056747}details{margin:14px 0}summary{font-weight:650;cursor:pointer}
.g{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(200px,1fr))}
.card{background:white;border-radius:6px;padding:14px}img{width:112px;height:112px;image-rendering:pixelated}b{font-size:1.5rem}
</style>
<h1>逐行零游程没有省下位置</h1>
<p>同 20 张开发图，256 类读出。每段零要付引导和长度各一个位置。正数表示多付。未达到节省 5% 且峰值不增的条件，停止提名。</p>''']
    page.append('<div class="g">'+''.join(f'<div class="card">{title}<br><b>{value}</b></div>' for title,value in [
          ('孤立零多付',f"+{dev['isolated']:,}"),('三连零及以上省下',f"−{dev['saving']:,}"),
          ('补齐前净增加',f"+{dev['actions']-20*N:,}"),('B2 前反向矩阵',f"{q['vs_med']:+.2%}")])+'</div>')
    names=dict(med='自然 MED',med_hv='横纵双元',zr='零游程')
    page.append('<h2>真实全图码流 · 原始批次和最长批</h2><p>G 为十亿次矩阵浮点运算。合计按全监督形状报价，零游程只实跑两档各自最重批。共享字节为全部帧加一次字典，实际文件含 14 字节帧头。</p>')
    page.append(start('样本 · 表示|头宽|有效|补齐|实付|头 G|两两 G|合计 G|显式峰 MiB|共享字节'))
    for x in rows(out/'summary.csv'):
        page.append(row([('拟合' if x['role']=='fit' else '开发')+' · '+names[x['arm']],x['V'],
             *[f'{int(x[k]):,}' for k in ('active','pad','paid')],
             *[f'{int(x[k])/1e9:.3f}' for k in ('head','interactions','total')],
             f"{int(x['peak'])/2**20:.2f}",f"{int(x['shared']):,}"]))
    page.append(end)
    page.append('<p>'+' · '.join(link(f,label) for f,label in [('summary.csv','汇总'),('b2.csv','原批次'),('positions.csv','逐图'),
       ('probe_matrices.csv','实测算子'),('reject.csv','拒收'),('paired_null.csv','固定零数的对照'),('../audit/README.md','独立复核')])+'</p>')
    images={int(x['i']):x for x in rows(out/'images.csv')}
    items={(int(x['i']),x['arm']):x for x in rows(out/'positions.csv')}
    prior='../../2026-12-13-cifar-med-domino/run-r01/'
    page.append('<h2>100 图逐字节验证</h2><p>按原 B2 顺序显示。点击动作数可取实际码流。双元还需要'+link(prior+'med.dict','共享字典')+'。RGB 链接为恢复后的 32×32×3 HWC 字节。</p>')
    for role,label in [('dev','开发 20 图'),('fit','拟合 80 图')]:
        page.append(('<details open>' if role=='dev' else '<details>')+'<summary>'+label+'</summary>')
        page.append(start('编号|批次|零数|串数|孤立零|长串省|自然|双元|游程|净增|游程补齐|付费行|游程帧 B'))
        for x in rows(out/'positions.csv'):
            if x['arm']!='zr' or x['role']!=role:
                continue
            i=int(x['i'])
            z=images[i]
            delta=int(x['tokens'])-N
            styles='pos' if delta>0 else 'neg'
            page.append(row([link(f'rgb/{i}.rgb',f'{i} RGB'),x['name'],z['zeros'],z['runs'],z['isolated'],z['saving'],
                *[link(prior+f'wire/{i}.{a}',items[i,a]['tokens']) for a in ('med','med_hv')],
                link(f'wire/{i}.zr',x['tokens']),f'<span class="{styles}">{delta:+}</span>',x['pad'],x['paid'],x['frame']]))
        page.append(end+'</details>')
    page.append('<h2>首对 16 步 · 工程端点</h2><p>相同公开随机键，原两臂复用零步。零游程使用未训练的相同 256 类读出，按语法逐步填满。没有画质评估。</p>')
    page.append(start('表示|前缀|当前查询|其中未用|辅助后缀|补齐|实付|最终动作|前向 G|峰 MiB'))
    for x in current['compare']:
        page.append(row([names[x['arm']],*[f"{x[k]:,}" for k in ('known','query','unused','future','pad','paid','taken')],
                         f"{x['work']/1e9:.3f}",f"{x['peak']/2**20:.2f}"]))
    page.append(end+'<p class="g">')
    for x in current['images']:
        i=x['i']
        page.append(f"""<span class="card"><img src="dynamic/{i}.png" alt="工程图 {i}"><br>
        {x['key']['identity']} · {x['n']} 动作<br>"""+' · '.join(link(f'dynamic/{i}.{k}',k) for k in ('zr','rgb','npz'))+'</span>')
    page.append('</p><p>逐步计费按本次前向的最长输入。下表中“删除未用查询”依赖事后结果，不能作为实测节省。</p>')
    page.append(start('步|长者|前缀增量|查询增量|后缀增量|补齐增量|实付 G|删除未用查询 G'))
    for x in rows(out/'step_bounds.csv'):
        page.append(row([int(x['k'])+1,x['actual_L'],*[f"{int(x[k]):+}" for k in ('prefix_rows','query_rows','aux_rows','pad_rows')],
                       f"{int(x['actual'])/1e9:.3f}",f"{int(x['oracle_work'])/1e9:.3f}"]))
    page.append(end+'<p>'+' · '.join(link(f,label) for f,label in [('dynamic/steps.csv','逐步'),('dynamic/calls.json','前向实录'),
          ('unseen.csv','反事实输入'),('step_bounds.csv','费用界'),('decision.json','停止条件')])+'</p></html>')
    blob(out/'review.html','\n'.join(page).encode('utf8'))
    print(state['reason'])


TASKS['review']=review

# Stage entry
if __name__=='__main__':
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    out=Path(sys.argv[1])
    print('host available',guard(),flush=True)
    check(out.parent/'protocol.md',RULE)
    TASKS[sys.argv[2]](out)
    print('finished',sys.argv[2],guard())
