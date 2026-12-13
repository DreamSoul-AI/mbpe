"""Fixed small RGB rectangles, dense ID stream and global-attention gate."""
from collections import Counter
import csv
from pathlib import Path
import struct
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_attention_cross as att
import cifar10_mosaic_codecs as pack
from cifar10_fm_visible_mask import WORDS, guard, locked, read, save, setup, sha, write_rows
from nd_bpe_incremental_probe import Index

OLD=Path('tmp/2026-12-13-cifar-attention-cross/run-r01')
N,V,K=3072,1280,1024
HEADER=struct.Struct('<4sHHBBI')
DICTIONARY=struct.Struct('<4sHH')
MODES=('linear','rect')
ADDR=pack.offset_inverse(np.arange(N),32,32)
VISIT=pack.scan(np.arange(N).reshape(32,32,3))
COORD=np.array(np.unravel_index(VISIT,(32,32,3))).T.tolist()


def neighbors(n):
    # 0 horizontal, 1 vertical. Only unit steps are needed along a merge axis.
    ends=np.full((2,N),-1,dtype=np.int32)
    ends[0,ADDR[:,:-1,:]]=ADDR[:,1:,:]
    ends[1,ADDR[:-1,:,:]]=ADDR[1:,:,:]
    step=ends[:,None,:]+np.arange(n)[None,:,None]*N
    return np.where(ends[:,None,:]<0,-1,step).reshape(2,-1)


def basis():
    return [(1,1,bytes([v])) for v in range(256)]


def combine(one,two,axis):
    h,w,first=one
    h2,w2,second=two
    if (h,w)!=(h2,w2) or (w if axis==0 else h)!=1:
        raise ValueError('shape mismatch')
    if axis:
        return 2,w,first+second
    return h,2,bytes(v for pair in zip(first,second) for v in pair)


def learn(scan):
    assert scan.shape==(80,N)
    ids=scan.ravel().tolist()
    end=neighbors(80).tolist()
    prev=[[-1]*len(ids) for _ in range(2)]
    idx=Index()
    shapes=basis()
    known=set(shapes)

    def change(d,a,inc):
        if a<0:
            return
        b=end[d][a]
        if b<0 or min(ids[a],ids[b])<0:
            return
        w=shapes[ids[a]][:2]
        if w==shapes[ids[b]][:2] and w[1-d]==1:
            idx.change((d,ids[a],ids[b]),a,inc)

    for d in range(2):
        for a,b in enumerate(end[d]):
            if b>=0:
                prev[d][b]=a
                change(d,a,1)
    rules=[]
    ledger=[]
    while len(rules)<K:
        if len(rules)%32==0:
            guard()
        key,freq=idx.best()
        if key is None or freq<2:
            raise ValueError('insufficient support for fixed table')
        d,left,right=key
        entry=combine(shapes[left],shapes[right],d)
        if entry in known:
            # Permanently skip aliases. They are excluded again if an incident edge changes.
            import heapq
            heapq.heappop(idx.heap)
            continue
        known.add(entry)
        token=len(shapes)
        shapes.append(entry)
        rules.append(key)
        hits=sorted(idx.occurrences[key])
        assert len(hits)==freq
        n=0
        for a in hits:
            b=end[d][a]
            if ids[a]!=left or ids[b]!=right:
                continue
            edges={(k,t) for k in range(2) for t in (a,b,prev[k][a],prev[k][b]) if t>=0}
            for k,t in edges:
                change(k,t,-1)
            ids[a],ids[b]=token,-1
            for k,t in edges:
                change(k,t,1)
            n+=1
        assert n>0
        ledger.append(dict(token=token,direction=d,left=left,right=right,height=entry[0],
                           width=entry[1],content=entry[2].hex(),adjacent=freq,saved=n))
    return rules,ledger,np.array(ids).reshape(80,N)


def export(path,mode,rules):
    if len(rules)!=K:
        raise ValueError('wrong rule count')
    data=DICTIONARY.pack(b'RD01' if mode=='rect' else b'LD01',256,K)
    data+=b''.join(struct.pack('<HH',a,b) for d,a,b in rules)
    if mode=='rect':
        data+=np.packbits([d for d,a,b in rules],bitorder='little').tobytes()
    with path.open('xb') as f:
        f.write(data)


def dictionary(path,mode):
    buf=path.read_bytes()
    is_rect=mode=='rect'
    if len(buf)!=8+4*K+is_rect*(K//8) or DICTIONARY.unpack_from(buf)!=(
            b'RD01' if is_rect else b'LD01',256,K):
        raise ValueError('dictionary framing')
    rules=[]
    entries=basis()
    for k in range(K):
        a,b=struct.unpack_from('<HH',buf,8+4*k)
        if max(a,b)>=256+k:
            raise ValueError('forward reference')
        d=(buf[8+4*K+k//8]>>(k%8))&1 if is_rect else 0
        rules.append((d,a,b))
        if is_rect:
            entries.append(combine(entries[a],entries[b],d))
        else:
            payload=entries[a][2]+entries[b][2]
            if len(payload)>N:
                raise ValueError('word too long')
            entries.append((1,len(payload),payload))
    if len(set(entries))!=V:
        raise ValueError('duplicate class')
    return entries,rules


def source(i,identities):
    raw=np.frombuffer((OLD/f'wire/{i}.rgbscan').read_bytes(),np.uint8)
    rgb=pack.offset_inverse(raw,32,32)
    assert raw.shape==(N,) and att.digest(rgb)==identities[i]
    return raw


def fit(out):
    assert not read(OLD/'lock.json')['formal']
    ids,book=locked()
    assert read(OLD/'lock.json')['words']==sha(WORDS)
    fit_ids=ids['fit']
    linear=[]
    words={w:i for i,w in enumerate(book[1])}
    for a,b in book[3]:
        linear.append((0,words[bytes(ord(x)-256 for x in a)],words[bytes(ord(x)-256 for x in b)]))
    export(out/'linear.dict','linear',linear)
    assert [t[2] for t in dictionary(out/'linear.dict','linear')[0]]==book[1]
    raw=np.stack([source(i,fit_ids) for i in range(80)])
    t=perf_counter()
    rules,rows,final=learn(raw)
    duration=perf_counter()-t
    export(out/'rect.dict','rect',rules)
    table,stored=dictionary(out/'rect.dict','rect')
    assert stored==rules
    write_rows(out/'rules.csv',rows)
    save(out/'lock.json',dict(fit=fit_ids,words=sha(WORDS),old=sha(OLD/'lock.json'),
        protocol=sha(out.parent/'protocol.md'),attention=sha(Path(att.__file__)),rules=sha(out/'rules.csv'),
        side={m:sha(out/f'{m}.dict') for m in MODES},shapes=dict(Counter(f'{h}x{w}' for h,w,v in table)),
        anchors=[att.digest(row.astype('<i4')) for row in final],fit_seconds=duration,
        formal=False,torch=torch.__version__,threads=torch.get_num_threads(),rss=psutil.Process().memory_info().rss))
    print('locked',len(rules),'seconds',duration,'shape counts',Counter(t[:2] for t in table))


def verify(out):
    info=read(out/'lock.json')
    assert not info['formal'] and sha(WORDS)==info['words'] and sha(OLD/'lock.json')==info['old']
    assert info['protocol']==sha(out.parent/'protocol.md') and info['attention']==sha(Path(att.__file__))
    assert info['rules']==sha(out/'rules.csv')
    for m,h in info['side'].items():
        assert sha(out/f'{m}.dict')==h
    return info


def apply_rules(rows,rules):
    ids=rows.astype(np.int32).ravel()
    step=neighbors(len(rows))
    for token,(d,a,b) in enumerate(rules,256):
        start=np.flatnonzero(ids==a)
        to=step[d,start]
        for x,y in zip(start[(to>=0)&(ids[to]==b)],to[(to>=0)&(ids[to]==b)]):
            if ids[x]==a and ids[y]==b:
                ids[x],ids[y]=token,-1
    return ids.reshape(-1,N)


def frame(tokens,mode):
    return HEADER.pack(b'R2D1' if mode=='rect' else b'MBP1',32,32,0,11,len(tokens))+pack.pack(tokens)


def decode(data,mode,table):
    if len(data)<HEADER.size:
        raise ValueError('truncated header')
    magic,h,w,flag,bits,n=HEADER.unpack_from(data)
    if (magic,h,w,flag,bits)!=(b'R2D1' if mode=='rect' else b'MBP1',32,32,0,11) or not 1<=n<=N:
        raise ValueError('frame metadata')
    tokens=pack.unpack(data[HEADER.size:],n)
    if tokens.max()>=V:
        raise ValueError('unknown ID')
    if mode=='linear':
        values=b''.join(table[t][2] for t in tokens)
        if len(values)!=N:
            raise ValueError('length')
        return pack.unscan(np.frombuffer(values,np.uint8),32,32),tokens,None
    pixels=bytearray(N)
    filled=bytearray(N)
    cursor=0
    anchors=[]
    for t in tokens:
        while cursor<N and filled[cursor]:
            cursor+=1
        if cursor>=N:
            raise ValueError('excess words')
        y,x,c=COORD[cursor]
        hh,ww,values=table[t]
        if y+hh>32 or x+ww>32:
            raise ValueError('frame boundary')
        for p,value in enumerate(values):
            pos=int(ADDR[y+p//ww,x+p%ww,c])
            if filled[pos]:
                raise ValueError('overlap')
            pixels[pos]=value
            filled[pos]=1
        anchors.append(cursor)
    if not all(filled):
        raise ValueError('gap')
    return pack.unscan(np.frombuffer(pixels,np.uint8),32,32),tokens,anchors


def bad_cases(table):
    horiz=next(i for i,t in enumerate(table) if t[:2]==(1,2))
    vert=next(i for i,t in enumerate(table) if t[:2]==(2,1))
    first_right=int(ADDR[0,31,0])
    first_bottom=int(ADDR[31,0,0])
    # A vertical word at (0,1) occupies (1,1). A horizontal word at (1,0) collides.
    collide=[0]*3+[vert,0,0,horiz]
    data=frame([0]*N,'rect')
    assert not decode(data,'rect',table)[0].any()
    cases={'gap':([0]*(N-1),'gap'),'excess':([horiz]+[0]*(N-1),'excess words'),
           'bad_id':([V],'unknown ID'),'right':([0]*first_right+[horiz],'frame boundary'),
           'down':([0]*first_bottom+[vert],'frame boundary'),'collision':(collide,'overlap')}
    checks={}
    for k,(t,why) in cases.items():
        try:
            decode(frame(t,'rect'),'rect',table)
        except ValueError as exc:
            assert str(exc)==why
            checks[k]=str(exc)
        else:
            raise AssertionError(k)
    for k,x in [('incomplete',data[:-1]),('tail',data+b'Z'),('header',data[:5]),
                ('wrong mode',frame([0]*N,'linear')),('bits',frame([0],'rect')[:-1]+b'\x80')]:
        try:
            decode(x,'rect',table)
        except ValueError as exc:
            checks[k]=str(exc)
        else:
            raise AssertionError(k)
    return checks


def wire(out):
    info=verify(out)
    ids,book=locked()
    assert info['fit']==ids['fit']
    tables={m:dictionary(out/f'{m}.dict',m) for m in MODES}
    checks=bad_cases(tables['rect'][0])
    save(out/'controls.json',checks)
    directory=out/'wire'
    directory.mkdir()
    records=[]
    for role,indices,offset in [('fit',ids['fit'],0),('dev',ids['ref'],80)]:
        guard()
        samples=np.stack([source(i+offset,indices if not offset else ids['fit']+ids['ref'])
                          for i in range(len(indices))])
        grids=apply_rules(samples,tables['rect'][1])
        for j,(scan,grid) in enumerate(zip(samples,grids,strict=True)):
            guard()
            i=j+offset
            if role=='fit':
                assert att.digest(grid.astype('<i4'))==info['anchors'][i]
            rgb=pack.offset_inverse(scan,32,32)
            row=dict(i=i,role=role,rgb=att.digest(rgb),raw=N)
            for mode,(entries,rules) in tables.items():
                path=directory/f'{i}.{mode}'
                if mode=='linear':
                    pack.write_stream(path,rgb,book,'frame')
                    assert sha(path)==sha(OLD/f'wire/{i}.mbp')
                    assert pack.read_stream(path,rgb,book,'frame')==indices[j]
                else:
                    with path.open('xb') as file:
                        file.write(frame(grid[grid>=0],mode))
                data=path.read_bytes()
                recovered,tokens,anchors=decode(data,mode,entries)
                np.testing.assert_array_equal(recovered,rgb,strict=True)
                assert len(data)==14+(11*len(tokens)+7)//8
                assert frame(tokens,mode)==data
                row.update({mode:len(tokens),mode+'_bytes':len(data),mode+'_sha':sha(path),
                            mode+'_bits_pad':(len(data)-14)*8-len(tokens)*11,mode+'_ok':True})
                if mode=='rect':
                    assert np.array_equal(anchors,np.flatnonzero(grid>=0))
                    ct=Counter(entries[t][:2] for t in tokens)
                    for key,shape in [('single',(1,1)),('h',(1,2)),('v',(2,1)),('square',(2,2))]:
                        row[key]=ct[shape]
                    assert row['single']+2*(row['h']+row['v'])+4*row['square']==N
            records.append(row)
    write_rows(out/'images.csv',records)
    save(out/'wire.json',dict(images=sha(out/'images.csv'),controls=sha(out/'controls.json'),
               failures=0,files=2*len(records),protocol=info['protocol']))
    print('real wire',len(records),'images',2*len(records),'files',len(checks),'rejections')


ARMS={'raw':256,'linear':1280,'rect':1280}


def rows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def peak(s):
    # Both possible high-water points in the archived single-head D24 implementation.
    d=24
    p,v,m,l=s['paid'],s['V'],s['matrix_bytes'],s['logit_bytes']
    shared=4*(12*d*d+15*d+(2*v+1)*d+v)+18*p+8
    attn=3*m+l+4*((d+1)*v+9*d*d+10*d)+p*(8+32*d)
    classification=m+4*l+p*(24+76*d)
    return shared+max(attn,classification)


def gate(out):
    verify(out)
    proof=read(out/'wire.json')
    assert proof['images']==sha(out/'images.csv') and proof['files']==200 and not proof['failures']
    images=rows(out/'images.csv')
    assert len(images)==100
    prior={(r['name'],r['arm']):r for r in rows(OLD/'measured.csv')
           if r['mode']=='global' and r['series'] in ('fit','dev')}
    assert sha(OLD/'inputs.npz')==read(OLD/'lock.json')['inputs']
    with np.load(OLD/'inputs.npz') as z:
        pairs=z['pairs']
    assert sorted(pairs[:40].ravel())==list(range(80)) and sorted(pairs[40:].ravel())==list(range(80,100))
    jobs=[]
    for k,(i,j) in enumerate(pairs):
        role='fit' if k<40 else 'dev'
        name=f'{role}{k}'
        for m,v in ARMS.items():
            a,b=[int(images[t][m]) for t in [i,j]]
            spec=att.paid(2,max(a,b),v,'global')
            if m!='rect':
                key='bpe' if m=='linear' else 'raw'
                old=prior[name,key]
                assert sha(OLD/f'{name}-global-{key}.json')==old['proof']
                assert old['images']==f'{i} {j}' and spec['total']==int(old['total'])
                assert int(old['backward'])==peak(spec)
            jobs.append(dict(name=name,role=role,left=int(i),right=int(j),arm=m,
                        active=a+b,pad=abs(a-b),rows=spec['paid'],predicted=peak(spec),**spec))
    write_rows(out/'shapes.csv',jobs)
    result={}
    for role in ['fit','dev']:
        costs={}
        for arm in ARMS:
            group=[j for j in jobs if j['role']==role and j['arm']==arm]
            sums={k:sum(r[k] for r in group) for k in ('total','active','paid','pad','head','edges')}
            costs[arm]=dict(**sums,peak=max(r['predicted'] for r in group))
        rect=costs['rect']
        accept=all(100*rect['total']<=95*costs[a]['total'] and rect['peak']<=costs[a]['peak']
                   for a in ('linear','raw'))
        result[role]=dict(costs=costs,accept=accept)
        print(role,accept,costs)
    save(out/'gate.json',dict(roles=result,run=all(r['accept'] for r in result.values()),
        shapes=sha(out/'shapes.csv'),wire=sha(out/'wire.json'),prior=sha(OLD/'measured.csv')))


def admitted(out):
    verify(out)
    g=read(out/'gate.json')
    assert g['run'] and g['shapes']==sha(out/'shapes.csv') and g['wire']==sha(out/'wire.json')
    assert read(out/'wire.json')['images']==sha(out/'images.csv')
    return rows(out/'shapes.csv')


def ownership(seq,table,anchors):
    if anchors is None:
        return np.repeat(np.arange(len(seq)),[len(table[t][2]) for t in seq])
    owner=np.full(N,-1)
    for k,(a,t) in enumerate(zip(anchors,seq,strict=True)):
        y,x,c=COORD[a]
        h,w,_=table[t]
        owner[ADDR[y:y+h,x:x+w,c]]=k
    assert owner.min()==0
    return owner


def components(owners):
    # The owner of every byte is represented by its first scan address.
    parent=list(range(N))
    def root(p):
        while parent[p]!=p:
            parent[p]=parent[parent[p]]
            p=parent[p]
        return p
    for assignment in owners.values():
        first=np.full(int(assignment.max())+1,N)
        np.minimum.at(first,assignment,np.arange(N))
        for k,other in enumerate(first[assignment].tolist()):
            if other!=k:
                a,b=root(k),root(other)
                parent[max(a,b)]=min(a,b)
    return np.array([root(k) for k in range(N)])


def inputs(out):
    admitted(out)
    ids,_=locked()
    tables={m:dictionary(out/f'{m}.dict',m)[0] for m in MODES}
    masks=[]
    data={}
    for row in rows(out/'images.csv'):
        i=int(row['i'])
        scan=source(i,ids['fit']+ids['ref'])
        tokens={'raw':scan}
        owners={'raw':np.arange(N)}
        for m in MODES:
            path=out/f'wire/{i}.{m}'
            assert sha(path)==row[m+'_sha']
            rgb,seq,anchors=decode(path.read_bytes(),m,tables[m])
            np.testing.assert_array_equal(pack.scan(rgb),scan,strict=True)
            tokens[m]=seq
            owners[m]=ownership(seq,tables[m],anchors)
        comp=components(owners)
        keep=np.random.default_rng([131217,i]).random(N)[comp]<.5
        data[f'keep{i}']=keep
        rec=dict(i=i,rgb=row['rgb'],keep=int(keep.sum()),mask=att.digest(keep),
                 components=len(set(comp)),longest=int(np.bincount(comp).max()))
        for m,v in ARMS.items():
            assignment=owners[m]
            target=tokens[m]
            flags=np.zeros(len(target),bool)
            flags[assignment]=keep
            assert np.array_equal(flags[assignment],keep)
            noise=np.random.default_rng([131217,i,v]).integers(v,size=len(target))
            noisy=np.where(flags,target,noise).astype(np.uint16)
            data[f'{m}{i}']=target
            data[f'{m}_input{i}']=noisy
            rec[m+'_input']=att.digest(noisy)
            rec[m+'_retained']=int(flags.sum())
        masks.append(rec)
    att.archive(out/'inputs.npz',data)
    write_rows(out/'masks.csv',masks)
    save(out/'noisy.json',dict(gate=sha(out/'gate.json'),inputs=sha(out/'inputs.npz'),
                                masks=sha(out/'masks.csv'),formal=False))
    print('prepared',len(masks),'joint masks')


def measure(out):
    import gc
    from unittest.mock import patch
    jobs=admitted(out)
    receipt=read(out/'noisy.json')
    assert receipt['gate']==sha(out/'gate.json') and receipt['inputs']==sha(out/'inputs.npz')
    with np.load(out/'inputs.npz') as z:
        data=dict(z)
    traces=[]
    with patch.dict(att.ARMS,ARMS,clear=True):
        for row in jobs:
            gc.collect()
            guard()
            name,m=row['name'],row['arm']
            pair=[int(row['left']),int(row['right'])]
            record=att.experiment(out,data,name,pair,'global',m)
            assert record['executed']
            assert record['active']==int(row['active'])
            assert all(int(row[k])==v for k,v in record['specs'].items())
            high=max(record['peaks'].values(),key=lambda p:p['bytes'])
            assert high['bytes']==int(row['predicted'])
            traces.append(dict(**row,params=record['params_bytes'],loss=record['loss'],
                   forward=record['peaks']['forward']['bytes'],peak=high['bytes'],op=high['op'],
                   free=record['available_min'],rss=record['rss_sampled_max'],trunk=record['trunk_hash'],
                   proof=sha(out/f'{name}-global-{m}.json')))
    assert len(traces)==150 and len({q['trunk'] for q in traces})==1
    write_rows(out/'traces.csv',traces)


def geometry_witness(out,im,table):
    # Keep both total area and the entire multiset fixed, change placement only.
    path=out/'wire'/(im['i']+'.rect')
    _,seq,anchors=decode(path.read_bytes(),'rect',table)
    a=next((i for i,(p,t) in enumerate(zip(anchors,seq))
            if COORD[p][1]==31 and t<256),None)
    if a is None:
        return dict(i=im['i'],possible=False,reason='no right-edge literal',a=-1,b=-1,area=N)
    b=next((i for i in range(a+1,len(seq)) if table[seq[i]][:2]==(1,2)),None)
    if b is None:
        return dict(i=im['i'],possible=False,reason='no later horizontal',a=a,b=-1,area=N)
    changed=seq.copy()
    changed[a],changed[b]=seq[b],seq[a]
    assert np.array_equal(np.sort(seq),np.sort(changed))
    assert sum(len(table[t][2]) for t in changed)==N
    try:
        decode(frame(changed,'rect'),'rect',table)
    except ValueError as exc:
        assert str(exc)=='frame boundary'
        return dict(i=im['i'],possible=True,reason=str(exc),a=a,b=b,area=N)
    raise AssertionError('rightward word at column 31 was accepted')


def report(out):
    admitted(out)
    ims=rows(out/'images.csv')
    jobs=rows(out/'traces.csv')
    assert len(jobs)==150
    table=dictionary(out/'rect.dict','rect')[0]
    witnesses=[geometry_witness(out,j,table) for j in ims]
    write_rows(out/'placement.csv',witnesses)
    for j in jobs:
        path=out/(j['name']+'-global-'+j['arm']+'.json')
        assert sha(path)==j['proof']
        rec=read(path)
        assert len(rec['matmul'])==21
        for phase in ('forward','backward'):
            peakrow=rec['peaks'][phase]
            assert peakrow['bytes']==sum(t['size'] for t in peakrow['tensors'])
            assert peakrow['bytes']==max(op['live'] for op in rec['ops'] if op['phase']==phase)
        for op,expected in [('_softmax',int(j['edges'])),('_log_softmax',int(j['paid'])*int(j['V'])),
                            ('gelu',int(j['paid'])*96),('native_layer_norm',int(j['paid'])*72)]:
            for suffix in ('','_backward'+('_data' if 'softmax' in op else '')):
                target='aten.'+op+suffix+'.default'
                assert sum(int(np.prod(o['shapes'][0])) for o in rec['ops'] if o['op']==target)==expected
    panels={}
    paired=[]
    for role,n in [('fit',40),('dev',10)]:
        idx=np.random.default_rng(131218).integers(n,size=(4096,n))
        images=[j for j in ims if j['role']==role]
        info={'uses':{k:sum(int(j[k]) for j in images) for k in ['single','h','v','square']},
              'placement_failures':sum(witnesses[int(j['i'])]['possible'] for j in images)}
        groups={}
        for a in ARMS:
            g=[j for j in jobs if j['arm']==a and j['role']==role]
            assert len(g)==n and len(images)==2*n
            groups[a]=g
            cols='active paid pad edges qkv project qk av head expand contract total'.split()
            values={k:sum(int(j[k]) for j in g) for k in cols}
            values['outputs']=values['paid']*ARMS[a]
            values['fwd']=max(int(j['forward']) for j in g)
            values['peak']=max(int(j['peak']) for j in g)
            values['maxL']=max(int(j['L']) for j in g)
            values['peak_stage']=dict(Counter(j['op'] for j in g))
            values['params']=int(g[0]['params'])
            assert values['active']==sum(int(j[a]) for j in images)
            if a!='raw':
                files=sum(int(j[a+'_bytes']) for j in images)
                tail=sum(int(j[a+'_bits_pad']) for j in images)
                side=(out/(a+'.dict')).stat().st_size
                assert files*8==11*values['active']+tail+len(images)*HEADER.size*8
                values.update(files=files,pad_bits=tail,side=side,shared=files+side,
                              private=files+side*len(images))
            info[a]=values
        for ref in ('raw','linear'):
            x,y=groups[ref],groups['rect']
            assert [j['name'] for j in x]==[j['name'] for j in y]
            nums=lambda g,key:np.array([int(j[key]) for j in g])
            result={}
            for key in ('total','paid','active','head','edges'):
                base,trial=nums(x,key),nums(y,key)
                boot=1-trial[idx].sum(1)/base[idx].sum(1)
                result[key]=dict(saving=float(1-trial.sum()/base.sum()),
                         interval=np.quantile(boot,[.025,.975]).tolist(),wins=int((trial<base).sum()))
            result['peak_saving']=1-info['rect']['peak']/info[ref]['peak']
            result['passed']=100*info['rect']['total']<=95*info[ref]['total'] and result['peak_saving']>=0
            info['vs_'+ref]=result
            for first,second in zip(x,y,strict=True):
                paired.append(dict(role=role,name=first['name'],left=first['left'],right=first['right'],
                    ref=ref,base_paid=first['paid'],rect_paid=second['paid'],base_flop=first['total'],
                    rect_flop=second['total'],saving=1-int(second['total'])/int(first['total']),
                    base_peak=first['peak'],rect_peak=second['peak']))
        panels[role]=info
    write_rows(out/'paired.csv',paired)
    save(out/'report.json',dict(roles=panels,run_gate=read(out/'gate.json')['run'],
           passed=all(p['vs_'+a]['passed'] for p in panels.values() for a in ['raw','linear']),
           traces=sha(out/'traces.csv'),paired=sha(out/'paired.csv'),placement=sha(out/'placement.csv'),
           n=len(jobs),flop_ops=21*len(jobs),free_min=min(int(j['free']) for j in jobs),
           rss_max=max(int(j['rss']) for j in jobs),updates=0,formal=False))
    print('verified',len(jobs),'real batches')


def line_bound(rgb,entries,vertical):
    allowed=np.zeros((256,256),bool)
    for h,w,values in entries:
        if (h,w)==((2,1) if vertical else (1,2)):
            allowed[values[0],values[1]]=True
    data=rgb.transpose(1,0,2) if vertical else rgb
    edges=allowed[data[:,:-1],data[:,1:]].transpose(0,2,1).reshape(96,31)
    # Leftmost available domino matching gives a maximum on a path.
    free=np.ones(len(edges),bool)
    greedy=np.zeros(len(edges),int)
    prev=np.zeros_like(greedy)
    opt=prev.copy()
    for ok in edges.T:
        use=free&ok
        greedy+=use
        free=~use
        prev,opt=opt,np.maximum(opt,prev+ok)
    np.testing.assert_array_equal(greedy,opt)
    return int(opt.sum())


def directions(out):
    admitted(out)
    assert read(out/'report.json')['passed']
    tables={a:dictionary(out/f'{a}.dict',a)[0] for a in MODES}
    rect=tables['rect']
    witness=rows(out/'placement.csv')
    results=[]
    hist={}
    for item in rows(out/'images.csv'):
        i=int(item['i'])
        if i%10==0:
            guard()
        for arm in MODES:
            buf=(out/f'wire/{i}.{arm}').read_bytes()
            rgb,tok,_=decode(buf,arm,tables[arm])
            assert att.digest(rgb)==item['rgb']
            hist.setdefault((item['role'],arm),Counter()).update(map(int,tok))
        if i==0:
            w=witness[i]
            assert w['possible']=='True'
            a,b=int(w['a']),int(w['b'])
            changed=tok.copy()
            changed[a],changed[b]=tok[b],tok[a]
            illegal=frame(changed,'rect')
            assert len(illegal)==len(buf) and Counter(changed)==Counter(tok)
            with (out/'rejected-swap.r2d').open('xb') as dst:
                dst.write(illegal)
            try:
                decode(illegal,'rect',rect)
            except ValueError as exc:
                assert str(exc)=='frame boundary'
            else:
                raise AssertionError('missing geometry check')
        h=line_bound(rgb,rect,False)
        v=line_bound(rgb,rect,True)
        assert h>=int(item['h']) and v>=int(item['v'])
        results.append(dict(i=i,role=item['role'],linear=int(item['linear']),rect=int(item['rect']),
                            h_min=N-h,v_min=N-v,h_actual=int(item['h']),v_actual=int(item['v']),
                            square=int(item['square'])))
    write_rows(out/'directions.csv',results)
    write_rows(out/'types.csv',[dict(role=role,arm=arm,token=t,h=h,w=w,uses=hist[role,arm][t])
                for role in ('fit','dev') for arm in MODES for t,(h,w,_) in enumerate(tables[arm])])
    findings={}
    for role in ('fit','dev'):
        totals={}
        for a in MODES:
            totals[a+'_types']=len(hist[role,a])
        totals['shorter']=sum(j['role']==role and j['rect']<j['linear'] for j in results)
        for key in ('h_min','v_min','rect','linear'):
            lengths=[max(results[int(p[c])][key] for c in ('left','right'))
                     for p in rows(out/'shapes.csv') if p['role']==role and p['arm']=='rect']
            paid=sum(2*l for l in lengths)
            total=sum(att.paid(2,l,V,'global')['total'] for l in lengths)
            totals[key]=dict(active=sum(r[key] for r in results if r['role']==role),
                             paid=paid,matmul=total,maxL=max(lengths))
            if key in MODES:
                assert total==read(out/'report.json')['roles'][role][key]['total']
        findings[role]=totals
        print(role,totals)
    save(out/'directions.json',dict(results=findings,protocol=sha(out.parent/'directions.md'),
         rejected=sha(out/'rejected-swap.r2d'),types=sha(out/'types.csv'),bound=sha(out/'directions.csv')))


if __name__=='__main__':
    out,phase=setup()
    guard()
    {'fit':fit,'wire':wire,'gate':gate,'inputs':inputs,'measure':measure,'report':report,'directions':directions}[phase](out)
