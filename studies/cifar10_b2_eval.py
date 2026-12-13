"""One-time paired 32x32 decoding and global attention instrumentation."""
import struct
from pathlib import Path
from unittest.mock import patch
import numpy as np

from cifar10_b2_select import (BASE, SOURCE, PRIOR, ARMS, RULE, token, net, sha, read, save,
    write, table, digest, pairs, shortest, check, price)

HEADER=struct.Struct('<4sHHBBI')


def dictionary(data):
    if data is None:
        return BASE
    if data[:6]!=struct.pack('<4sH',b'B2D1',512):
        raise ValueError('dictionary header')
    words=BASE.copy()
    pos=6
    for i in range(512):
        n=data[pos] if pos<len(data) else 0
        w=data[pos+1:pos+1+n]
        if not 2<=n<=24 or len(w)!=n or (i and w<=words[-1]):
            raise ValueError('invalid multi-byte entry')
        words.append(w)
        pos+=n+1
    if pos!=len(data):
        raise ValueError('dictionary trailing')
    return words


def pack(seq, v):
    width=(v-1).bit_length()
    out=bytearray(HEADER.pack(b'B2S1',32,32,0,width,len(seq)))
    part=k=0
    for t in seq:
        assert 0<=t<v
        part|=int(t)<<k
        k+=width
        while k>=8:
            out.append(part&255)
            k-=8
            part>>=8
    if k:
        out.append(part)
    return bytes(out)


def decode(data, words):
    if len(data)<HEADER.size:
        raise ValueError('short frame')
    magic,h,w,pad,bits,count=HEADER.unpack_from(data)
    if (magic,h,w,pad,bits)!=(b'B2S1',32,32,0,(len(words)-1).bit_length()) or not 1<=count<=3072:
        raise ValueError('unexpected protocol')
    buf=data[HEADER.size:]
    if len(buf)!=(bits*count+7)//8:
        raise ValueError('byte count')
    v=int.from_bytes(buf,'little')
    mask=(1<<bits)-1
    ids=[(v>>(i*bits))&mask for i in range(count)]
    if v>>(count*bits) or max(ids)>=len(words):
        raise ValueError('padding / invalid ID')
    raw=b''.join(words[i] for i in ids)
    if len(raw)!=3072:
        raise ValueError('expansion')
    rgb=token.offset_inverse(np.frombuffer(raw,dtype=np.uint8),32,32)
    return ids,rgb


def bad_cases(blob, data, lex):
    cases=[blob[:5],blob[:-1],blob+b'x',blob[:6]+b'\x01'+blob[7:]]
    streams=[data[:13],data[:-1],data+b'x',data[:14]+b'\xff\xff'+data[16:],
             pack([1],768),pack([1]*3071,768)]
    q=bytearray(pack([1]*3070+[256],768))
    q[-1]|=128
    streams.append(q)
    def reject(fn):
        try:
            fn()
        except ValueError as exc:
            return str(exc)
        raise AssertionError('bad frame accepted')
    return [reject(lambda: dictionary(x)) for x in cases]+[reject(lambda: decode(x,lex)) for x in streams]


def validate(out):
    lock=read(out/'lock.json')
    assert not (lock['formal'] or lock['dev_selected']) and lock['protocol']==RULE
    for k,v in lock['inputs'].items():
        check(k,v)
    for k,v in lock['books'].items():
        check(out/(k+'.dict'),v)
    check(out/'pool.csv',lock['pool'])
    check(out/'margins.npz',lock['margins'])
    return lock


def wire(out):
    lock=validate(out)
    prior=read(PRIOR/'lock.json')
    check(PRIOR/'inputs.npz',prior['inputs'])
    check(net.__file__,prior['trunk'])
    with np.load(PRIOR/'inputs.npz') as f:
        rows=np.stack([f['raw'+str(i)] for i in range(100)]).astype('u1')
        order=f['pairs']
    manifest=read(SOURCE/'lock.json')
    assert np.array_equal(order,np.concatenate((pairs(80),80+pairs(20))))
    assert lock['fit_pairs']==order[:40].tolist()
    images=manifest['fit']+manifest['dev']
    assert len(set(images))==100 and images[:80]==lock['fit']
    books={k:dictionary(None if k=='raw' else (out/f'{k}.dict').read_bytes()) for k in ARMS}
    pool=[bytes.fromhex(x['word']) for x in table(out/'pool.csv')]
    lex=token.lexicon(pool)
    maps={k:{t:j for j,t in enumerate(list(range(256))+lock['choices'].get(k,[]))} for k in ARMS}
    for k,m in maps.items():
        assert [pool[t] for t in m]==books[k] and len(m)==ARMS[k]
    frames=out/'frames'
    frames.mkdir()
    stats=[]
    data={'pairs':order}
    ids_seen={a:np.zeros(v,np.int64) for a,v in ARMS.items()}
    for i,row in enumerate(rows):
        net.guard()
        role='fit' if i<80 else 'dev'
        expect=images[i]
        assert digest(token.offset_inverse(row,32,32))==expect
        edges=token.lattice(lex,row.tobytes())
        optimistic=len(shortest(edges,set(range(len(pool)))))
        cuts={}
        common=np.ones(3072,bool)
        for a,v in ARMS.items():
            ids=[maps[a][j] for j in shortest(edges,maps[a])]
            assert optimistic<=len(ids)<=3072
            if a=='cost' and i<80:
                assert lock['cost_fit'][i]==len(ids)
            path=frames/f'{a}-{i:03d}.bin'
            path.write_bytes(pack(ids,v))
            back,rgb=decode(path.read_bytes(),books[a])
            assert ids==back and digest(rgb)==expect
            assert np.array_equal(token.scan(rgb),row)
            values=np.asarray(back,dtype=np.uint16)
            widths=np.asarray([len(books[a][t]) for t in ids])
            starts=np.cumsum(widths)-widths
            cuts[a]=starts,widths
            mask=np.zeros(3072,bool)
            mask[starts]=True
            common &= mask
            data[f'{a}{i}']=values
            if i<80:
                ids_seen[a]+=np.bincount(back,minlength=v)
            bits=(v-1).bit_length()
            size=path.stat().st_size
            assert size==14+(bits*len(ids)+7)//8
            stats.append(dict(i=i,role=role,arm=a,rgb=expect,n=len(ids),floor=optimistic,
                single=int((values<256).sum()),multi=int((values>=256).sum()),
                unseen=int((ids_seen[a][values]==0).sum()) if i>=80 else 0,
                header=14,bits=bits*len(ids),fill=(-bits*len(ids))%8,
                frame=size,book=(out/f'{a}.dict').stat().st_size if a!='raw' else 0,
                wire=sha(path),id_sha=digest(values),exact=True))
        points=np.flatnonzero(common)
        keep=np.repeat(np.random.default_rng([131217,i]).random(3072)[points]<.5,
                       np.diff(np.r_[points,3072]))
        data[f'keep{i}']=keep
        for a,v in ARMS.items():
            target=data[f'{a}{i}']
            starts,widths=cuts[a]
            assert np.array_equal(np.repeat(keep[starts],widths),keep)
            noise=np.random.default_rng([131217,i,v]).integers(v,size=len(target))
            data[f'{a}_input{i}']=np.where(keep[starts],target,noise).astype(np.uint16)
    errors=bad_cases((out/'cost.dict').read_bytes(),(frames/'cost-000.bin').read_bytes(),books['cost'])
    net.archive(out/'inputs.npz',data)
    write(out/'images.csv',stats)
    save(out/'wired.json',dict(lock=sha(out/'lock.json'),images=sha(out/'images.csv'),
         inputs=sha(out/'inputs.npz'),errors=errors,fit_support={a:x.tolist() for a,x in ids_seen.items()},
         count=len(stats),roles=images,prior=sha(PRIOR/'inputs.npz'),formal=False,updates=0))
    print('images',len(stats),'rejected',errors,'dev paid metadata locked',flush=True)


def load(out):
    validate(out)
    meta=read(out/'wired.json')
    for k in ('lock.json','images.csv','inputs.npz'):
        check(out/k,meta[k.split('.')[0]])
    with np.load(out/'inputs.npz') as z:
        return dict(z)


def measure(out):
    data=load(out)
    prior_rows={(j['name'],j['arm']):j for j in table(PRIOR/'measured.csv')}
    with np.load(PRIOR/'inputs.npz') as z:
        old=dict(z)
    check(PRIOR/'inputs.npz',read(out/'wired.json')['prior'])
    log=out/'ops'
    log.mkdir(exist_ok=True)
    history=[]
    with patch.dict(net.ARMS,ARMS):
        for k,pair in enumerate(data['pairs']):
            ij=list(map(int,pair))
            role='fit' if k<40 else 'dev'
            name=f'{role}{k}'
            for a,v in ARMS.items():
                net.guard()
                path=log/f'{name}-global-{a}.json'
                prior={'raw':'raw','uni':'u768','rank':'b768'}.get(a)
                reuse=prior is not None and all(np.array_equal(old[f'{prior}{key}{i}'],data[f'{a}{key}{i}'])
                         for i in ij for key in ('','_input'))
                if reuse:
                    oldop=PRIOR/f'{name}-global-{prior}.json'
                    check(oldop,prior_rows[name,prior]['proof'])
                    assert not path.exists()
                    path.write_bytes(oldop.read_bytes())
                if not path.exists():
                    net.experiment(log,data,name,ij,'global',a)
                r=read(path)
                assert r['executed'] and r['indices']==ij
                x,y,valid=net.inputs(data,ij,a)
                assert r['specs']==net.paid(*x.shape,v,'global') and r['active']==int(valid.sum())
                assert r['specs']['total']==2*price(x.shape[1],v)
                assert len(r['matmul'])==21
                peak=max(g['bytes'] for g in r['peaks'].values())
                assert peak==max(evt['live'] for evt in r['ops'])
                history.append(dict(name=name,role=role,arm=a,left=ij[0],right=ij[1],
                    used=r['active'],pad=x.numel()-r['active'],**r['specs'],peak=peak,
                    fwd=r['peaks']['forward']['bytes'],rss=r['rss_sampled_max'],
                    free=r['available_min'],trunk=r['trunk_hash'],x=digest(x.numpy()),
                    target=digest(y.numpy()),reused=reuse,proof=sha(path)))
            net.gc.collect()
    assert len(history)==300 and len(set(r['trunk'] for r in history))==1
    write(out/'measured.csv',history)
    print('B2',len(history),'reused',sum(j['reused'] for j in history),flush=True)


def run(out,phase):
    if phase=='wire':
        wire(out)
    elif phase=='measure':
        measure(out)
    else:
        import cifar10_b2_bounds
        cifar10_b2_bounds.run(out,phase)
