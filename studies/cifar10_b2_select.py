"""Fixed-pool B2 matrix pricing, CIFAR-10 engineering roles only. CPU, no updates."""
import csv
import json
import struct
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import psutil
psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
import numpy as np
import cifar10_attention_cross as net
import cifar10_pixel_tokenizer_options as token

SOURCE = token.ROOT/'run-r01'
SMALL = Path('tmp/2026-12-12-cifar-paid-parse/run-r01/small')
PRIOR = Path('tmp/2026-12-13-cifar-attention-768/run-r01')
RULE = '15ffeED76934D0C586B041C6E73FB00F0BA7492845320F5AF624680992950D58'.lower()
ARMS = {'raw':256, 'rank':768, 'uni':768, 'freq':768, 'em':768, 'cost':768}
read, save, digest = net.read, net.save, net.digest
BASE = [bytes([x]) for x in range(256)]


def sha(f):
    return sha256(Path(f).read_bytes()).hexdigest()


def check(f, h):
    assert sha(f)==h, f


def table(f):
    with f.open(encoding='utf8') as stream:
        return list(csv.DictReader(stream))


def write(f, rows):
    with f.open('x', newline='', encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pairs(n, rotate=False):
    p=np.random.default_rng(291203).permutation(n).reshape(-1,2)
    if rotate:
        p[:,1]=np.roll(p[:,1],-1)
    return p


def price(n, v=768):
    return n*(72*24**2+6*24*v+12*24*n)


def quote(n, p):
    return int(2*price(np.maximum(n[p[:,0]],n[p[:,1]])).sum())


def shortest(edges, active):
    # Literals always exist. Equal path lengths prefer smaller current pool ID.
    n=len(edges)
    cost=[0]*(n+1)
    step=[None]*n
    for i in range(n-1,-1,-1):
        t=min((cost[j],w,j) for j,w in edges[i] if w<256 or w in active)
        cost[i]=1+t[0]
        step[i]=t[1:]
    pos=0
    ids=[]
    while pos<n:
        w,pos=step[pos]
        ids.append(w)
    assert len(ids)==cost[0]
    return ids


def split_components(edges):
    # Only intersecting nonliteral spans can compete. Touching spans are independent.
    group=[]
    right=0
    for i,opts in enumerate(edges):
        if len(opts)==1:
            continue
        if i>=right:
            if group:
                yield tuple(group)
            left=i
            group=[]
        for j,t in opts[1:]:
            right=max(j,right)
            group.append((i-left,j-left,t))
    if group:
        yield tuple(group)


def regret(group, active):
    # Loss of maximum savings from excluding a whole TYPE (including repeats).
    width=max(j for _,j,t in group)
    edges=[[] for _ in range(width)]
    for i,j,t in group:
        if t in active:
            edges[i].append((j,t))
    def best(banned, route=None):
        s=[0]*(width+1)
        for i in range(width-1,-1,-1):
            s[i]=s[i+1]
            for j,t in edges[i]:
                val=j-i-1+s[j]
                if t!=banned and val>s[i]:
                    s[i]=val
                    if route is not None:
                        route[i]=(j,t)
        return s[0]
    route={}
    value=best(None,route)
    used=set()
    i=0
    while i<width:
        if i in route:
            i,t=route[i]
            used.add(t)
        else:
            i+=1
    # Absent from one optimum implies zero loss on deletion.
    return value,{t:d for t in used if (d:=value-best(t))}


def eliminate(out, paths, pool, counts):
    p=pairs(len(paths))
    a,b=p.T
    parts=defaultdict(Counter)
    for i,e in enumerate(paths):
        for part in split_components(e):
            parts[part][i]+=1
    active={t for t in range(256,len(pool)) if counts[t]>0}
    delta=np.zeros((len(pool),len(paths)),dtype=np.int64)
    by_word=defaultdict(list)
    sizes=np.full(len(paths),3072,dtype=np.int64)
    cache={}
    def update(part):
        oldval,oldloss=cache.get(part,(0,{}))
        v,d=regret(part,active)
        cache[part]=(v,d)
        for i,n in parts[part].items():
            sizes[i]+=(oldval-v)*n
            for t,k in oldloss.items():
                delta[t,i]-=k*n
            for t,k in d.items():
                delta[t,i]+=k*n
    for part in parts:
        for t in sorted({t for _,_,t in part}):
            by_word[t].append(part)
        update(part)
    def recount(avail):
        return np.asarray([len(shortest(e,avail)) for e in paths])
    assert np.array_equal(sizes,recount(active))
    traces=[]
    tests=[]
    limits=[]
    scores=[]
    ids=np.arange(len(pool))
    steps=len(active)-512
    for step in range(steps):
        if step%50==0:
            net.guard()
            print('remove',step,'remaining',len(active),'fit positions',sum(sizes),flush=True)
        prev=sizes.copy()
        total=quote(prev,p)
        after=prev+delta
        joint=(2*price(np.maximum(after[:,a],after[:,b]))).sum(1)-total
        solo=price(after).sum(1)-price(prev).sum()
        choices=np.array(sorted(active))
        idx=np.lexsort((-choices,counts[choices],solo[choices],joint[choices]))[0]
        drop=int(choices[idx])
        assert joint[drop]>=0 and np.all(delta>=0)
        if step in (0,steps//2,steps-1):
            for t in choices[np.linspace(0,len(choices)-1,8).astype(int)]:
                check_n=recount(active-{int(t)})
                assert np.array_equal(check_n,after[t])
                tests.append(dict(step=step,remove=int(t),lengths=check_n.tolist(),
                                  charge=quote(check_n,p),delta=int(joint[t])))
        row=np.full_like(joint,-1)
        row[choices]=joint[choices]
        scores.append(row)
        limits.append(prev)
        active.remove(drop)
        for part in by_word[drop]:
            update(part)
        assert np.array_equal(sizes,after[drop])
        assert quote(sizes,p)==total+joint[drop]
        traces.append(dict(step=step,before=total,remove=drop,word=pool[drop].hex(),
                           occurrences=int(counts[drop]),tied=int((joint[choices]==joint[drop]).sum()),
                           change=int(joint[drop]),ideal_change=int(solo[drop]),
                           extra_tokens=int((sizes-prev).sum()),remaining=len(active)))
    assert np.array_equal(sizes,recount(active))
    np.savez_compressed(out/'margins.npz',charge=np.stack(scores),lengths=np.stack(limits+[sizes]))
    write(out/'elimination.csv',traces)
    save(out/'spot.json',tests)
    return sorted(active),sizes.tolist()


def lexwords(f):
    return [bytes.fromhex(x) for x in read(f)['words_hex']]


def encode_book(words):
    assert len(words)==len(set(words))==768 and words[:256]==BASE
    return struct.pack('<4sH',b'B2D1',512)+b''.join(bytes([len(w)])+w for w in words[256:])


def select(out):
    start=perf_counter()
    manifest=read(SOURCE/'lock.json')
    small=read(SMALL/'lock.json')
    prev=read(PRIOR/'lock.json')
    assert not (prev['formal_read'] or small['formal_or_sealed_read'] or manifest['formal_or_sealed_read'])
    check(SMALL/'lock.json',prev['small'])
    check(SOURCE/'unigram/vocab.json',small['assets'][str(SOURCE/'unigram/vocab.json')])
    check(token.BPE,manifest['sources'][str(token.BPE)])
    check(token.DATA/'protocol.json',manifest['sources'][str(token.DATA/'protocol.json')])
    f=token.DATA/'inputs.npz'
    check(f,manifest['sources'][str(f)])
    with np.load(f,allow_pickle=False) as a:
        fit=a['raw_fit']
    assert fit.shape==(80,3072) and fit.dtype==np.uint8
    assert [digest(token.offset_inverse(x,32,32)) for x in fit]==manifest['fit']
    assert len(set(manifest['fit']))==80
    bpe=lexwords(SOURCE/'rank/vocab.json')
    uni=lexwords(SOURCE/'unigram/vocab.json')
    assert token.table(token.BPE)[1]==bpe
    for w in bpe,uni:
        token.validate_words(w)
    pool=BASE+sorted(set(bpe[256:])|set(uni[256:]))
    assert len(pool)==1857
    lex=token.lexicon(pool)
    paths=[token.lattice(lex,x.tobytes()) for x in fit]
    counts=np.bincount([t for e in paths for row in e for _,t in row],minlength=len(pool))
    # Same Unigram rule and smoothing as the previous 6-iteration fit, on the COMMON pool.
    with patch.object(token,'CLASSES',len(pool)):
        logp,hist=token.fit_probability(paths)
    assert hist['em_updates']==6
    bsmall=lexwords(SMALL/'rank512/words.json')
    usmall=lexwords(SMALL/'lock.json')
    assert bsmall==bpe[:768] and usmall==[uni[i] for i in small['selected_original_ids']]
    ids={w:i for i,w in enumerate(pool)}
    def top(stat):
        idx=[i for i in range(256,len(pool)) if counts[i]]
        return sorted(sorted(idx,key=lambda i:(-stat[i],i))[:512])
    choices={'rank':sorted(ids[w] for w in bsmall[256:]),'uni':sorted(ids[w] for w in usmall[256:]),
             'freq':top(counts),'em':top(logp)}
    choices['cost'],sizes=eliminate(out,paths,pool,counts)
    books={}
    for key,c in choices.items():
        assert len(set(c))==512 and all(counts[i] for i in c)
        fn=out/(key+'.dict')
        fn.write_bytes(encode_book(BASE+[pool[i] for i in c]))
        books[key]=sha(fn)
    write(out/'pool.csv',[dict(t=i,word=w.hex(),count=int(counts[i]),logp=logp[i],
                                bpe=int(w in bpe),unigram=int(w in uni),
                                **{k:int(i in c) for k,c in choices.items()}) for i,w in enumerate(pool)])
    sources=[SOURCE/'lock.json',SOURCE/'rank/vocab.json',SOURCE/'unigram/vocab.json',
             SMALL/'rank512/words.json',SMALL/'lock.json',PRIOR/'lock.json',f,token.BPE,
             Path(net.__file__),Path(token.__file__)]
    save(out/'lock.json',dict(choices=choices,books=books,fit=manifest['fit'],cost_fit=sizes,
         zero_hits=int((counts[256:]==0).sum()),fit_pairs=pairs(80).tolist(),em=hist,
         protocol=RULE,inputs={str(k):sha(k) for k in sources},pool=sha(out/'pool.csv'),
         margins=sha(out/'margins.npz'),seconds=perf_counter()-start,formal=False,dev_selected=False))
    print('frozen',books,perf_counter()-start,flush=True)


if __name__=='__main__':
    folder,phase=net.setup()
    check(folder.parent/'protocol.md',RULE)
    if phase=='select':
        select(folder)
    else:
        import cifar10_b2_eval
        cifar10_b2_eval.run(folder,phase)
