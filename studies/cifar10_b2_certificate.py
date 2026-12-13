"""A certificate for every subdictionary, never a vocabulary construction.

For each image i, selected intervals cannot share a byte. For any nonnegative
byte prices p, their weighted savings are bounded by sum(p) plus the sum
of the positive excesses. Charge excess in aggregate by type, with a universal
cap and overflow penalty. The solver is optional for verification: any prices
and tangent split give an integer-checkable bound, no feasibility tolerance.
"""
import math
import time
import warnings
import numpy as np
import psutil
from scipy.optimize import linprog, OptimizeWarning
from scipy.sparse import coo_matrix
from cifar10_b2_select import net, table, read, save, token, price, sha
from cifar10_b2_eval import load

SCALE=1_000_000
CAPACITY=512
UNIT=100_000
B=3072


def incidence(rows,pool):
    lex=token.lexicon(pool)
    imgs=[]
    start=[]
    end=[]
    words=[]
    for i,raw in enumerate(rows):
        for left,options in enumerate(token.lattice(lex,raw.astype('u1').tobytes())):
            for right,w in options[1:]:
                imgs.append(i)
                start.append(i*B+left)
                end.append(i*B+right)
                words.append(w-256)
    return tuple(np.array(x,dtype=np.int64) for x in (imgs,start,end,words))


def solve(info,slopes,count):
    # Variables by blocks: nonnegative prices for occupied byte locations,
    # occurrence excess, type overflow, a shared cap, left share of each pair.
    im,l,r,w=info
    n=len(slopes)
    e=len(l)
    offsets=np.r_[0,np.cumsum(r-l)]
    ix=np.repeat(np.arange(e),r-l)
    cells=l[ix]+np.arange(len(ix))-offsets[ix]
    cells,pidx=np.unique(cells,return_inverse=True)
    k=len(cells)
    overflow=k+e
    cap=overflow+count
    share=cap+1
    total=share+n//2
    costs=np.ones(total)
    costs[k:overflow]=0.
    costs[cap]=CAPACITY
    costs[share:]=0.
    slope=np.repeat(slopes[::2],2)/UNIT
    gain=(r-l-1)*slope[im]
    edge=np.arange(e)
    typ=np.arange(count)
    rr=np.concatenate((ix,edge,edge,e+w,e+typ,e+typ))
    cc=np.concatenate((pidx,k+edge,share+im//2,k+edge,overflow+typ,np.full(count,cap)))
    vv=np.concatenate((-np.ones(len(ix)+e),np.where(im%2==0,gain,-gain),
                       np.ones(e),-np.ones(2*count)))
    mat=coo_matrix((vv,(rr,cc)),shape=(e+count,total)).tocsr()
    rhs=np.r_[np.where(im%2==0,0.,-gain),np.zeros(count)]
    bounds=np.zeros((total,2))
    bounds[:share,1]=np.inf
    bounds[share:,1]=1.
    net.guard()
    mem=psutil.virtual_memory().available
    if mem<6*2**30:
        raise MemoryError('reserve for sparse prices')
    start=time.perf_counter()
    print('sparse dual',mat.shape,'nnz',mat.nnz,'free',mem,flush=True)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message="Unrecognized options detected.*",category=OptimizeWarning)
        ans=linprog(costs,A_ub=mat,b_ub=rhs,bounds=bounds,method='highs-ds',
                    options={'threads':1,'parallel':False,'time_limit':110})
    net.guard()
    if not ans.success:
        raise RuntimeError(ans.message)
    p=np.zeros(n*B,dtype=np.int64)
    p[cells]=np.maximum(0,np.rint(ans.x[:k]*UNIT*SCALE)).astype(np.int64)
    split=np.clip(np.rint(ans.x[share:]*SCALE),0,SCALE).astype(np.int64)
    ceiling=int(max(0,round(ans.x[cap]*UNIT*SCALE)))
    return dict(p=p,split=split,ceiling=np.array(ceiling,dtype='int64')),dict(
        seconds=time.perf_counter()-start,rows=mat.shape[0],cols=total,nnz=mat.nnz,
        iters=ans.nit,solver=str(ans.message),floating_weighted_limit=ans.fun*UNIT)


def certificate(info,slopes,tangent,prices,count):
    # All inequalities are recomputed on nonnegative integers. Use Python ints
    # for sums and assert a conservative bound before every int64 vector step.
    im,l,r,w=info
    p,split=prices['p'],prices['split']
    ceiling=int(prices['ceiling'])
    assert p.dtype==split.dtype==np.int64 and min(p)>=0 and ceiling>=0
    assert len(p)==len(slopes)*B and len(split)*2==len(slopes)
    assert np.all((0<=split)&(split<=SCALE)) and min(slopes)>0
    weights=np.empty(len(slopes),dtype=np.int64)
    weights[::2]=split
    weights[1::2]=SCALE-split
    assert max(map(int,slopes))*SCALE*24<2**62
    weights*=slopes
    assert np.array_equal(weights[::2]+weights[1::2],SCALE*slopes[::2])
    assert sum(map(int,p))<2**62
    cum=np.r_[0,p.cumsum()]
    margins=np.maximum(0,weights[im]*(r-l-1)-(cum[r]-cum[l]))
    overflow=[0]*count
    for typ,extra in zip(w,margins,strict=True):
        overflow[int(typ)]+=int(extra)
    excess=sum(max(0,t-ceiling) for t in overflow)
    upper=sum(map(int,p))+CAPACITY*ceiling+excess
    # C(max L) >= C(t)+C'(t)*(max L-t), L=3072-savings.
    base=sum(2*price(int(t))+int(s)*(B-int(t)) for t,s in zip(tangent,slopes[::2],strict=True))
    lower=base-(upper//SCALE)
    exact_floor=sum(2*price(int(t)) for t in tangent)
    raw=len(slopes)*price(B,256)
    return dict(scale=SCALE,capacity=CAPACITY,n_images=len(slopes),occurrences=len(im),
                tangent_constant=base,byte_price=sum(map(int,p)),ceiling=ceiling,
                total_overflow=excess,upper=upper,lower=lower,unrestricted=exact_floor,
                lower_with_pool=max(exact_floor,lower),raw=raw,
                upper_saving=1-max(exact_floor,lower)/raw,
                rules_out_five_pct=20*max(exact_floor,lower)>19*raw)


def smalltest():
    from itertools import combinations
    # Tiny arbitrary prices also satisfy the inequality for all non-overlapping parses.
    from cifar10_b2_select import BASE,shortest
    pool=BASE+[b'aa',b'aaa',b'ab',b'ba',b'bb']
    rows=[b'aaabbaaa',b'abababab',b'bbbbabaa',b'bababbaa']
    lex=token.lexicon(pool)
    graph=[token.lattice(lex,x) for x in rows]
    cases=0
    for i,edges in enumerate(graph):
        p=[(7*i+j*3)%9 for j in range(8)]
        s=6+i
        q=[0]*5
        for l,edges_at_l in enumerate(edges):
            for r,t in edges_at_l[1:]:
                q[t-256]+=max(0,s*(r-l-1)-sum(p[l:r]))
        for k in range(6):
            for keep in combinations(range(256,261),k):
                gain=8-len(shortest(edges,set(keep)))
                for cap in (0,7,20):
                    assert s*gain<=sum(p)+k*cap+sum(max(0,x-cap) for x in q)
                    cases+=1
    return cases


def run(out):
    data=load(out)
    pool=[bytes.fromhex(row['word']) for row in table(out/'pool.csv')]
    images=table(out/'images.csv')
    floor={int(t['i']):int(t['floor']) for t in images if t['arm']=='raw'}
    selected=table(out/'measured.csv')
    result={'toy':smalltest(),'supplement':sha(out.parent/'checks.md')}
    for role,pairs in [('dev',data['pairs'][40:]),('fit',data['pairs'][:40])]:
        rows=[data[f'raw{i}'] for i in pairs.ravel()]
        info=incidence(rows,pool)
        t=np.array([max(floor[i],floor[j]) for i,j in pairs],dtype=np.int64)
        slopes=np.repeat(2*(72*24**2+6*24*768+24*24*t),2)
        prices,meta=solve(info,slopes,len(pool)-256)
        path=out/f'{role}-prices.npz'
        net.archive(path,prices)
        with np.load(path,allow_pickle=False) as frozen:
            result[role]=certificate(info,slopes,t,frozen,len(pool)-256)|meta|dict(proof=sha(path))
        for a in ('rank','uni','cost','freq','em'):
            actual=sum(int(j['total']) for j in selected if j['arm']==a and j['role']==role)
            assert result[role]['lower_with_pool']<=actual
        print(role,result[role],flush=True)
        save(out/f'{role}-price-proof.json',result[role])
    save(out/'certificate.json',result)
