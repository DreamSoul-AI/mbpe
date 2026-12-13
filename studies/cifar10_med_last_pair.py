"""Fixed-point switching and lazy exact inverse CDF for one MED terminal intervention."""
from bisect import bisect_right
from itertools import accumulate
from pathlib import Path

import numpy as np

from cifar10_joint_propagation import OLD, base, codec, inputs, read, save, setup, sha
from cifar10_joint_trajectory import BINS

DEN = 1<<20
N = 3072
R = 4
ARMS = ('independent','near','far')
SIGNED = np.arange(-128,128)
ORDER = (SIGNED[np.lexsort((SIGNED,abs(SIGNED)))]%256).astype(int)
BIN = np.digitize(ORDER.astype(np.uint8).view(np.int8),BINS)


def geometry():
    grid = codec.med.offset_inverse(np.arange(N),32,32)
    groups = []
    for axis in range(2):
        for c in range(3):
            edges = []
            for i,j in np.ndindex(15,15):
                if (i+j)%2!=axis:
                    continue
                for k in range(2):
                    y,x = 1+2*i+(1-axis)*k,1+2*j+axis*k
                    edges.append(((y+axis,x+1-axis,c),(y,x,c)))
            b,a = map(np.array,zip(*sorted(edges)))
            others = np.roll(a,-len(a)//2,axis=0)
            dist = abs(b[:,:2]-others[:,:2]).sum(1)
            assert dist.min()>1 and np.all(abs(b-a).sum(1)==1)
            groups.append((axis,c,grid[tuple(a.T)],grid[tuple(b.T)],grid[tuple(others.T)],int(dist.min())))
    for source in [2,4]:
        rows = np.concatenate([np.r_[g[source],g[3]] for g in groups])
        assert np.unique(rows).size==len(rows)==2700
    return groups


def common_mass(left,right,flip):
    """Integer intersection lengths on a common denominator."""
    a,b = left.cumsum(),right.cumsum()
    if a[-1]!=b[-1]:
        raise ValueError('Totals differ')
    lo = np.r_[0,b[:-1]]
    if flip:
        lo,b = b[-1]-b,b[-1]-lo
    return np.maximum(0,np.minimum(a[:,None],b)-np.maximum(np.r_[0,a[:-1]][:,None],lo))


def fit_group(fit,axis,c,a,b,others,distance):
    left,right = fit[:,a].ravel(),fit[:,b].ravel()
    x,y = [np.bincount(v,minlength=256)[ORDER] for v in (left,right)]
    n = len(left)
    project = np.eye(8,dtype=np.int64)[BIN]
    counts = np.zeros((256,256),np.int64)
    np.add.at(counts,(left,right),1)
    joint = (project.T@counts[ORDER][:,ORDER]@project)/n
    ind = np.outer(x@project,y@project)/(n*n)
    candidates = []
    for flip in (False,True):
        common = common_mass(x,y,flip)
        np.testing.assert_array_equal(common.sum(0),y)
        np.testing.assert_array_equal(common.sum(1),x)
        direction = project.T@common@project/n-ind
        denominator = (direction**2).sum()
        rho = np.clip(((joint-ind)*direction).sum()/denominator,0,.95) if denominator else 0
        num = int(np.rint(rho*DEN))
        loss = float(np.sum((joint-ind-(num/DEN)*direction)**2))
        candidates.append(dict(reflect=flip,numerator=num,squared=loss))
    pick = min(candidates,key=lambda v:v['squared'])
    return dict(axis=('horizontal','vertical')[axis],channel=c,n=n,pairs=len(b),min_far=distance,
                independent_error=float(np.sum((joint-ind)**2)),options=candidates,**pick)


def integer_cdf(weights):
    if weights.dtype!=np.float32 or not np.isfinite(weights).all() or np.any(weights<0):
        raise ValueError('Invalid classifier weights')
    # Every nonnegative finite binary32 is an integer multiple of 2^-149.
    cdf = list(accumulate(map(int,np.ldexp(weights.astype(np.float64),149).tolist())))
    if not cdf or cdf[-1]<=0:
        raise ValueError('Empty support')
    return cdf


def exact_pick(cdf,prefix,flip,extra):
    """Accept only when all random tails in the current dyadic interval agree."""
    bits = 64
    for depth in range(9):
        q = (1<<bits)-1-prefix if flip else prefix
        a = (q*cdf[-1])>>bits
        b = ((q+1)*cdf[-1]-1)>>bits
        j = bisect_right(cdf,a)
        if b<cdf[j]:
            return j,depth
        if depth<8:
            prefix = (prefix<<64)+extra(depth)
            bits += 64
    raise ArithmeticError('Unresolved CDF boundary')


def tests():
    # Include exact zero weights, unequal support and repeated CDF endpoints.
    a,b = np.array([0,3,1,4]),np.array([2,0,5,1])
    for flip in (False,True):
        table = common_mass(a,b,flip)
        all_pairs = np.zeros_like(table)
        for u in range(8):
            i = exact_pick(a.cumsum().tolist(),u<<61,False,None)[0]
            j = exact_pick(b.cumsum().tolist(),u<<61,flip,None)[0]
            all_pairs[i,j] += 1
        np.testing.assert_array_equal(all_pairs,table)
        for k in (0,1,DEN//2,DEN-1):
            joint = (DEN-k)*np.outer(a,b)+k*8*table
            np.testing.assert_array_equal(joint.sum(1),a*DEN*8)
            np.testing.assert_array_equal(joint.sum(0),b*DEN*8)
    edge = (1<<64)//3
    assert exact_pick([1,3],edge,False,lambda i:0)==(0,1)
    assert exact_pick([1,3],edge,False,lambda i:(1<<64)-1)==(1,1)
    try:
        exact_pick([1,3],edge,False,lambda i:edge)
    except ArithmeticError:
        pass
    else:
        raise AssertionError('Boundary should fail closed')
    for v in ([0,0],[np.nan,1],[1,-1],[1,np.inf]):
        try:
            integer_cdf(np.array(v,np.float32))
        except ValueError:
            continue
        raise AssertionError('Invalid mass accepted')
    assert integer_cdf(np.array([2.**-149,1],np.float32))==[1,(1<<149)+1]
    return dict(marginals=True,integer_edge=True,refusal=True,subnormal=True)


def fit(out):
    with np.load(OLD/'fit-tokens.npz') as z:
        ids = z['med']
    assert ids.shape==(80,N)
    for x,row in zip(inputs(),ids,strict=True):
        np.testing.assert_array_equal(codec.med.scan(codec.med.residual(x,'med')),row)
    groups = geometry()
    params = [fit_group(ids,*g) for g in groups]
    with (out/'pairs.npz').open('xb') as f:
        np.savez_compressed(f,order=ORDER,groups=np.concatenate([np.full(len(g[2]),i)
             for i,g in enumerate(groups)]),**{key:np.concatenate([g[i] for g in groups])
             for i,key in enumerate(('a','b','far'),2)})
    files = [Path(__file__),out.parent/'protocol.md',out/'pairs.npz',OLD/'fit-tokens.npz',
             OLD/'panels.json',OLD/'fm-lock.json',Path(base.byte.shards.__file__)]
    save(out/'lock.json',dict(groups=params,denominator=DEN,tests=tests(),inputs={str(p):sha(p) for p in files},
         arms=list(ARMS),seeds=list(base.SEEDS),roster=read(OLD/'fm-lock.json')['roster'],
         replicate_count=R,formal=False))
    print([(p['axis'],p['channel'],p['reflect'],p['numerator']/DEN,p['min_far']) for p in params])


def locked(out):
    lock = read(out/'lock.json')
    assert all(sha(Path(p))==h for p,h in lock['inputs'].items())
    assert lock['seeds']==list(base.SEEDS) and lock['arms']==list(ARMS)
    return lock


if __name__=='__main__':
    out,phase = setup()
    assert phase=='fit'
    fit(out)
