"""Read exact fixed-length terminal probabilities without a full vocabulary matrix."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from cifar10_fm_endpoint_conditional import prepare, suffix


BLOCK = 512


def row_probabilities(block, n, words):
    if block.shape!=(n,words):
        raise ValueError("Unexpected projected terminal block shape")
    values=np.array(block,dtype=np.float64)
    if np.isnan(values).any() or np.isposinf(values).any() or not np.isfinite(values).any(axis=1).all():
        raise ValueError("An active row has invalid or empty mass")
    values -= np.logaddexp.reduce(values,axis=1,keepdims=True)
    return values


def conditional_weights(logp, extra, dp_row, left):
    available=left-extra
    if left<0 or left>=len(dp_row):
        raise ValueError("Remaining byte budget is outside the suffix table")
    result=logp+np.where(available>=0,dp_row[available.clip(min=0)],-np.inf)
    if not np.isfinite(result).any():
        raise ValueError("Conditional categorical row has zero mass")
    return result


def pick(weight, uniform):
    cdf=np.exp(weight-weight.max()).cumsum()
    value=uniform*cdf[-1]
    k=int(np.searchsorted(cdf,value,side="right"))
    if not 0<=k<len(weight) or not np.isfinite(weight[k]):
        raise ValueError("Random draw fell outside the positive CDF support")
    lo=cdf[k-1] if k else 0.
    margin=float(min(value-lo,cdf[k]-value)/cdf[-1])
    return k,margin


@dataclass
class Output:
    ids: np.ndarray
    grouped: np.ndarray
    dp: np.ndarray
    log_z: float
    path_nll: list[float]
    uniform_counts: list[int]
    rng_after: list[dict]
    min_margin: list[float]
    pass1: list[int]
    pass2: list[int]


def exact_tiles(read, n, widths, target, seeds, observer=None):
    widths=np.asarray(widths)
    if n<1 or widths.ndim!=1 or len(widths)<1 or not np.issubdtype(widths.dtype,np.integer) or (widths<1).any():
        raise ValueError("Invalid active count or vocabulary widths")
    widths=widths.astype(np.int64)
    lens=np.unique(widths)
    minimum=int(lens[0])
    extra=widths-minimum
    wanted=target-n*minimum
    if wanted<0 or wanted>n*int(lens[-1]-minimum):
        raise ValueError("Requested total length is impossible")
    blocks=[(i,min(i+BLOCK,n)) for i in range(0,n,BLOCK)]
    pass1=[]
    passes=[]
    grouped=np.zeros((n,len(lens)))
    if len(lens)>1:
        for start,end in blocks:
            tile=read(start,end)
            assert tile.shape==(end-start,len(widths))
            _, g, actual_lens,_=prepare(tile,widths,end-start)
            np.testing.assert_array_equal(lens,actual_lens)
            grouped[start:end]=g
            pass1.append(end-start)
            del tile,g
        dp=suffix(grouped,lens-minimum,wanted)
    else:
        dp=np.zeros((n+1,1))
    seeds=list(seeds)
    if not seeds:
        raise ValueError("At least one terminal random stream is required")
    rng=[np.random.default_rng(seed) for seed in seeds]
    remaining=[wanted]*len(rng)
    ids=np.empty((len(rng),n),dtype=np.int64)
    path=np.zeros(len(rng))
    margins=np.ones(len(rng))
    counts=[0]*len(rng)
    for start,end in blocks:
        values=row_probabilities(read(start,end),end-start,len(widths))
        if observer is not None:
            observer(start,values,dp,extra)
        for i,row in enumerate(values,start):
            for j,stream in enumerate(rng):
                weight=conditional_weights(row,extra,dp[i+1],remaining[j])
                k,margin=pick(weight,stream.random())
                ids[j,i]=k
                remaining[j]-=int(extra[k])
                path[j]+=row[k]
                margins[j]=min(margins[j],margin)
                counts[j]+=1
        passes.append(end-start)
        del values,row,weight
    assert all(k==0 for k in remaining) and all(c==n for c in counts)
    log_z=float(dp[0,wanted])
    return Output(ids,grouped,dp,log_z,(-path+log_z).tolist(),counts,[stream.bit_generator.state for stream in rng],
                  margins.tolist(),pass1,passes)


def array_digest(array):
    return sha256(array.tobytes()).hexdigest()


def fixtures():
    small=np.array([[0.,-1000.],[0.,-800.],[np.nan,np.nan]])
    widths=np.array([1,2])
    result=exact_tiles(lambda a,b:small[a:b],2,widths,3,[12,13])
    assert result.log_z==-800 and result.uniform_counts==[2,2]
    assert np.array_equal(result.ids,np.array([[0,1],[0,1]]))
    tied=np.array([0.,-np.inf,0.])
    assert pick(tied,.5)==(2,0.)   # Original right side skips a zero-mass plateau.
    for broken in (np.array([[0.,np.nan]]),np.array([[0.,np.inf]]),np.full((1,2),-np.inf)):
        try:
            exact_tiles(lambda a,b:broken[a:b],1,widths,2,[0])
        except ValueError:
            continue
        raise AssertionError("Invalid active rows accepted")
    try:
        exact_tiles(lambda a,b:np.array([[0.,-np.inf]]),1,widths,2,[5])
    except ValueError:
        zero=True
    else:
        raise AssertionError("Impossible conditional mass accepted")
    return {"pad_trailing_nan_excluded":True,"extreme_log_z":result.log_z,"right_boundary_tie":2,
            "zero_mass_rejected":zero,"rejected_nonfinite_rows":3}
