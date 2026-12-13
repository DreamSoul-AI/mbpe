"""Only the final independent product at a fixed state is conditioned here."""
from itertools import product
from pathlib import Path
from time import perf_counter
from math import fsum, log, sqrt

import numpy as np
import torch
from PIL import Image

import cifar10_fm_escape_read as prior
from cifar10_fm_escape_read import old, grammar, ARMS, guard, archive, setup, read, save, sha, tab

BASE=Path('tmp/2026-12-13-cifar-escape-read/run-r01')
BUDGET=3072
MAX_TABLE=128*1024**2
CAP=600
TOL=1e-7


def edges(widths,esc):
    """Normal state emits words or requests a descriptor. Descriptor consumes one byte."""
    if not 0<esc<len(widths) or widths[esc]!=0 or np.any(np.delete(widths,esc)<=0):
        raise ValueError('bad alphabet')
    return ([(0,0,int(w),np.flatnonzero(widths==w)) for w in np.unique(widths) if w>0]
            +[(0,1,0,np.array([esc])),(1,0,1,np.arange(esc))])


def setup_law(logits,widths,esc):
    if logits.ndim!=2 or len(logits)==0 or logits.shape[1]!=len(widths):
        raise ValueError('shape')
    if np.isnan(logits).any() or np.isposinf(logits).any() or not np.isfinite(logits).any(1).all():
        raise ValueError('no valid distribution')
    lp=logits.astype(np.float64)
    lp-=np.logaddexp.reduce(lp,axis=1,keepdims=True)
    arc=[(s,t,w,np.logaddexp.reduce(lp[:,cols],axis=1)) for s,t,w,cols in edges(widths,esc)]
    return lp,arc


def suffix(n,limit,arc):
    if limit<0 or 16*(n+1)*(limit+1)>MAX_TABLE:
        raise ValueError('invalid or over budget')
    z=np.full((n+1,2,limit+1),-np.inf)
    z[n,0,0]=0.
    for i in range(n-1,-1,-1):
        for s,t,w,p in arc:
            if w<=limit:
                dest=z[i,s,w:]
                np.logaddexp(dest,z[i+1,t,:limit+1-w]+p[i],out=dest)
    if not np.isfinite(z[0,0,-1]):
        raise ValueError('empty accepting event')
    return z


def grammar_only(n,arc):
    # Independent of the byte-budget table. Conditional moments given grammar success.
    mass=np.array([0.,-np.inf])
    mean=np.zeros(2)
    var=np.zeros(2)
    for i in range(n-1,-1,-1):
        m=np.full(2,-np.inf)
        for s,t,w,p in arc:
            m[s]=np.logaddexp(m[s],p[i]+mass[t])
        mu=np.zeros(2)
        v=np.zeros(2)
        for s,t,w,p in arc:
            if np.isfinite(m[s]):
                mu[s]+=np.exp(p[i]+mass[t]-m[s])*(w+mean[t])
        for s,t,w,p in arc:
            if np.isfinite(m[s]):
                v[s]+=np.exp(p[i]+mass[t]-m[s])*(var[t]+(w+mean[t]-mu[s])**2)
        mass,mean,var=m,mu,v
    return float(mass[0]),float(mean[0]),sqrt(var[0])


def options(z,i,state,left,widths,esc):
    if state:
        ids=np.arange(esc)
        ends=np.zeros(esc,dtype=int)
        costs=np.ones(esc,dtype=int)
    else:
        ids=np.arange(len(widths))
        ends=(ids==esc).astype(int)
        costs=widths
    ok=costs<=left
    ids,ends,rem=ids[ok],ends[ok],left-costs[ok]
    tail=z[i+1,ends,rem]
    keep=np.isfinite(tail)
    return ids[keep],ends[keep],rem[keep],tail[keep]


def draw(lp,z,widths,esc,u):
    if u.shape!=(len(lp),) or not np.all((u>=0)&(u<1)):
        raise ValueError('uniform stream')
    state,left=0,z.shape[2]-1
    path=[]
    info=[]
    for i,r in enumerate(u):
        ids,ends,rem,tail=options(z,i,state,left,widths,esc)
        score=lp[i,ids]+tail
        if not np.isfinite(score).any():
            raise ValueError('no conditional support')
        cdf=np.exp(score-score.max()).cumsum()
        loc=r*cdf[-1]
        k=int(np.searchsorted(cdf,loc,side='right'))
        if k>=len(ids) or not np.isfinite(score[k]):
            raise ValueError('numeric CDF boundary')
        token=ids[k]
        logp=score[k]-z[i,state,left]
        info.append((state,left,len(ids),logp,lp[i,token],float(np.min(np.abs(cdf-loc)))/cdf[-1]))
        state,left=int(ends[k]),int(rem[k])
        path.append(token)
    if state or left:
        raise ValueError('incomplete endpoint')
    return np.array(path,dtype=np.int64),np.array(info)


def compare_laws(z,arc):
    """Full-support only. Integrate both path laws and their affinity over merged states."""
    n,_,size=z.shape
    # compact [law, grammar state, remaining bytes]
    occ=np.zeros((3,2,size))
    occ[:,0,-1]=1.
    el=np.zeros(2)
    error=0.
    for i in range(n-1):
        nxt=np.zeros_like(occ)
        local_mass=np.zeros((2,size))
        for s,t,w,p in arc:
            if w<size:
                local_mass[s,w:]+=np.exp(p[i])*np.isfinite(z[i+1,t,:size-w])
        alive=local_mass>0
        assert np.array_equal(alive,np.isfinite(z[i]))
        local_mass[~alive]=1.
        el+=(occ[:2]*np.log(local_mass)).sum((1,2))
        for s,t,w,p in arc:
            if w>=size:
                continue
            pred=z[i,s,w:]
            follow=z[i+1,t,:size-w]
            possible=np.isfinite(follow)
            q=(np.exp(p[i])/local_mass[s,w:])*possible
            logp=np.full(len(q),-np.inf)
            np.subtract(follow,pred,out=logp,where=possible)
            a=np.exp(logp+p[i])
            nxt[0,t,:size-w]+=occ[0,s,w:]*q
            nxt[1,t,:size-w]+=occ[1,s,w:]*a
            nxt[2,t,:size-w]+=occ[2,s,w:]*np.sqrt(a*q)
        occ=nxt
        error=max(error,float(np.abs(occ[:2].sum((1,2))-1).max()))
    assert error<TOL and np.allclose(occ[:2,0,0],1,atol=TOL,rtol=0)
    logz=z[0,0,-1]
    kl=np.array([logz-el[0],el[1]-logz])
    aff=float(occ[2,0,0])
    assert kl.min()>-TOL and 0<=aff<=1+TOL
    return dict(kl_local_exact=float(kl[0]),kl_exact_local=float(kl[1]),affinity=aff,
                tv_lower=max(0.,1-aff),tv_upper=sqrt(max(0.,1-aff**2)),occupancy_error=error)


def enumerate_paths(n,widths,esc):
    for path in product(range(len(widths)),repeat=n):
        state=0
        count=0
        for token in path:
            if state and token>=esc:
                break
            count+=1 if state else int(widths[token])
            state=int(token==esc)
        else:
            if not state:
                yield path,count


def trial(probs,widths,esc,target):
    n=len(probs)
    legal=dict(enumerate_paths(n,widths,esc))
    prob={k:np.prod(probs[np.arange(n),k]) for k in legal}
    accept=[k for k in legal if legal[k]==target]
    Z=fsum(prob[k] for k in accept)
    lp,arc=setup_law(np.log(probs),widths,esc)
    z=suffix(n,target,arc)
    alpha=compare_laws(z,arc)
    g,avg,sd=grammar_only(n,arc)
    assert abs(g-log(fsum(prob.values())))<1e-9 and abs(z[0,0,-1]-log(Z))<1e-9
    mu=fsum(legal[k]*prob[k] for k in legal)/fsum(prob.values())
    variance=fsum((legal[k]-mu)**2*prob[k] for k in legal)/fsum(prob.values())
    assert max(abs(avg-mu),abs(sd**2-variance))<1e-9
    next_tokens={}
    for k in accept:
        for i,token in enumerate(k):
            next_tokens.setdefault(k[:i],set()).add(token)
    q=[]
    for k in accept:
        state,left=0,target
        l=e=1.
        for i,token in enumerate(k):
            ids,ends,rem,b=options(z,i,state,left,widths,esc)
            assert set(ids)==next_tokens[k[:i]]
            j=ids.tolist().index(token)
            l*=probs[i,token]/probs[i,ids].sum()
            e*=np.exp(lp[i,token]+b[j]-z[i,state,left])
            state,left=ends[j],rem[j]
        assert abs(e-prob[k]/Z)<1e-9
        q.append(l)
    p=np.array([prob[k]/Z for k in accept])
    q=np.array(q)
    assert abs(q.sum()-1)<1e-9
    tv=.5*np.abs(q-p).sum()
    assert abs(np.sum(p*np.log(p/q))-alpha['kl_exact_local'])<1e-9
    assert abs(np.sum(q*np.log(q/p))-alpha['kl_local_exact'])<1e-9
    assert abs(np.sqrt(p*q).sum()-alpha['affinity'])<1e-9
    assert alpha['tv_lower']-1e-9<=tv<=alpha['tv_upper']+1e-9
    # Exhaustive conditional CDF via sums over complete accepted paths.
    u=np.random.default_rng(829).random(n)
    ids,trace=draw(lp,z,widths,esc,u)
    prefix=()
    for i,r in enumerate(u):
        weights=np.bincount([k[i] for k in accept if k[:i]==prefix],
                            weights=[prob[k] for k in accept if k[:i]==prefix],minlength=len(widths))
        prefix+=(int(np.searchsorted(weights.cumsum(),r*weights.sum(),side='right')),)
    assert ids.tolist()==list(prefix)
    return dict(n=n,bytes=target,count=len(p),Z=Z,tv=tv,**alpha)


def test(out):
    checks=[]
    for n in range(1,6):
        widths=np.array([1,1,0,2,4])
        p=np.random.default_rng(20261213+n).integers(1,11,(n,5))
        for goal in sorted({b for _,b in enumerate_paths(n,widths,2)}):
            checks.append(trial(p/p.sum(1,keepdims=True),widths,2,goal))
    assert max(r['tv'] for r in checks)>.05 and min(r['tv'] for r in checks)<1e-9
    w=np.array([1,0,4])
    def solve(scores,b):
        lp,arc=setup_law(np.array(scores,float),w,1)
        return lp,suffix(len(lp),b,arc)
    bad=[]
    for name,scores,goal in [('gap',[[0,0,0]],2),('truncated',[[0,0,0]],0),
         ('zero row',[[-np.inf]*3],1),('nan',[[0,np.nan,0]],1),('inf',[[0,0,np.inf]],1),
         ('zero accepting mass',[[0,0,-np.inf],[0,0,-np.inf]],8),
         ('consecutive escapes',[[-np.inf,0,-np.inf]]*2,1)]:
        try:
            solve(scores,goal)
        except ValueError as exc:
            bad.append([name,str(exc)])
        else:
            raise AssertionError(name)
    lp,z=solve([[0,-np.inf,-1100]]*3,12)
    assert z[0,0,12]==-3300 and draw(lp,z,w,1,np.zeros(3))[0].tolist()==[2]*3
    lp,z=solve([[-np.inf,0,-np.inf],[0,-np.inf,-np.inf]],1)
    assert draw(lp,z,w,1,np.zeros(2))[0].tolist()==[1,0]
    lp,z=solve([[0,0,0],[0,0,0]],5)
    assert draw(lp,z,w,1,np.array([.5,.0]))[0].tolist()==[2,0]
    save(out/'tests.json',dict(protocol=sha(out.parent/'protocol.md'),cases=checks,refused=bad,
          rare_logZ=-3300,tie='right',independent=sha(out.parent/'audit'/'tiny.json')))
    print(len(checks),max(r['tv'] for r in checks),len(bad))


def prior_check(out):
    guard()
    tests=read(out/'tests.json')
    assert tests['protocol']==sha(out.parent/'protocol.md')
    assert tests['independent']==sha(out.parent/'audit'/'tiny.json')
    lock=prior.locked(BASE)
    samples=read(BASE/'samples.json')
    report=read(BASE/'report.json')
    assert report['samples_sha']==sha(BASE/'samples.json') and samples['lock']==sha(BASE/'lock.json')
    assert report['features_sha']==sha(BASE/'features.npz') and not report['formal_read']
    assert len(lock['roster'])==12 and all(samples['totals'][a]['valid']==12 for a in ARMS)
    assert sha(BASE/'samples.json')==read(BASE.parent/'audit'/'endpoints.json')['results']['receipt']
    return lock,samples,report


def load_frozen(i,key,samples,nets):
    observed={}
    for arm in ARMS:
        path=BASE/arm/f'{i:02}.npz'
        meta=samples['rows'][arm][i]
        assert all(meta[k]==v for k,v in key.items()) and meta['failure'] is None
        assert sha(path)==meta['archive'] and sha(path.with_suffix('.state.npz'))==meta['state']
        assert sha(path.with_suffix('.png'))==meta['png']
        with np.load(path.with_suffix('.state.npz')) as z:
            x=torch.from_numpy(z['last_input'])[None]
            np.testing.assert_array_equal(z['clock'],np.arange(16)/16)
            logits=nets[arm](x,torch.tensor([15/16]),torch.ones_like(x,dtype=torch.bool))[0].T.numpy()
            np.testing.assert_array_equal(logits,z['logits'],strict=True)
            assert np.isfinite(logits).all() and logits.shape==(meta['width'],256)
            observed[arm]=z['logits']
        with np.load(path) as rec:
            with Image.open(path.with_suffix('.png')) as f:
                np.testing.assert_array_equal(np.asarray(f),rec['rgb'],strict=True)
            if arm=='raw':
                np.testing.assert_array_equal(rec['rgb'],old.pilot.pixels(old.pilot.pixel_rows(prior.RAW_WORDS,rec['ids'])),strict=True)
            else:
                observed.update(ids=rec['ids'],free=rec['free'],rgb=rec['rgb'])
    return observed


def once(out,i,key,observed,words,rare,widths,reach):
    n=key['bpe_length']
    rng=key['constraint_seed']
    x=observed['escape']
    tick=perf_counter()
    ids,oldstat=old.project(x,widths,reach,rng)
    local_seconds=perf_counter()-tick
    np.testing.assert_array_equal(ids,observed['ids'])
    np.testing.assert_array_equal(old.decode(ids,words,rare),observed['rgb'],strict=True)
    reason,free_len=old.free_status(observed['free'],widths)
    assert reason=='invalid_descriptor'
    tick=perf_counter()
    lp,arc=setup_law(x,widths,128)
    groups=perf_counter()-tick
    tick=perf_counter()
    z=suffix(n,BUDGET,arc)
    build=perf_counter()-tick
    logz=float(z[0,0,-1])
    guard()
    tick=perf_counter()
    u=np.random.default_rng(rng).random(n)
    e,trace=draw(lp,z,widths,128,u)
    sample_seconds=perf_counter()-tick
    assert old.free_status(e,widths)==(None,BUDGET)
    tick=perf_counter()
    rgb=old.decode(e,words,rare)
    decode_seconds=perf_counter()-tick
    assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
    raw_path=fsum(lp[np.arange(n),e])
    path=fsum(trace[:,3])
    error=abs(path-(raw_path-logz))
    assert error<TOL and trace[:,5].min()>0
    tick=perf_counter()
    for s in (0,1):
        # Boolean support must coincide at all states, including unreachable prefixes.
        assert np.array_equal(np.isfinite(z[:,s]),reach[s,n::-1])
    logg,mu,sd=grammar_only(n,arc)
    assert logz<=logg+TOL and logg<=TOL
    divergence=compare_laws(z,arc)
    validation=perf_counter()-tick
    pathfile=out/'exact'/f'{i:02}.npz'
    archive(pathfile,dict(ids=e.astype(np.uint8),rgb=rgb,u=u,logZ=np.array(logz),logG=np.array(logg),
                          trace=trace,local=ids,free=observed['free']))
    with pathfile.with_suffix('.png').open('xb') as fp:
        Image.fromarray(rgb).save(fp,format='PNG')
    with Image.open(pathfile.with_suffix('.png')) as f:
        np.testing.assert_array_equal(np.asarray(f),rgb,strict=True)
    return dict(**key,index=i,failure=None,free_failure=reason,free_bytes=free_len,
        logZ=logz,logG=logg,log_length_given_grammar=logz-logg,grammar_bytes_mean=mu,
        grammar_bytes_sd=sd,log_cond_path=path,log_free_path=raw_path,chain_error=error,
        min_cdf_margin=float(trace[:,5].min()),**divergence,changed_tokens=int((ids!=e).sum()),
        changed_channels=int((rgb!=observed['rgb']).sum()),changed_pixels=int(np.any(rgb!=observed['rgb'],2).sum()),
        local_markers=oldstat['escape_markers'],exact_markers=int((e==128).sum()),
        local_merges=int((ids>128).sum()),exact_merges=int((e>128).sum()),
        local_candidates=oldstat['allowed_total'],exact_candidates=int(trace[:,2].sum()),
        cells=z.size,table_bytes=z.nbytes,group_transitions=n*sum(BUDGET+1-w for s,t,w,p in arc),
        local_s=local_seconds,groups_s=groups,build_s=build,draw_s=sample_seconds,decode_s=decode_seconds,
        audit_s=validation,file=sha(pathfile),png=sha(pathfile.with_suffix('.png')),rgb_sha=prior.frozen.digest(rgb))


@torch.inference_mode()
def exact(out):
    lock,previous,report=prior_check(out)
    nets={a:prior.model_for(a,lock['training'][a]['weights']) for a in ARMS}
    widths=np.array(lock['widths'],np.int16)
    words,rare=old.codebook_words(**read(prior.BOOK/'codebook.json'))
    assert list(map(len,words))==widths.tolist()
    panel=lock['roster']
    max_n=max(k['bpe_length'] for k in panel)
    assert 16*(max_n+1)*(BUDGET+1)<=MAX_TABLE
    directory=out/'exact'
    directory.mkdir()
    started=perf_counter()
    reach=old.reachable(widths,max_n,BUDGET)
    reach_s=perf_counter()-started
    rows=[]
    for i,key in enumerate(panel):
        try:
            guard()
            if perf_counter()-started>CAP:
                raise TimeoutError('CPU budget')
            obs=load_frozen(i,key,previous,nets)
            row=once(out,i,key,obs,words,rare,widths,reach)
            assert perf_counter()-started<=CAP
        except Exception as exc:
            save(out/'stop.json',dict(completed=rows,attempted=i+1,planned=12,error=repr(exc),item=key))
            raise
        save(directory/f'{i:02}.json',row)
        rows.append(row)
        print(i,row['logZ'],row['kl_exact_local'],row['tv_lower'],row['changed_pixels'],flush=True)
    save(out/'rows.json',rows)
    tab(out/'rows.csv',rows)
    save(out/'receipt.json',dict(elapsed=perf_counter()-started,shared_reach_s=reach_s,
         shared_reach_bytes=reach.nbytes,attempts=len(rows),valid=12,tests=sha(out/'tests.json'),
         source=sha(BASE/'report.json'),panel=sha(out/'rows.json'),source_lock=sha(BASE/'lock.json'),
         previous_audit=sha(BASE.parent/'audit'/'endpoints.json'),formal_read=False))


@torch.inference_mode()
def score(out):
    lock,samples,previous=prior_check(out)
    receipt=read(out/'receipt.json')
    assert receipt['source']==sha(BASE/'report.json') and receipt['panel']==sha(out/'rows.json')
    assert receipt['valid']==receipt['attempts']==12
    data=prior.panels(BASE,lock,samples)
    rows=read(out/'rows.json')
    images=[]
    for i,(row,key) in enumerate(zip(rows,lock['roster'],strict=True)):
        assert row['failure'] is None and all(row[k]==v for k,v in key.items())
        path=out/'exact'/f'{i:02}.npz'
        assert sha(path)==row['file'] and sha(path.with_suffix('.png'))==row['png']
        with Image.open(path.with_suffix('.png')) as f:
            rgb=np.asarray(f)
            assert prior.frozen.digest(rgb)==row['rgb_sha']
            images.append(rgb)
    data['exact']=np.stack(images)
    _,ref,labels,roles=prior.truth()
    assert roles['seen_diagnostic']==lock['reference'] and labels.tolist()==lock['labels']
    asset=prior.metric.cover.ASSET
    assert all(sha(asset/k)==v for k,v in lock['assets'].items())
    net=prior.metric.ViTForImageClassification.from_pretrained(str(asset),local_files_only=True).eval()
    pre=prior.metric.ViTImageProcessor.from_pretrained(str(asset),local_files_only=True)
    features={}
    with np.load(BASE/'features.npz') as f:
        for name in ('gp','rp','labels'):
            features[name]=f[name]
        np.testing.assert_array_equal(features['labels'],labels)
        for k,rgb in (data|dict(reference=ref)).items():
            guard()
            feat=prior.metric.cover.features(rgb,net,pre)
            if k!='exact':
                np.testing.assert_array_equal(feat,f[k],strict=True)
            features[k]=feat
    archive(out/'features.npz',features)
    radius=lock['coverage_radius']
    contrasts={}
    for a,b in [('escape','exact'),('raw','exact'),('raw','escape')]:
        contrasts[b+'_minus_'+a]=prior.scores_pair((a,b),features,radius)
    assert contrasts['escape_minus_raw']==previous['main']
    a=contrasts['exact_minus_escape']
    b=contrasts['exact_minus_raw']
    draws={}
    for key in data:
        decomp=prior.metric.Decomposition(features[key],features['reference'],features['reference'])
        draws[key]=decomp.evaluate(features['gp'],features['rp'],unbiased=True)[:,0]
    half=prior.anchors.base.summarize((a['paired']['estimate']+b['paired']['estimate'])/2,
          draws['exact']-(draws['escape']+draws['raw'])/2)
    def better(d):
        return d['paired']['estimate']<=-.1 and d['paired']['conditional_95_basic'][1]<0 and d['coverage_difference']>=0
    gates=dict(mechanism=better(a),half=half['conditional_95_basic'][1]<0,
               flips=better(b) and b['exact']['coverage']['covered']>0)
    report=dict(**contrasts,half=half,gates=gates,coverage_radius=radius,
                features=sha(out/'features.npz'),receipt=sha(out/'receipt.json'),formal_read=False)
    save(out/'report.json',report)
    for k,d in contrasts.items():
        print(k,d['paired'],d['coverage_difference'])
    print(half,gates)


if __name__=='__main__':
    out,phase=setup()
    guard()
    if phase=='test':
        test(out)
    elif phase=='exact':
        exact(out)
    elif phase=='score':
        score(out)
    else:
        raise ValueError(phase)
    guard()
