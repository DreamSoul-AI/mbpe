"""Pixel-only interventions on immutable native token streams, CIFAR development panel."""
import csv
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from PIL import Image
from cifar10_five_init import (metrics,prior,interval,guard,setup,archive,read,save,sha,digest,
                               discrete,write_csv,emit,FIT80)

SRC=Path('tmp/2026-12-13-cifar-seed-init/run-r01')
SEEDS=(291203,291204,291205)
TIERS=(0,38)
ARMS=('raw','bpe')
OPS=('O','W','X')
SIZE=3072
IDENTITY=np.arange(SIZE,dtype=np.int32)
CHANNEL=IDENTITY%3
BLOCK=(IDENTITY//12//16//4)*4+(IDENTITY//12%16//4)
GRID=IDENTITY.reshape(16,16,2,2,3).transpose(0,2,1,3,4).reshape(32,32,3)
FUN={}


def main():
    out,stage=setup()
    guard()
    FUN[stage](out)


def table(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def book():
    v=read(FIT80/'report.json')
    assert v['scan']=='RGB 2x2' and not v['formal_reference_loaded']
    assert sha(FIT80/'fit80-bpe.json')==v['fit80_sha256']
    assert v['fit_identity']==read(SRC/'qualification.json')['fit']
    w=[bytes.fromhex(x) for x in v['fit80_words']]
    assert len(set(w))==len(w)==1280 and w[:256]==[bytes([i]) for i in range(256)]
    return w


def upper(x):
    # The majority value has at least max(2m-n,0) unavoidable fixed positions.
    n=len(x)
    if n<2:return 0
    m=max(Counter(x).values())
    return n-max(2*m-n,0)


def channel_cap(word):
    return sum(upper(word[j::3]) for j in range(3))


def unscan(x):
    rgb=x[GRID]
    np.testing.assert_array_equal(rgb,discrete.pilot.pixels(x),strict=True)
    return rgb


def key(seed,p,arm):
    return f'{seed}_{p}_{arm}'


def bind(out):
    panel=read(SRC/'panel.json')
    q=read(SRC/'qualification.json')
    assert not panel['formal'] and not q['formal'] and len(set(q['fit']+q['refs']))==100
    for f in ('origins','budget','pixels'):
        assert sha(SRC/(f+('.npz' if f=='pixels' else '.csv')))==panel[f]
    assert sha(SRC/'features.npz')==read(SRC/'scores.json')['sha']
    files=[out.parent/'protocol.md',FIT80/'report.json',FIT80/'fit80-bpe.json',
           *[SRC/f for f in ('panel.json','qualification.json','origins.csv','budget.csv','pixels.npz','features.npz','scores.json')]]
    for path in files:
        if str(path) in q['files']:assert sha(path)==q['files'][str(path)]
    w=book()
    entries=[]
    for i,b in enumerate(w):
        entries.append(dict(id=i,width=len(b),hex=b.hex(),all_equal=len(set(b))==1,
                            periodic3=b[3:]==b[:-3],max_channel_changes=channel_cap(b)))
    write_csv(out/'dictionary.csv',entries)
    lengths=np.array(list(map(len,w)))
    index={(row['key'],int(row['i'])):row for row in table(SRC/'origins.csv')}
    prices={row['key']:row for row in table(SRC/'budget.csv')}
    records=[]
    arrays={}
    failures=[]
    with np.load(SRC/'pixels.npz') as z:
        assert [digest(x) for x in z['reference']]==q['refs']
        for seed in SEEDS:
            for p in TIERS:
                for arm in ARMS:
                    name=key(seed,p,arm)
                    images=z[name]
                    slots=cost=0
                    for i,identity in enumerate(q['roster'][str(seed)]):
                        guard()
                        row=index[name,i]
                        src=Path(row['source'])
                        try:
                            assert not row['failure'] and sha(src)==row['sha']
                            assert all(row[field]==str(v) for field,v in identity.items())
                            if p:
                                old=q['arms'][name][i]
                                assert Path(old['path'])==src and row['sha']==old['sha256']
                                assert old['checkpoint_sha256']==q['training'][name]['sha256']
                            else:
                                assert src==SRC/name/f'{i:02d}.npz'
                                old=read(src.with_suffix('.json'))
                                assert old['sha']==row['sha'] and old['init']==q['initials'][f'{seed}_{arm}']['full']
                            with np.load(src) as packet:
                                tokens=packet['ids']
                                rgb=packet['rgb']
                                multi=tokens.ndim==3
                                if multi:
                                    assert p==38 and arm=='bpe' and tokens.shape[:2]==(2,16)
                                    tokens,rgb=tokens[0,0],rgb[0,0]
                                else:rgb=rgb.reshape(32,32,3)
                            n=SIZE if arm=='raw' else identity['bpe_length']
                            assert tokens.dtype.kind in 'iu' and tokens.shape==(int(row['n']),)==(n,)
                            assert tokens.min()>=0 and tokens.max()<(256 if arm=='raw' else 1280)
                            assert digest(tokens)==row['ids'] and digest(rgb)==row['rgb']
                            x=discrete.pilot.pixel_rows(w,tokens)
                            np.testing.assert_array_equal(unscan(x),rgb,strict=True)
                            np.testing.assert_array_equal(images[i],rgb,strict=True)
                            assert n*32*(13*24*3+24*24*3+24*(256 if arm=='raw' else 1280))==int(row['flop'])
                            arrays[f'{name}_{i:02}']=tokens
                            widths=lengths[tokens]
                            slots+=n
                            cost+=int(row['flop'])
                            records.append(dict(**row,arm=arm,stage=p,selection='[0,0]' if multi else 'native',
                                byte_count=len(x),width_digest=digest(widths),multi_bytes=int(widths[widths>1].sum())))
                        except (ValueError,KeyError,AssertionError,OSError) as e:
                            failures.append([name,i,str(e)])
                    if not failures:
                        assert slots==int(prices[name]['slots']) and cost==int(prices[name]['request_total'])
    save(out/'failures.json',dict(expected=144,failed=failures,valid=len(records)))
    assert not failures and len(records)==144
    archive(out/'ids.npz',arrays)
    write_csv(out/'origins.csv',records)
    by_width=[]
    for l in np.unique(lengths):
        rows=[v for v in entries if v['width']==l]
        by_width.append(dict(length=int(l),n=len(rows),equal=sum(v['all_equal'] for v in rows),
                             period3=sum(v['periodic3'] for v in rows),mutable=sum(v['max_channel_changes']>0 for v in rows)))
    save(out/'lock.json',dict(files={str(f):sha(f) for f in files},ids=sha(out/'ids.npz'),dictionary=sha(out/'dictionary.csv'),
                              width=by_width,origins=sha(out/'origins.csv'),formal=False))
    print('Bound',len(records),'native streams',by_width)

FUN['bind']=bind

def locked(out):
    q=read(out/'lock.json')
    assert not q['formal']
    for f,h in q['files'].items():
        assert sha(Path(f))==h
    assert sha(out/'origins.csv')==q['origins'] and sha(out/'ids.npz')==q['ids']
    return q


def positions(lengths):
    starts=np.cumsum(lengths)-lengths
    assert lengths.min()>0 and lengths.sum()==SIZE
    owner=np.repeat(np.arange(len(lengths)),lengths)
    width=lengths[owner]
    w=IDENTITY.copy()
    x=IDENTITY.copy()
    buckets=defaultdict(list)
    crossing=0
    for i in np.flatnonzero(lengths>1):
        a,b=int(starts[i]),int(starts[i]+lengths[i])
        for c in range(3):
            w[a+c:b:3]=IDENTITY[a+c:b:3][::-1]
        if np.all(BLOCK[a:b]==BLOCK[a]):
            buckets[int(BLOCK[a]),b-a,a%3].append(a)
        else:crossing+=b-a
    for (_,n,_),group in buckets.items():
        for a,b in zip(group,group[1:]+group[:1]):
            x[a:a+n]=IDENTITY[b:b+n]
    for perm in (w,x):
        assert np.array_equal(np.sort(perm),IDENTITY)
        assert np.array_equal(CHANNEL[perm],CHANNEL)
        assert np.array_equal(width[perm],width)
        assert np.array_equal(perm[width==1],IDENTITY[width==1])
    assert np.array_equal(owner[w],owner)
    assert np.array_equal(BLOCK[x],BLOCK)
    assert np.array_equal(x-starts[owner[x]],IDENTITY-starts[owner])
    assert np.all(owner[x[x!=IDENTITY]]!=owner[x!=IDENTITY])
    return dict(O=IDENTITY,W=w,X=x),owner,width,buckets,crossing


def upper_limits(x,widths,buckets):
    w=sum(channel_cap(x[a:a+n]) for a,n in zip(np.cumsum(widths)-widths,widths) if n>3)
    # Independent column permutations relax the whole-token donor requirement.
    bound=0
    for (_,n,_),starts in buckets.items():
        if len(starts)>1:
            for j in range(n):
                bound+=upper(x[np.asarray(starts)+j])
    return w,bound


def hist(x):
    return np.stack([np.bincount(x[j::3],minlength=256) for j in range(3)])


def geometry(x,y,p,owners):
    u=GRID
    out={}
    for axis,(a,b) in dict(h=(u[:,:-1],u[:,1:]),v=(u[:-1],u[1:])).items():
        for group,mask in [('all',np.ones_like(a,dtype=bool)),('in',owners[a]==owners[b]),('out',owners[a]!=owners[b])]:
            left,right=a[mask],b[mask]
            old=x[left].astype('i2')-x[right]
            new=y[left].astype('i2')-y[right]
            distances=np.abs(COORDS[p[left]]-COORDS[p[right]]).sum(1)
            prefix=axis+'_'+group+'_'
            out.update({prefix+'n':len(left),prefix+'abs':int(np.abs(new).sum()),
                prefix+'touched':int(((x[left]!=y[left])|(x[right]!=y[right])).sum()),
                prefix+'gradient_changed':int((old!=new).sum()),prefix+'lost_adj':int((distances!=1).sum())})
    for group in ('all','in','out'):
        den=sum(out[f'{axis}_{group}_n'] for axis in 'hv')
        num=sum(out[f'{axis}_{group}_abs'] for axis in 'hv')
        out[group+'_mad']=num/den if den else None
    out['color_mad']=float(np.abs(y.reshape(-1,3).astype('i2')-np.roll(y.reshape(-1,3),1,1)).mean())
    return out


COORDS=np.column_stack([a.ravel()[np.argsort(GRID.ravel())] for a in np.indices(GRID.shape)[:2]])


def assertions():
    np.testing.assert_array_equal(BLOCK,COORDS[:,0]//8*4+COORDS[:,1]//8)
    lengths=np.array([6,6]+[1]*(SIZE-12))
    maps,owners,width,_,_=positions(lengths)
    x=np.arange(SIZE).astype('u1')
    np.testing.assert_array_equal(x[maps['W']][:6],[3,4,5,0,1,2])
    np.testing.assert_array_equal(x[maps['X']][:6],[6,7,8,9,10,11])
    assert channel_cap(bytes([4,6,8,4,6,8]))==0 and channel_cap(bytes(range(6)))==6
    assert upper([1,1,1,2,3])==4
    assert geometry(x,x,IDENTITY,owners)['h_all_n']==2976
    assert geometry(x,x,IDENTITY,owners)['v_all_n']==2976
    # Reversing all bytes in a word is not channel safe.
    bad=x.copy()
    bad[:6]=x[:6][::-1]
    assert not np.array_equal(hist(x),hist(bad))
    invalid=lengths.copy()
    invalid[0]-=1
    try:positions(invalid)
    except AssertionError:pass
    else:raise AssertionError('accepted short sequence')


def perturb(out):
    locked(out)
    assertions()
    words=book()
    wlen=np.asarray(list(map(len,words)))
    origins={(row['key'],int(row['i'])):row for row in table(out/'origins.csv')}
    data={}
    maps={}
    rows=[]
    gates=[]
    with np.load(out/'ids.npz') as ids,np.load(SRC/'pixels.npz') as src:
        data['reference']=src['reference']
        for p in TIERS:
            for seed in SEEDS:
                guard()
                for i in range(12):
                    token=ids[f'{seed}_{p}_bpe_{i:02}']
                    lengths=wlen[token]
                    perms,owner,width,buckets,crossing=positions(lengths)
                    for op in ('W','X'):
                        maps.setdefault(f'{seed}_{p}_{op}',[]).append(perms[op].astype('u2'))
                    for arm in ARMS:
                        name=key(seed,p,arm)
                        row=origins[name,i]
                        assert row['identity']==origins[key(seed,p,'bpe'),i]['identity']
                        x=discrete.pilot.pixel_rows(words,ids[f'{name}_{i:02}'])
                        np.testing.assert_array_equal(x,src[name][i].transpose(0,1,2).reshape(16,2,16,2,3).swapaxes(1,2).reshape(-1))
                        h=hist(x)
                        cap_w,cap_x=upper_limits(x,lengths,buckets)
                        for op,perm in perms.items():
                            y=x[perm]
                            np.testing.assert_array_equal(y[np.argsort(perm)],x)
                            np.testing.assert_array_equal(hist(y),h)
                            changed=y!=x
                            if op=='W':assert changed.sum()<=cap_w
                            if op=='X':assert changed.sum()<=cap_x
                            image=unscan(y)
                            stem=f'{name}_{op}'
                            if stem not in data:
                                (out/stem).mkdir()
                                data[stem]=[]
                            data[stem].append(image)
                            value=emit(out/stem,f'{i:02}',image)
                            rows.append(dict(key=stem,seed=seed,stage=p,arm=arm,i=i,identity=row['identity'],op=op,
                                source_rgb=row['rgb'],rgb=digest(image),png=value,ids=row['ids'],n=int(row['n']),
                                flop=int(row['flop']),hist=digest(h),mapping=digest(perm.astype('u2')),
                                bpe_id_hash=origins[key(seed,p,'bpe'),i]['ids'],multi=int((width>1).sum()),
                                crossing=crossing,moved=int(np.count_nonzero(perm!=IDENTITY)),changed=int(changed.sum()),
                                pixels=int(changed.reshape(-1,3).any(1).sum()),affected_words=int(len(np.unique(owner[changed]))),
                                cap_w=cap_w,cap_x_relaxed=cap_x,**geometry(x,y,perm,owner)))
                for arm in ARMS:
                    for op in ('W','X'):
                        sub=[x for x in rows if x['key']==f'{seed}_{p}_{arm}_{op}']
                        assert len(sub)==12
                        def total(k):
                            return sum(x[k] for x in sub)
                        n=total('changed')
                        count=sum(x['changed']>=12 for x in sub)
                        ok=count>=9 and n*100>=12*SIZE and 10*n>=total('multi')
                        gates.append(dict(seed=seed,stage=p,arm=arm,operation=op,changed=n,moved=total('moved'),
                            denominator=12*SIZE,multi=total('multi'),over_min=count,images_touched=sum(x['changed']>0 for x in sub),
                            pct_all=100*n/(12*SIZE),pct_multi=100*n/total('multi'),
                            bound=total('cap_w' if op=='W' else 'cap_x_relaxed'),passed=ok))
                        print(seed,p,arm,op,n,total('moved'),count,ok)
    assert len(rows)==432
    write_csv(out/'per_image.csv',rows)
    write_csv(out/'dose.csv',gates)
    archive(out/'pixels.npz',{k:np.stack(v) for k,v in data.items()})
    archive(out/'maps.npz',{k:np.stack(v) for k,v in maps.items()})
    save(out/'checked.json',dict(expected=432,decoded=len(rows),failed=0,histogram_mismatch=0,
        files={f:sha(out/f) for f in ('pixels.npz','maps.npz','per_image.csv','dose.csv')},
        gates={p:all(x['passed'] for x in gates if x['arm']=='bpe' and x['stage']==p) for p in TIERS}))

FUN['perturb']=perturb

@torch.inference_mode()
def score(out):
    locked(out)
    proof=read(out/'checked.json')
    assert proof['decoded']==proof['expected']==432 and proof['failed']==0
    assert all(sha(out/k)==v for k,v in proof['files'].items())
    old=read(SRC/'scores.json')
    assert not old['formal'] and all(sha(prior.ASSET/k)==v for k,v in old['assets'].items())
    model,proc=metrics.meter.model_assets()
    features={}
    rows={(x['key'],int(x['i'])):x for x in table(out/'per_image.csv')}
    with np.load(out/'pixels.npz') as z,np.load(SRC/'features.npz') as previous:
        for k,stack in z.items():
            guard()
            if k!='reference':
                for i,x in enumerate(stack):
                    path=out/k/f'{i:02d}.png'
                    assert sha(path)==rows[k,i]['png'] and digest(x)==rows[k,i]['rgb']
                    with Image.open(path) as im:
                        assert im.mode=='RGB' and im.size==(32,32) and im.tobytes()==x.tobytes()
            features[k]=prior.features(stack,model,proc)
            if k=='reference' or k.endswith('_O'):
                np.testing.assert_array_equal(features[k],previous[k.removesuffix('_O')])
    ref=features['reference']
    assert ref.shape==(20,192) and len(features)==37
    scores={}
    for k,x in features.items():
        if k=='reference':continue
        scores[k]=dict(mmd=float(metrics.mmd(x,ref)),cover=metrics.meter.cover(x,ref,old['radius']))
        if k.endswith('_O'):
            assert scores[k]['mmd']==old['scores'][k[:-2]]['mmd']
            assert scores[k]['cover']['covered']==old['scores'][k[:-2]]['cover']['covered']
        print(k,scores[k]['mmd'],scores[k]['cover']['covered'])
    archive(out/'features.npz',features)
    save(out/'scores.json',dict(scores=scores,radius=old['radius'],assets=old['assets'],sha=sha(out/'features.npz'),formal=False))

FUN['score']=score

def effects(out):
    locked(out)
    scorebook=read(out/'scores.json')
    assert sha(out/'features.npz')==scorebook['sha']
    scores=scorebook['scores']
    with np.load(out/'features.npz') as z:data=dict(z)
    y=data.pop('reference')
    rng=np.random.default_rng(291203047)
    rw=metrics.frequencies(rng,np.repeat(np.arange(10),2),1999)
    wg={s:metrics.frequencies(rng,np.zeros(12,int),1999) for s in SEEDS}
    weights=dict(reference=rw,**{str(k):v for k,v in wg.items()})
    with np.load(SRC/'weights.npz') as older:
        for k,v in weights.items():np.testing.assert_array_equal(v,older[k])
    def within(k,w):
        n=k.shape[0]
        return ((w@k*w).sum(1)-w@np.diag(k))/(n*(n-1))
    ref=within(metrics.kernel(y,y),rw)
    groups={}
    for k,x in data.items():
        w=wg[int(k.split('_')[0])]
        values=within(metrics.kernel(x,x),w)+ref-2*(w@metrics.kernel(x,y)*rw).sum(1)/240
        groups[k]=np.r_[scores[k]['mmd'],values]
    draws={}
    endpoints=[]
    for seed in SEEDS:
        for p in TIERS:
            a,b=[key(seed,p,arm) for arm in ARMS]
            panel={}
            for op in OPS:
                raw,bpe=a+'_'+op,b+'_'+op
                panel['D'+op]=groups[bpe]-groups[raw]
                if op!='O':
                    panel['B'+op]=groups[bpe]-groups[b+'_O']
                    panel['R'+op]=groups[raw]-groups[a+'_O']
                    panel['H'+op]=panel['D'+op]-panel['DO']
                    np.testing.assert_allclose(panel['H'+op],panel['B'+op]-panel['R'+op],atol=1e-12)
                endpoints.append(dict(seed=seed,power=p,operation=op,n=12,
                    raw=groups[raw][0],bpe=groups[bpe][0],D=panel['D'+op][0],
                    raw_cover=scores[raw]['cover']['covered'],bpe_cover=scores[bpe]['cover']['covered']))
            panel['WminusX']=panel['HW']-panel['HX']
            for k,v in panel.items():draws[f'{seed}_{p}_{k}']=v
    for k in panel:
        for p in TIERS:
            draws[f'mean_{p}_{k}']=np.mean([draws[f'{s}_{p}_{k}'] for s in SEEDS],axis=0)
        for s in (*SEEDS,'mean'):
            draws[f'{s}_38minus0_{k}']=draws[f'{s}_38_{k}']-draws[f'{s}_0_{k}']
    rows=[]
    for name,v in draws.items():
        point=float(v[0])
        low,high=interval(point,v[1:])
        rows.append(dict(key=name,estimate=point,lo=low,hi=high))
        if name.startswith('mean_'):print(name,np.round([point,low,high],5))
    archive(out/'weights.npz',weights)
    archive(out/'draws.npz',draws)
    write_csv(out/'paired.csv',rows)
    write_csv(out/'endpoints.csv',endpoints)
    gates=read(out/'checked.json')['gates']
    save(out/'effects.json',dict(contrasts=rows,units='identity within seed and reference within class',
        sha={f:sha(out/f) for f in ['scores.json','weights.npz','draws.npz','paired.csv','endpoints.csv']},
        dose=gates,word_order_identifiable=all(gates.values()),formal=False))

FUN['effects']=effects

def summarize(out):
    lock=locked(out)
    assert sha(out/'dictionary.csv')==lock['dictionary']
    assert all(sha(out/f)==h for f,h in read(out/'checked.json')['files'].items())
    rows=table(out/'per_image.csv')
    groups=defaultdict(list)
    for row in rows:
        groups[row['key']].append(row)
    assert len(groups)==36
    for k,items in groups.items():
        assert len(items)==12 and len({r['identity'] for r in items})==12
        for i,t in enumerate(items):
            origin=groups[k[:-1]+'O'][i]
            for attr in ('identity','source_rgb','ids','n','flop','hist','bpe_id_hash'):
                assert t[attr]==origin[attr]
    stats=[]
    for s in (*SEEDS,'all'):
        for p in TIERS:
            for arm in ARMS:
                for op in OPS:
                    selected=[v for v in rows if v['stage']==str(p) and v['arm']==arm and v['op']==op
                              and (s=='all' or v['seed']==str(s))]
                    def total(k):return sum(int(v[k]) for v in selected)
                    n=len(selected)
                    den=n*SIZE
                    assert n==(36 if s=='all' else 12)
                    item=dict(seed=s,stage=p,arm=arm,op=op,n=n,bytes=den,
                        slots=total('n'),flop=total('flop'),moved=total('moved'),changed=total('changed'),
                        affected_pixels=total('pixels'),multi=total('multi'),crossing=total('crossing'),
                        cap_w=total('cap_w'),cap_x_relaxed=total('cap_x_relaxed'),
                        color_mad=np.mean([float(x['color_mad']) for x in selected]))
                    for axis in ('h','v','hv'):
                        for label in ('all','in','out'):
                            tag=f'{axis}_{label}_'
                            for m in ('n','abs','touched','gradient_changed','lost_adj'):
                                item[tag+m]=sum(total(f'{a}_{label}_{m}') for a in axis)
                            count=item[tag+'n']
                            item[tag+'mad']=item[tag+'abs']/count if count else None
                        assert item[axis+'_all_n']==n*2976*len(axis)
                        assert item[axis+'_all_n']==item[axis+'_in_n']+item[axis+'_out_n']
                    stats.append(item)
                    if s=='all':
                        print(p,arm,op,*[item[k] for k in ('moved','changed','hv_in_n','hv_in_abs','hv_all_mad','color_mad')])
    write_csv(out/'geometry.csv',stats)
    # Count how much within-word adjacency the two interventions actually address.
    words=book()
    width=np.asarray(list(map(len,words)))
    masks=[]
    with np.load(out/'ids.npz') as z,np.load(out/'maps.npz') as a:
        for p in TIERS:
            for s in SEEDS:
                for i in range(12):
                    tokens=z[f'{s}_{p}_bpe_{i:02}']
                    x=discrete.pilot.pixel_rows(words,tokens)
                    lengths=width[tokens]
                    owner=np.repeat(np.arange(len(tokens)),lengths)
                    for op in OPS:
                        perm=IDENTITY if op=='O' else a[f'{s}_{p}_{op}'][i].astype(int)
                        # Pairs in a common destination token should remain in one donor.
                        shared=(owner[1:]==owner[:-1])
                        linked=shared&(owner[perm[1:]]==owner[perm[:-1]])
                        intact=linked&(np.diff(perm)==1)
                        if op in ('O','X'):assert np.array_equal(intact,shared)
                        same_pixel=IDENTITY[1:]%3!=0
                        masks.append(dict(seed=s,stage=p,i=i,op=op,slots=len(tokens),
                            bytes23=int(lengths[(lengths>1)&(lengths<=3)].sum()),
                            longer=int(lengths[lengths>3].sum()),merges=int(shared.sum()),
                            rgb_inside=int((same_pixel&shared).sum()),shared_donor=int(linked.sum()),
                            contiguous_donor=int(intact.sum()),
                            unchanged_pairs=int((shared&(x[perm[1:]]==x[1:])&(x[perm[:-1]]==x[:-1])).sum())))
    write_csv(out/'support.csv',masks)
    save(out/'support.json',dict(histograms_checked=len(rows),groups=len(groups),native_ids=144,
        colors=3,bins=256,map_bytes_per_image_per_op=SIZE*2,permutation_stored_once_for_both=True,
        hashes={f:sha(out/f) for f in ['support.csv','geometry.csv']},formal=False))

FUN['summarize']=summarize

def gallery(out):
    import base64
    import json
    locked(out)
    words=book()
    data=dict(words=[list(w) for w in words],groups={},scores={},panels={},png={})
    scores=read(out/'scores.json')['scores']
    for k,v in scores.items():
        data['scores'][k]=[round(v['mmd'],4),v['cover']['covered']]
    for row in table(out/'per_image.csv'):
        k=row['key']
        i=int(row['i'])
        file=out/k/f'{i:02}.png'
        assert sha(file)==row['png']
        data['png'][row['png']]=base64.b64encode(file.read_bytes()).decode()
        data['groups'].setdefault(k,[]).append([row['png'],int(row['moved']),int(row['changed'])])
    with np.load(out/'maps.npz') as z,np.load(out/'ids.npz') as ids:
        for row in table(out/'origins.csv'):
            if row['arm']!='bpe':continue
            k=row['key'][:-4]
            i=int(row['i'])
            data['panels'][k+'_'+str(i)]=dict(
                id=row['identity'],b=ids[k+f'_bpe_{i:02}'].tolist(),r=ids[k+f'_raw_{i:02}'].tolist(),
                W=z[k+'_W'][i].tolist(),X=z[k+'_X'][i].tolist())
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>固定词流的逐像素复核</title>
<style>body{max-width:930px;margin:auto;padding:18px;background:#f6f5f2;color:#243233;font:16px/1.55 system-ui}
h1{font-size:1.55em;margin:10px 0}p{margin:7px 0}select,button{padding:5px 9px;color:#164e55;font:inherit;border-radius:5px;border:1px solid #a5bbbc;background:white}
#tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:14px 0}
section{background:white;padding:10px;border:1px solid #d8dedd;border-radius:6px;font-size:14px}
img{width:100%;max-width:224px;image-rendering:pixelated;display:block;margin:6px auto;cursor:crosshair}
#inspect{font:14px/1.6 monospace;white-space:pre-wrap;background:#e0ece9;padding:9px}
#label{font-size:14px;color:#285458;overflow-wrap:anywhere}
@media(max-width:600px){body{padding:6px}section{padding:3px;font-size:12px}#tiles{gap:3px}}</style>
<h1>BPE-80 的词内次序能改变像素吗？</h1>
<p>同通道词内逆序在整份字典上都改不到像素。跨词交换能改变布局，仍保留供体内的连续字节。下方按同一组位置对原字节做相同置换。</p>
<label>种子 <select id="seed"><option>291203</option><option>291204</option><option>291205</option></select></label>
<label>训练 <select id="power"><option value="0">零更新</option><option value="38">2³⁸</option></select></label>
<button id="prev">上一张</button> <select id="pick" aria-label="身份"></select> <button id="next">下一张</button>
<p id="label"></p>
<div id="tiles"></div>
<p>点击任一图，查看该像素三个通道的源位置及原值。扫描槽和坐标从 0 起算。</p>
<div id="inspect"></div>
<p>移动和改值的分母均为每张 3,072 字节。MMD² 与覆盖按该种子同档 12 图对已见 20 图计算。每个面板沿用原生成请求，仅对已解码像素重排。</p>
<script>
const a=DATA,by=id=>document.getElementById(id),pick=by('pick');
let current,owner,values;
function show(x,y){
 const slot=12*(Math.floor(y/2)*16+Math.floor(x/2))+3*((y%2)*2+x%2)
 let lines=['像素 ('+x+', '+y+')   各列为源槽 → BPE 值 / 原字节值'];
 for (let c=0;c<3;c++){
    const j=slot+c,id=current.b[owner[j]];
    lines.push('RGB'[c]+'  词 ID '+id+'（'+a.words[id].length+' 字节）  '+['O','W','X'].map(t=>{
      const z=t==='O'?j:current[t][j];return t+' '+z+' → '+values[z]+' / '+current.r[z]
    }).join('   '))
 }
 by('inspect').textContent=lines.join('\\n')
}
function refresh(){
 const k=by('seed').value+'_'+by('power').value,i=pick.selectedIndex;
 current=a.panels[k+'_'+i];owner=[];values=[];
 current.b.forEach((id,t)=>{for(const v of a.words[id]){owner.push(t);values.push(v)}});
 by('label').textContent=current.id+'　BPE '+current.b.length+' 词　原字节 3072 槽';
 let cells='';
 for(const arm of ['bpe','raw'])for(const op of ['O','W','X']){
   const name=k+'_'+arm+'_'+op,[h,m,c]=a.groups[name][i],[q,v]=a.scores[name];
   cells+='<section><b>'+(arm==='raw'?'原字节':'BPE')+' · '+({O:'原始',W:'词内逆序',X:'跨词交换'})[op]+'</b>'+
     '<img alt="'+name+'" src="data:image/png;base64,'+a.png[h]+'">移动 '+m+'　改值 '+c+'<br>MMD² '+q+'　覆盖 '+v+'/20</section>'
 }
 by('tiles').innerHTML=cells;
 for(const el of document.querySelectorAll('img'))el.onclick=e=>{
   const b=el.getBoundingClientRect();show(...[(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height].map(v=>Math.max(0,Math.min(31,Math.floor(v*32)))))
 };
 show(0,0)
}
for(let i=0;i<12;i++)pick.add(new Option((i+1)+' / 12',i));
pick.selectedIndex=0;pick.onchange=by('seed').onchange=by('power').onchange=refresh;
by('prev').onclick=()=>{pick.selectedIndex=(pick.selectedIndex+11)%12;refresh()};
by('next').onclick=()=>{pick.selectedIndex=(pick.selectedIndex+1)%12;refresh()};
refresh()
</script></html>"""
    with (out/'review.html').open('x',encoding='utf8') as page:
        page.write(html.replace('DATA',json.dumps(data,separators=(',',':'))))
    print('offline gallery',len(data['panels']),len(data['groups']),sha(out/'review.html'))

FUN['gallery']=gallery
if __name__=='__main__':main()
