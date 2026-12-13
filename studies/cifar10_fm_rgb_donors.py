"""CIFAR development only. Fixed native token geometry, shared versus independent RGB donors."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from PIL import Image
import cifar10_fm_word_order as wo
from cifar10_fm_word_order import (SEEDS,TIERS,ARMS,IDENTITY,GRID,BLOCK,CHANNEL,SIZE,COORDS,
    key,book,table,write_csv,read,save,sha,digest,archive,setup,guard,metrics,prior,interval,
    emit,unscan,discrete,hist,geometry)

SRC=Path('tmp/2026-12-13-cifar-word-order/run-r01')
OPS=('O','A','B')
FUN={}


def main():
    out,phase=setup()
    guard()
    FUN[phase](out)


def bind(out):
    lock=wo.locked(SRC)
    manifest=read(SRC.parent/'manifest.json')['sha256']
    inputs=[SRC/p for p in ('origins.csv','ids.npz','pixels.npz','lock.json','features.npz','scores.json','weights.npz')]
    inputs.append(Path('studies/cifar10_fm_word_order.py'))
    for p in inputs:assert sha(p)==manifest[p.as_posix()]
    inputs.append(out.parent/'protocol.md')
    assert not lock['formal']
    words=book()
    rows=table(SRC/'origins.csv')
    assert len(rows)==144
    ids={}
    groups=defaultdict(set)
    with np.load(SRC/'ids.npz') as frozen,np.load(SRC/'pixels.npz') as z:
        orig={k:z[k] for k in z if k=='reference' or k.endswith('_O')}
        for row in rows:
            i=int(row['i'])
            k=row['key']
            name=f'{k}_{i:02}'
            assert not row['failure'] and sha(Path(row['source']))==row['sha']
            tokens=frozen[name]
            assert digest(tokens)==row['ids'] and len(tokens)==int(row['n'])
            x=discrete.pilot.pixel_rows(words,tokens)
            rgb=unscan(x)
            assert digest(rgb)==row['rgb'] and len(x)==SIZE
            np.testing.assert_array_equal(orig[k+'_O'][i],rgb,strict=True)
            ids[name]=tokens
            groups[row['identity']].add((row['stage'],row['arm']))
    assert len(ids)==144 and len(groups)==36 and all(len(v)==4 for v in groups.values())
    write_csv(out/'origins.csv',rows)
    archive(out/'ids.npz',ids)
    archive(out/'original.npz',orig)
    save(out/'lock.json',dict(inputs={str(f):sha(f) for f in inputs},formal=False,identities=sorted(groups),
        local={f:sha(out/f) for f in ['origins.csv','ids.npz','original.npz']},attempted=144,valid=len(ids)))
    print('Bound',len(ids),'streams across',len(groups),'paired identities.')


FUN['bind']=bind


def locked(out):
    lock=read(out/'lock.json')
    assert not lock['formal'] and all(sha(Path(k))==v for k,v in lock['inputs'].items())
    assert all(sha(out/k)==v for k,v in lock['local'].items())
    return lock


def mapping(lengths,identity):
    assert lengths.min()>0 and lengths.sum()==SIZE
    starts=lengths.cumsum()-lengths
    owner=np.repeat(np.arange(len(lengths)),lengths)
    width=lengths[owner]
    groups=defaultdict(list)
    for i in np.flatnonzero(lengths>1):
        start,w=int(starts[i]),int(lengths[i])
        if (BLOCK[start:start+w]==BLOCK[start]).all():
            groups[int(BLOCK[start]),w,start%3].append(start)
    ledger=[]
    a,b=IDENTITY.copy(),IDENTITY.copy()
    for (block,w,t),points in groups.items():
        n=len(points)
        if n==1:continue
        step=[]
        for c in range(3):
            domain=f'rgb-v1|{identity}|{block}|{w}|{t}|{c}'.encode()
            step.append(1+int.from_bytes(sha256(domain).digest(),'big')%(n-1))
        ledger.append(dict(block=block,width=w,channel=t,n=n,r=step[0],g=step[1],b=step[2],
                           starts=' '.join(map(str,points))))
        indices=np.array(points)
        for j in range(w):
            a[indices+j]=np.roll(indices,-step[0])+j
            b[indices+j]=np.roll(indices,-step[(t+j)%3])+j
    assert np.array_equal(a!=IDENTITY,b!=IDENTITY) and np.array_equal(a[::3],b[::3])
    for perm in (a,b):
        assert np.array_equal(np.sort(perm),IDENTITY)
        assert np.array_equal(CHANNEL[perm],CHANNEL) and np.array_equal(BLOCK[perm],BLOCK)
        assert np.array_equal(width[perm],width) and np.array_equal(perm[width==1],IDENTITY[width==1])
        assert np.array_equal(perm-starts[owner[perm]],IDENTITY-starts[owner])
        inside=owner[:-3]==owner[3:]
        assert np.all((perm[3:]-perm[:-3])[inside]==3)
    assert np.all(np.diff(a)[np.diff(owner)==0]==1)
    return {'O':IDENTITY,'A':a,'B':b},owner,width,ledger


def test():
    # n=2 forces equality, and a 6-byte word keeps repeated channels together.
    p,*_=mapping(np.array([6,6]+[1]*(SIZE-12)),'two')
    assert np.array_equal(p['A'],p['B']) and p['B'][0]==6
    p,own,_,_=mapping(np.array([6]*4+[1]*(SIZE-24)),'four')
    assert np.array_equal(p['B'][3:6]-p['B'][:3],[3,3,3])
    p,*_=mapping(np.array([1]*47+[2]+[1]*(SIZE-49)),'boundary')
    assert np.array_equal(p['B'],IDENTITY)
    try:mapping(np.ones(SIZE-1,dtype=int),'short')
    except AssertionError:pass
    else:raise AssertionError('Short stream')



def correlation(x,y):
    a=x.astype('f8').ravel()
    b=y.astype('f8').ravel()
    a-=a.mean()
    b-=b.mean()
    norm=np.sqrt((a@a)*(b@b))
    if not norm:raise ValueError('Undefined correlation')
    return float((a@b)/norm)


def relations(y,base,perm,owner,rgb):
    # base is the whole-word control. Count effects on all original inside pairs.
    u=np.arange(SIZE-1)
    inside=owner[u]==owner[u+1]
    out={}
    for label,selected in [('word',inside),('inside',inside&(u%3!=2)),
                           ('outside',(~inside)&(u%3!=2)),('stride',inside&(u%3==2))]:
        i=u[selected]
        diff=y[i].astype('i2')-y[i+1]
        common=owner[perm[i]]==owner[perm[i+1]]
        delta=diff!=(base[i].astype('i2')-base[i+1])
        out[label+'_n']=len(i)
        out[label+'_split']=int((~common).sum())
        out[label+'_split_new']=int((~common&delta).sum())
        out[label+'_abs']=int(np.abs(diff).sum())
        out[label+'_equal']=int((diff==0).sum())
    # All three same-pixel RGB pairs and same-channel physical neighbors.
    for a,b in [(0,1),(1,2),(0,2)]:
        out['rho_'+'rgb'[a]+'rgb'[b]]=correlation(rgb[:,:,a],rgb[:,:,b])
    for axis,x,z in [('h',rgb[:,:-1],rgb[:,1:]),('v',rgb[:-1],rgb[1:])]:
        values=[correlation(x[:,:,c],z[:,:,c]) for c in range(3)]
        out['rho_'+axis]=float(np.mean(values))
    out['rho_color']=float(np.mean([out['rho_'+k] for k in ('rg','gb','rb')]))
    return out


def perturb(out):
    locked(out)
    test()
    words=book()
    sizes=np.array([len(w) for w in words])
    index={(x['key'],int(x['i'])):x for x in table(out/'origins.csv')}
    images,maps=defaultdict(list),defaultdict(list)
    rows=[]
    shifts=[]
    with np.load(out/'ids.npz') as ids,np.load(out/'original.npz') as old:
        images['reference']=old['reference']
        for p in TIERS:
            for s in SEEDS:
                for i in range(12):
                    guard()
                    name=key(s,p,'bpe')
                    identity=index[name,i]['identity']
                    lengths=sizes[ids[f'{name}_{i:02}']]
                    perms,owner,width,ledger=mapping(lengths,identity)
                    shifts.extend(dict(seed=s,stage=p,i=i,identity=identity,**item) for item in ledger)
                    for op in ('A','B'):maps[f'{s}_{p}_{op}'].append(perms[op].astype('u2'))
                    for arm in ARMS:
                        stem=key(s,p,arm)
                        source=index[stem,i]
                        assert source['identity']==identity
                        x=discrete.pilot.pixel_rows(words,ids[f'{stem}_{i:02}'])
                        np.testing.assert_array_equal(unscan(x),old[stem+'_O'][i])
                        original_hist=hist(x)
                        for op,perm in perms.items():
                            k=stem+'_'+op
                            y=x[perm]
                            rgb=unscan(y)
                            np.testing.assert_array_equal(hist(y),original_hist)
                            np.testing.assert_array_equal(y[np.argsort(perm)],x)
                            if not images[k]:(out/k).mkdir()
                            images[k].append(rgb)
                            h=emit(out/k,f'{i:02}',rgb)
                            rel=relations(y,x[perms['A']],perm,owner,rgb)
                            if op!='B':assert rel['word_split']==0
                            moved=perm!=IDENTITY
                            rows.append(dict(key=k,seed=s,stage=p,i=i,identity=identity,arm=arm,op=op,
                                source=source['rgb'],ids=source['ids'],n=int(source['n']),flop=int(source['flop']),
                                coord_ids=index[name,i]['ids'],rgb=digest(rgb),png=h,hist=digest(original_hist),
                                map_sha=digest(perm.astype('u2')),multi=int((width>1).sum()),
                                n2_bytes=sum(v['n']*v['width'] for v in ledger if v['n']==2),
                                moved=int(moved.sum()),changed=int((x!=y).sum()),pixels=int(((x!=y).reshape(-1,3)).any(1).sum()),
                                abs_change=int(np.abs(x.astype('i2')-y).sum()),
                                transport=int(np.abs(COORDS-COORDS[perm]).sum()),
                                changed_vs_A=int((x[perms['A']]!=y).sum()),
                                color_changed_vs_A=int((y[::3]!=x[perms['A']][::3]).sum()),
                                **geometry(x,y,perm,owner),**rel))
    assert len(rows)==432 and len(shifts)>0 and len(images)==37
    assert all(row['color_changed_vs_A']==0 for row in rows if row['op']=='B')
    write_csv(out/'per_image.csv',rows)
    write_csv(out/'shifts.csv',shifts)
    archive(out/'maps.npz',{k:np.stack(v) for k,v in maps.items()})
    archive(out/'pixels.npz',{k:np.stack(v) for k,v in images.items()})
    save(out/'checked.json',dict(expected=432,decoded=len(rows),failed=0,histogram_mismatch=0,
        files={f:sha(out/f) for f in ['per_image.csv','shifts.csv','maps.npz','pixels.npz']}))
    print('Verified',len(rows),'PNG outputs and',len(shifts),'common buckets')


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
                    path=out/k/f'{i:02}.png'
                    assert sha(path)==rows[k,i]['png'] and digest(x)==rows[k,i]['rgb']
                    with Image.open(path) as im:
                        assert im.mode=='RGB' and im.size==(32,32) and im.tobytes()==x.tobytes()
            if k=='reference' or k.endswith('_O'):
                features[k]=previous[k]
            else:
                features[k]=prior.features(stack,model,proc)
    ref=features['reference']
    assert ref.shape==(20,192) and len(features)==37
    scores={}
    for k,x in features.items():
        if k=='reference':continue
        scores[k]=dict(mmd=float(metrics.mmd(x,ref)),cover=metrics.meter.cover(x,ref,old['radius']))
        if k.endswith('_O'):
            assert scores[k]['mmd']==old['scores'][k]['mmd']
            assert scores[k]['cover']['covered']==old['scores'][k]['cover']['covered']
        print(k,scores[k]['mmd'],scores[k]['cover']['covered'])
    archive(out/'features.npz',features)
    save(out/'scores.json',dict(scores=scores,radius=old['radius'],assets=old['assets'],sha=sha(out/'features.npz'),formal=False))


FUN['score']=score

def summarize(out):
    locked(out)
    proof=read(out/'checked.json')
    assert sha(out/'per_image.csv')==proof['files']['per_image.csv']
    rows=table(out/'per_image.csv')
    groups={}
    for x in rows:
        g=(x['identity'],x['stage'],x['arm'])
        original=groups.setdefault(g,x)
        for k in ('source','ids','n','hist','flop','coord_ids','multi'):
            assert x[k]==original[k]
    assert len(groups)==144
    stats=[]
    gates=[]
    for s in (*SEEDS,'mean'):
        for p in TIERS:
            for arm in ARMS:
                panel={}
                for op in OPS:
                    subset=[v for v in rows if v['stage']==str(p) and v['arm']==arm and v['op']==op
                            and (s=='mean' or v['seed']==str(s))]
                    def total(k):return sum(int(v[k]) for v in subset)
                    n=len(subset)
                    assert len({v['identity'] for v in subset})==n==(36 if s=='mean' else 12)
                    record=dict(seed=s,stage=p,arm=arm,op=op,images=n,bytes=n*SIZE,
                        at_least12=sum(int(v['changed'])>=12 for v in subset),
                        ab_at_least12=sum(int(v['changed_vs_A'])>=12 for v in subset))
                    for k in ('n','flop','multi','n2_bytes','moved','changed','changed_vs_A','pixels','abs_change','transport'):
                        record[k]=total(k)
                    for k in ('color_mad','all_mad','rho_h','rho_v','rho_color','rho_rg','rho_gb','rho_rb'):
                        record[k]=float(np.mean([float(v[k]) for v in subset]))
                    for part in ('inside','outside','word','stride'):
                        for suffix in ('n','split','split_new','abs','equal'):
                            k=part+'_'+suffix
                            record[k]=total(k)
                        record[part+'_mad']=record[part+'_abs']/record[part+'_n']
                    assert record['inside_n']+record['outside_n']==2048*n
                    assert record['word_n']==record['inside_n']+record['stride_n']
                    stats.append(record)
                    panel[op]=record
                if s=='mean':continue
                a,b=panel['A'],panel['B']
                assert a['moved']==b['moved'] and a['transport']>0
                delta=abs(a['changed']-b['changed'])/a['moved']
                strength=abs(b['abs_change']/a['abs_change']-1)
                spatial=abs(b['transport']/a['transport']-1)
                dose=all(x['at_least12']>=9 and x['changed']*100>=x['bytes']
                         and x['changed']*10>=x['multi'] for x in [a,b])
                split=b['inside_split']/b['inside_n']
                actual=b['inside_split_new']/b['inside_n']
                fair=delta<=.05 and strength<=.10 and spatial<=.15
                active=dose and b['ab_at_least12']>=9 and split>=.2 and actual>=.1
                gates.append(dict(seed=s,stage=p,arm=arm,delta_count=delta,delta_strength=strength,
                    delta_distance=spatial,split=split,split_and_change=actual,changed12=b['ab_at_least12'],
                    balanced=fair,active=active,passed=fair and (arm=='raw' or active)))
                print(s,p,arm,np.round([delta,strength,spatial,split,actual],4),fair,active)
    write_csv(out/'geometry.csv',stats)
    write_csv(out/'gates.csv',gates)
    save(out/'eligibility.json',dict(passed={p:all(g['passed'] for g in gates if g['stage']==p) for p in TIERS},
        files={k:sha(out/k) for k in ('geometry.csv','gates.csv')},formal=False))


FUN['summarize']=summarize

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
                    base='O' if op=='A' else 'A'
                    panel['B'+op]=groups[bpe]-groups[b+'_'+base]
                    panel['R'+op]=groups[raw]-groups[a+'_'+base]
                    panel['H'+op]=panel['D'+op]-panel['D'+base]
                    np.testing.assert_allclose(panel['H'+op],panel['B'+op]-panel['R'+op],atol=1e-12)
                endpoints.append(dict(seed=seed,power=p,operation=op,n=12,
                    raw=groups[raw][0],bpe=groups[bpe][0],D=panel['D'+op][0],
                    raw_cover=scores[raw]['cover']['covered'],bpe_cover=scores[bpe]['cover']['covered']))
            panel['HBminusHA']=panel['HB']-panel['HA']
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
    gates=read(out/'eligibility.json')['passed']
    bykey={v['key']:v for v in rows}
    def point(name):return bykey['mean_0_'+name]['estimate']
    checks=dict(eligible=gates['0'],direction=all(bykey[f'{s}_0_HB']['estimate']>0 for s in SEEDS),
                relative_lower=bykey['mean_0_HB']['lo']>0,absolute_lower=bykey['mean_0_BB']['lo']>0,
                magnitude=point('HB')>=abs(point('DO'))*.25)
    print('Necessary conditions',checks)

    save(out/'effects.json',dict(contrasts=rows,units='identity within seed and reference within class',
        sha={f:sha(out/f) for f in ['scores.json','weights.npz','draws.npz','paired.csv','endpoints.csv']},
        dose=gates,necessary=checks,necessary_passed=all(checks.values()),formal=False))

FUN['effects']=effects

def joint(out):
    """Resolve RGB correlation into within- and across-token contributions on fixed pixels."""
    locked(out)
    for name,field in [('effects','sha'),('checked','files'),('eligibility','files')]:
        assert all(sha(out/k)==v for k,v in read(out/(name+'.json'))[field].items())
    with np.load(out/'features.npz') as f:features=dict(f)
    with np.load(out/'weights.npz') as z:weights=dict(z)
    with np.load(out/'pixels.npz') as z:images=dict(z)
    scores=read(out/'scores.json')['scores']
    rows=table(out/'per_image.csv')
    meta={(v['key'],int(v['i'])):v for v in rows}
    sizes=np.array(list(map(len,book())))
    ref=features['reference']
    kk=metrics.kernel(ref,ref)
    ref_term=(kk.sum()-np.trace(kk))/(20*19)
    per_image=[]
    # Include R-B as well as R-G and G-B. Raw uses the paired BPE selectors.
    measures={}
    with np.load(out/'ids.npz') as ids:
        for k,score in scores.items():
            guard()
            s,t,arm,op=k.split('_')
            fx=features[k]
            g=metrics.kernel(fx,fx)
            values=(g.sum(1)-g.diagonal())/11+ref_term-2*metrics.kernel(fx,ref).mean(1)
            assert abs(values.mean()-score['mmd'])<1e-11
            for i,rgb in enumerate(images[k]):
                item=meta[k,i]
                source=images[k[:-1]+'O'][i]
                # Every 8x8 region keeps all 3x256 counts including boundary words.
                for y in range(0,32,8):
                    for x in range(0,32,8):
                        assert np.array_equal(np.sort(source[y:y+8,x:x+8].reshape(-1,3),axis=0),
                                              np.sort(rgb[y:y+8,x:x+8].reshape(-1,3),axis=0))
                tokens=ids[f'{s}_{t}_bpe_{i:02}']
                owner=np.repeat(np.arange(len(tokens)),sizes[tokens])[GRID]
                same=other=0.
                pairs=0
                m=rgb.reshape(-1,3).astype('f8')
                m-=m.mean(0)
                m/=np.sqrt((m*m).sum(0))
                for u,v in ((0,1),(1,2),(0,2)):
                    inside=(owner[...,u]==owner[...,v]).ravel()
                    pairs+=int(inside.sum())
                    products=m[:,u]*m[:,v]
                    same+=products[inside].sum()/3
                    other+=products[~inside].sum()/3
                    if op=='A':
                        # Joint values, not just marginals, for all same-word RGB pairs.
                        def joint_values(array):
                            pix=array.reshape(-1,3).astype('i4')
                            return np.sort((256*pix[:,u]+pix[:,v])[inside])
                        assert np.array_equal(joint_values(rgb),joint_values(source))
                assert abs(same+other-float(item['rho_color']))<1e-12
                basic=dict(mmd_contribution=values[i],within_rgb=same,cross_rgb=other,
                           **{n:float(item[n]) for n in ['rho_color','rho_rg','rho_rb','rho_gb','rho_h','rho_v','color_mad','all_mad']})
                for loc in ['inside','outside','word']:
                    count=int(item[loc+'_n'])
                    basic[loc+'_mad']=int(item[loc+'_abs'])/count
                per_image.append(dict(key=k,seed=s,stage=t,arm=arm,op=op,i=i,identity=item['identity'],
                    same_rgb_pairs=pairs,nearest=score['cover']['nearest_slots'][i],
                    distance=score['cover']['nearest_distances'][i],**basic))
                for field,val in basic.items():
                    measures.setdefault((int(s),int(t),arm,op,field),np.zeros(12))[i]=val
    write_csv(out/'joint.csv',per_image)
    summary=[]
    for field in basic:
        for op,baseline in [('A','O'),('B','A')]:
            changes={}
            for p in TIERS:
                for seed in SEEDS:
                    w=np.vstack([np.ones(12),weights[str(seed)]])/12
                    for arm in ARMS:
                        delta=measures[seed,p,arm,op,field]-measures[seed,p,arm,baseline,field]
                        changes[seed,p,arm]=w@delta
                    changes[seed,p,'relative']=changes[seed,p,'bpe']-changes[seed,p,'raw']
                for arm in (*ARMS,'relative'):
                    changes['mean',p,arm]=np.mean([changes[s,p,arm] for s in SEEDS],axis=0)
            for (seed,p,arm),v in changes.items():
                row=dict(seed=seed,stage=p,arm=arm,comparison=op+'-'+baseline,metric=field,estimate=v[0])
                # U-score rows explain the point only. Intervals require recomputing all pairs.
                if field!='mmd_contribution':
                    lo,hi=interval(float(v[0]),v[1:])
                else:
                    metric={'bpe':'B','raw':'R','relative':'H'}[arm]+op
                    with np.load(out/'draws.npz') as archive_data:q=archive_data[f'{seed}_{p}_{metric}']
                    assert abs(v[0]-q[0])<1e-11
                    lo,hi=interval(float(q[0]),q[1:])
                summary.append(dict(**row,lo=lo,hi=hi))
                if seed=='mean' and op=='B' and arm=='relative':
                    print(p,field,np.round([v[0],lo,hi],6))
    write_csv(out/'joint_effects.csv',summary)
    save(out/'decomposition.json',dict(sha={f:sha(out/f) for f in ['joint.csv','joint_effects.csv']},
          denominator=432,blocks=16*432,site_pairs=3072,per_image_equal_weight=True,
          identities=36,formal=False))


FUN['joint']=joint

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
                A=z[k+'_A'][i].tolist(),B=z[k+'_B'][i].tolist())
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BPE-80 跨通道配对复核</title>
<style>body{max-width:930px;margin:auto;padding:18px;background:#f6f5f2;color:#243233;font:16px/1.55 system-ui}
h1{font-size:1.55em;margin:10px 0}p{margin:7px 0}select,button{padding:5px 9px;color:#164e55;font:inherit;border-radius:5px;border:1px solid #a5bbbc;background:white}
#tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:14px 0}
section{background:white;padding:10px;border:1px solid #d8dedd;border-radius:6px;font-size:14px}
img{width:100%;max-width:224px;image-rendering:pixelated;display:block;margin:6px auto;cursor:crosshair}
#inspect{font:14px/1.6 monospace;white-space:pre-wrap;background:#e0ece9;padding:9px}
#label{font-size:14px;color:#285458;overflow-wrap:anywhere}
@media(max-width:600px){body{padding:6px}section{padding:3px;font-size:12px}#tiles{gap:3px}}</style>
<h1>同一组词槽，改变通道配对</h1>
<p>A 从同一词实例取值，B 分通道取值。两者保持每区每通道直方图，红色槽的来源相同。原字节与 BPE 使用同一位置映射。零步词内颜色关系确实变弱，整图分差没有稳定变化。</p>
<label>种子 <select id="seed"><option>291203</option><option>291204</option><option>291205</option></select></label>
<label>训练 <select id="power"><option value="0">零更新</option><option value="38">2³⁸</option></select></label>
<button id="prev">上一张</button> <select id="pick" aria-label="身份"></select> <button id="next">下一张</button>
<p id="label"></p>
<div id="tiles"></div>
<p><button id="jump">下一处拆开的通道对</button> <span id="split"></span><br>点击任一图检查像素。词序号、扫描槽和坐标从 0 起算。</p>
<div id="inspect"></div>
<p>移动和改值的分母均为每张 3,072 字节。MMD² 与覆盖按该种子同档 12 图对已见 20 图计算。每个面板沿用原生成请求，仅对已解码像素重排。</p>
<script>
const a=DATA,by=id=>document.getElementById(id),pick=by('pick');
let current,owner,values,targets=[],at=0;
function show(x,y){
 const slot=12*(Math.floor(y/2)*16+Math.floor(x/2))+3*((y%2)*2+x%2)
 let lines=['像素 ('+x+', '+y+')   各列为供体词序号 · 源槽 → BPE 值 / 原字节值'];
 for (let c=0;c<3;c++){
    const j=slot+c,id=current.b[owner[j]];
    lines.push('RGB'[c]+'  #'+owner[j]+' 词 ID '+id+'（'+a.words[id].length+' 字节）  '+['O','A','B'].map(t=>{
      const z=t==='O'?j:current[t][j];return t+' #'+owner[z]+' · '+z+' → '+values[z]+' / '+current.r[z]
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
 for(const arm of ['bpe','raw'])for(const op of ['O','A','B']){
   const name=k+'_'+arm+'_'+op,[h,m,c]=a.groups[name][i],[q,v]=a.scores[name];
   cells+='<section><b>'+(arm==='raw'?'原字节':'BPE')+' · '+({O:'原始',A:'A 整词搬运',B:'B 分通道'})[op]+'</b>'+
     '<img alt="'+name+'" src="data:image/png;base64,'+a.png[h]+'">移动 '+m+'　改值 '+c+'<br>MMD² '+q+'　覆盖 '+v+'/20</section>'
 }
 by('tiles').innerHTML=cells;
 for(const el of document.querySelectorAll('img'))el.onclick=e=>{
   const b=el.getBoundingClientRect();show(...[(e.clientX-b.left)/b.width,(e.clientY-b.top)/b.height].map(v=>Math.max(0,Math.min(31,Math.floor(v*32)))))
 };
 targets=[];at=0;
 for(let j=0;j<3071;j++)if(j%3!==2 && owner[j]===owner[j+1] && owner[current.B[j]]!==owner[current.B[j+1]] &&
    values[current.B[j]]-values[current.B[j+1]]!==values[current.A[j]]-values[current.A[j+1]])targets.push(j)
 by('jump').disabled=!targets.length;
 by('split').textContent=targets.length+' 对拆开并改值';
 by('jump').onclick=()=>{
   if(!targets.length)return;
   const j=targets[at],b=Math.floor(j/12),sub=Math.floor(j%12/3);
   show(b%16*2+sub%2,Math.floor(b/16)*2+Math.floor(sub/2));
   by('split').textContent=(at+1)+' / '+targets.length+' 对 · '+['RG','GB'][j%3];
   at=(at+1)%targets.length
 };
 if(targets.length)by('jump').onclick();else show(0,0)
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

def support(out):
    """Algebraic support check only. No further draws or metric evaluations."""
    locked(out)
    checked=read(out/'checked.json')
    assert all(sha(out/f)==h for f,h in checked['files'].items())
    sizes=np.asarray(list(map(len,book())))
    groups=defaultdict(list)
    for bucket in table(out/'shifts.csv'):
        groups[bucket['identity'],bucket['stage']].append(bucket)
    base={(x['key'],int(x['i'])):x for x in table(out/'per_image.csv')}
    rows=[]
    with np.load(out/'original.npz') as old,np.load(out/'ids.npz') as frozen:
        images=dict(old)
        for (identity,stage),buckets in groups.items():
            guard()
            seed=buckets[0]['seed']
            i=int(buckets[0]['i'])
            pfx=f'{seed}_{stage}_'
            tok=frozen[pfx+f'bpe_{i:02}']
            width=sizes[tok]
            owners=np.repeat(np.arange(len(tok)),width)
            inside=(owners[:-1]==owners[1:])&(IDENTITY[:-1]%3!=2)
            count=int(inside.sum())
            for arm in ARMS:
                name=pfx+arm+'_'
                x=images[name+'O'][i].reshape(16,2,16,2,3).swapaxes(1,2).reshape(-1).astype('i4')
                ref=base[name+'B',i]
                assert ref['identity']==identity and int(ref['inside_n'])==count
                fixed=inside.copy()
                n2=can_split=0
                expected_split=expected_abs=same_value=0.
                for g in buckets:
                    starts=np.fromstring(g['starts'],sep=' ',dtype=int)
                    n=int(g['n'])
                    assert n==len(starts)
                    for j in range(int(g['width'])-1):
                        pos=starts+j
                        if pos[0]%3==2:continue
                        assert np.all(fixed[pos])
                        fixed[pos]=False
                        if n==2:n2+=n
                        else:can_split+=n
                        expected_split+=n*(n-2)/(n-1)
                        # For a given donor pair, n-1 possible recipients if equal,
                        # n-2 otherwise. Each recipient admits (n-1)^2 choices.
                        cost=np.abs(x[pos,None]-x[pos+1])
                        prior=np.abs(x[pos]-x[pos+1]).sum()
                        expected_abs+=((n-2)*cost.sum()+prior)/(n-1)**2
                        same_value+=prior
                static=np.abs(np.diff(x)[fixed]).sum()
                assert n2+can_split+int(fixed.sum())==count
                assert same_value+static==int(base[name+'A',i]['inside_abs'])
                assert int(ref['inside_split'])<=can_split
                rows.append(dict(identity=identity,seed=seed,stage=stage,i=i,arm=arm,n=count,static=int(fixed.sum()),
                     forced_same=n2,possible=can_split,uniform_split=expected_split,observed_split=ref['inside_split'],
                     A_abs=same_value+static,uniform_B_abs=expected_abs+static,B_abs=ref['inside_abs']))
    assert len(rows)==144
    write_csv(out/'opportunity.csv',rows)
    for stage in ('0','38'):
        for arm in ARMS:
            sub=[x for x in rows if x['stage']==stage and x['arm']==arm]
            assert len(sub)==36
            def total(k):return sum(float(v[k]) for v in sub)
            print(stage,arm,*[round(total(k),3) for k in ['n','static','forced_same','possible','uniform_split','observed_split']],
                  *[round(total(k)/total('n'),4) for k in ['A_abs','uniform_B_abs','B_abs']])


FUN['support']=support
if __name__=='__main__':main()
