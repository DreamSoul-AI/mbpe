"""Compare the frozen BPE-80 dictionary on 32px originals and unscaled 16px center crops."""
import csv
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import cifar10_fm_hilbert as panels
import cifar10_fm_thumbnail as small
import cifar10_fm_hole_qualification as frozen
from cifar10_fm_common_vae import archive, guard
from cifar10_fm_hilbert import read, save, setup, sha
from cifar10_fm_cost_ledger import batches
from rust_bpe_bytes import decode_rows, pack_text

prior = panels.prior
flow = prior.flow
metric = prior.base.metric
SEED = 291203
TARGET = 2**36
ARMS = ('raw','bpe')
SIDES = (32,16)
FILES = [Path(m.__file__) for m in (prior,flow,flow.pilot,prior.exact,prior.base.shards,
         panels,small,metric,flow.pilot.baseline)]


def scan(x):
    if x.shape[-3:]==(32,32,3):
        return panels.scan(x,'row')
    if x.shape[-3:]==(16,16,3):
        return small.scan(x)
    raise ValueError('unsupported RGB geometry')


def unscan(x,side):
    if x.dtype!=np.uint8 or x.ndim!=2 or x.shape[1]!=3*side**2 or side not in SIDES:
        raise ValueError('invalid byte row')
    return panels.inverse(x,'row') if side==32 else small.unscan(x)


def charge(n,c,factor=6):
    return dict(trunk=int(factor*n*2664),head=int(factor*n*24*c),total=int(factor*n*(2664+24*c)))


def paired(lengths,c,side):
    pairs = list(islice(batches(SEED,len(lengths)),len(lengths)//2))
    slots = sum(2*max(int(lengths[i]),int(lengths[j])) for i,j in pairs)
    active = int(sum(lengths))
    return dict(valid=active,paid=slots,pad=slots-active,occupancy=active/slots,pairs=pairs,
                per_pixel=charge(slots,c)['total']/(len(lengths)*side**2),**charge(slots,c))


def stop(lengths,c):
    budget = flow.CompleteBudget(TARGET)
    for i,j in batches(SEED,80):
        cost = charge(2*max(lengths[i],lengths[j]),c)['total']
        if not budget.fits_closer(cost):
            break
        budget.commit(cost)
    budget.check()
    return dict(steps=budget.steps,total=budget.total,next_step=cost)


def assets():
    guard()
    assert flow.pilot.STEPS==16 and flow.pilot.BATCH==2 and flow.pilot.WIDTH==24
    old,book = frozen.locked()
    assert all(sha(Path(f))==h for f,h in old['sources'].items())
    assert all(sha(metric.cover.ASSET/f)==h for f,h in old['feature_assets'].items())
    return old,book


def lock_check(out):
    old,book=assets()
    lock=read(out/'lock.json')
    assert sha(out.parent/'protocol.md')==lock['protocol'] and sha(out/'stream.npz')==lock['stream']
    assert sha(panels.OLD/'inputs-lock.json')==lock['origin'] and not lock['formal_read']
    assert all(sha(f)==lock['sources'][f.name] for f in FILES)
    return lock,old,book


def streams(out,side,arm):
    with np.load(out/'stream.npz',allow_pickle=False) as data:
        if arm=='raw':
            return list(scan(data[f'rgb{side}']).astype(np.int64))
        return list(np.split(data[f'bpe{side}_ids'].astype(np.int64),
                             np.cumsum(data[f'bpe{side}_lengths'])[:-1]))


def prepare(out):
    old,book = assets()
    with np.load(prior.LOW/'inputs.npz',allow_pickle=False) as z:
        images = np.concatenate([unscan(z['raw_fit'],32),z['reference']])
    assert images.shape==(100,32,32,3) and images.dtype==np.uint8
    hashes = old['fit']+old['ref']
    assert [frozen.digest(x) for x in images]==hashes and len(set(hashes))==100
    data = {'rgb32':images,'rgb16':images[:,8:24,8:24,:].copy()}
    np.testing.assert_array_equal(scan(images).reshape(100,16,16,12)[:,4:12,4:12].reshape(100,768),
                                  scan(data['rgb16']))
    ledger,roster,records = {},{},[]
    donors = np.random.default_rng(291210380).choice(80,size=12)
    for side in SIDES:
        rgb = data[f'rgb{side}']
        raw = scan(rgb)
        np.testing.assert_array_equal(unscan(raw,side),rgb)
        mapping = np.argsort(book[2])
        ids = [mapping[item.ids] for item in book[0].encode_batch(pack_text(raw,256),add_special_tokens=False)]
        restored = decode_rows(book[0],[book[2][s] for s in ids],3*side**2,256)
        np.testing.assert_array_equal(raw,restored)
        np.testing.assert_array_equal(unscan(restored,side),rgb)
        panels.write_streams(data,f'bpe{side}',ids)
        for j,tokens in enumerate(ids):
            assert b''.join(book[1][t] for t in tokens)==raw[j].tobytes()
            records.append(dict(side=side,index=j,role='fit' if j<80 else 'seen',
                                original=hashes[j],rgb=frozen.digest(rgb[j]),raw=len(raw[j]),bpe=len(tokens),
                                multi=int((tokens>=256).sum()),roundtrip=True))
        for arm,rows,c in (('raw',raw,256),('bpe',ids,1280)):
            lens = list(map(len,rows))
            ledger[f'{side}-{arm}'] = dict(classes=c,fit=paired(lens[:80],c,side),seen=paired(lens[80:],c,side),
                                           stop=stop(lens[:80],c))
        roster[str(side)]=[key|dict(fit_index=int(j),bpe_length=len(ids[j])) for j,key in zip(donors,old['identities'],strict=True)]
        if side==32:
            assert all(c['bpe_length']==k['bpe_length'] for c,k in zip(roster['32'],old['identities'],strict=True))
        print(side,[(arm,ledger[f'{side}-{arm}']['stop']) for arm in ARMS],flush=True)
    archive(out/'stream.npz',data)
    with (out/'images.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    for side in SIDES:
        for arm in ARMS:
            rows=streams(out,side,arm)
            for x,source in zip(rows,scan(data[f'rgb{side}']),strict=True):
                assert b''.join(book[1][k] for k in x)==source.tobytes()
    save(out/'lock.json',dict(seed=SEED,work=ledger,roster=roster,fit=old['fit'],ref=old['ref'],
         labels=read(prior.LOW/'protocol.json')['labels'],formal_read=False,
         protocol=sha(out.parent/'protocol.md'),origin=sha(panels.OLD/'inputs-lock.json'),
         stream=sha(out/'stream.npz'),csv=sha(out/'images.csv'),words=sha(prior.WORDS),
         sources={f.name:sha(f) for f in FILES}))


def train_to(rows,arm,*,resume=None,one=False):
    guard()
    c = 256 if arm=='raw' else 1280
    torch.manual_seed(SEED)
    model = prior.NATIVE_ENDPOINT(256) if arm=='raw' else prior.init(SEED)
    assert all(p.dtype==torch.float32 for p in model.parameters())
    saved,gradients={},{}
    def inspect(name):
        def capture(grad):
            assert torch.isfinite(grad).all()
            gradients[name]=grad.detach().clone()
        return capture
    hooks = [p.register_hook(inspect(k)) for k,p in model.named_parameters()] if one else []
    def schedule():
        for j,pair in enumerate(batches(SEED,80)):
            if j%16==0:
                guard()
            yield np.asarray(pair)
    try:
        with patch.object(flow.pilot,'Endpoint',return_value=model) as factory:
            _,_,trace,_,seconds,_,_=flow.train(rows,c,c,torch.device('cpu'),TARGET,seed=SEED,
                resume=resume,capture=saved,step_limit=1 if one else None,
                schedule=schedule(),step_noise=lambda i:prior.old_high.noise_seed(SEED,i))
            factory.assert_called_once_with(c)
    finally:
        for h in hooks:
            h.remove()
    assert flow.pilot.Endpoint is prior.NATIVE_ENDPOINT
    assert saved['device']=='cpu' and saved['seed']==SEED
    assert all(np.isfinite(t['loss']) and t['logit_values']==2*c*max(t['active_lengths']) for t in trace)
    assert {int(x['step']) for x in saved['optimizer']['state'].values()}=={len(trace)}
    if one:
        assert len(trace)==1 and gradients.keys()==dict(model.named_parameters()).keys()
        assert all(float(torch.linalg.vector_norm(g))>0 for g in gradients.values())
    return saved,seconds,gradients


def persist(p,s):
    with p.open('xb') as f:
        torch.save(s,f)
    restored=torch.load(p,map_location='cpu',weights_only=True)
    assert restored['trace']==s['trace'] and restored['initial']==s['initial']
    assert torch.equal(s['rng'],restored['rng'])
    assert all(torch.equal(x,restored['model'][key]) for key,x in s['model'].items())
    return restored


def first(out):
    lock,old,_ = lock_check(out)
    directory=out/'first'
    directory.mkdir()
    overview={}
    for side in SIDES:
        for arm in ARMS:
            name=f'{side}-{arm}'
            rows=streams(out,side,arm)[:80]
            state,seconds,grads=train_to(rows,arm,one=True)
            assert state['initial']==old['known']['36-291203-raw']['initial']
            step=state['trace'][0]
            if side==32:
                path,_,_=panels.old_paths(SEED,arm)
                hist=torch.load(path,map_location='cpu',weights_only=True)
                assert hist['trace'][0]==step
            p=directory/(name+'.pt')
            persist(p,state)
            gfile=directory/(name+'-grads.npz')
            archive(gfile,{k:g.numpy() for k,g in grads.items()})
            overview[name]=dict(trace=step,wall_s=seconds,gradient_sha=sha(gfile),checkpoint=sha(p),
                                norm={k:float(g.norm()) for k,g in grads.items()},matched_old_first=side==32)
            print(name,step['active_lengths'],step['loss'],state['total'],flush=True)
    assert len({(tuple(x['trace']['fit_indices']),tuple(x['trace']['noise_times'])) for x in overview.values()})==1
    save(out/'first.json',dict(first=overview,lock=sha(out/'lock.json')))


def train(out):
    lock,old,_=lock_check(out)
    start=read(out/'first.json')
    assert start['lock']==sha(out/'lock.json')
    directory=out/'train'
    directory.mkdir()
    results={}
    for side in SIDES:
        for arm in ARMS:
            guard()
            name=f'{side}-{arm}'
            plan=lock['work'][name]
            c=plan['classes']
            rows=streams(out,side,arm)[:80]
            first_path=out/'first'/(name+'.pt')
            proof=start['first'][name]
            assert sha(first_path)==proof['checkpoint']
            primer=torch.load(first_path,map_location='cpu',weights_only=True)
            if side==32:
                p,_,_=panels.old_paths(SEED,arm)
                state=torch.load(p,map_location='cpu',weights_only=True)
                seconds=None
            else:
                p=directory/(name+'.pt')
                fresh,seconds,_=train_to(rows,arm,resume=primer)
                state=persist(p,fresh)
            trace=state['trace']
            assert trace[:1]==primer['trace']
            assert state['seed']==SEED and state['device']=='cpu'
            assert state['initial']==old['known']['36-291203-raw']['initial']
            assert {int(x['step']) for x in state['optimizer']['state'].values()}=={len(trace)}
            assert all(torch.isfinite(x).all() and x.dtype==torch.float32 for x in state['model'].values())
            work,rng=prior.trace_check(trace,SEED,rows,c)
            assert work==state['total']==plan['stop']['total'] and len(trace)==plan['stop']['steps']
            assert abs(work-TARGET)<=.05*TARGET and torch.equal(rng,state['rng'])
            valid=sum(sum(t['active_lengths']) for t in trace)
            paid=sum(2*max(t['active_lengths']) for t in trace)
            bill=charge(paid,c)
            assert bill['total']==work and bill['head']==sum(t['conv_train_flop']['head'] for t in trace)
            assert paid*c==sum(t['logit_values'] for t in trace)
            results[name]=dict(path=str(p),sha256=sha(p),reused=side==32,first=sha(first_path),
                seconds_after_first=seconds,step_count=len(trace),classes=c,initial=state['initial'],
                valid=valid,paid=paid,pad=paid-valid,logit_count=paid*c,occupancy=valid/paid,
                per_pixel=work/(2*side**2*len(trace)),**bill)
            save(directory/(name+'.json'),dict(**results[name],trace=trace,lock=sha(out/'lock.json')))
            print(name,results[name],flush=True)
        assert abs(results[f'{side}-raw']['total']-results[f'{side}-bpe']['total'])<=.05*TARGET
    save(out/'training.json',dict(cells=results,lock=sha(out/'lock.json')))


def decode(ids,book,side,arm):
    c=256 if arm=='raw' else 1280
    if ids.ndim!=1 or ids.dtype.kind not in 'ui' or (ids<0).any() or (ids>=c).any():
        raise ValueError('bad tokens')
    flat=np.frombuffer(b''.join(book[1][i] for i in ids),np.uint8)
    if len(flat)!=3*side**2:
        raise ValueError('bad output length')
    if arm=='bpe':
        np.testing.assert_array_equal(decode_rows(book[0],[book[2][ids]],len(flat),256)[0],flat)
    rgb=unscan(flat[None],side)[0].copy()
    np.testing.assert_array_equal(scan(rgb)[0],flat)
    return rgb


@torch.inference_mode()
def generate16(model,book,key,arm):
    # The shard runner's endpoint callback takes the requested canvas length.
    # The raw branch returns the untouched multinomial output.
    words=book[1][:model.head.out_channels]
    widths=np.array(list(map(len,words)))
    canvas=key['bpe_length'] if arm=='bpe' else 768
    extras,paid={},[]
    def meter(layer,src,y):
        assert src[0].shape[2]==canvas and y.shape==(1,layer.out_channels,canvas)
        paid.append(int(y.numel()*2*layer.weight[0].numel()))
    def finish(logits,free,identity,timings):
        assert logits.shape==(canvas,len(words)) and np.isfinite(logits).all()
        extras['last']=logits.copy()
        tokens=free
        if arm=='bpe':
            lp,groups,lens,_=prior.exact.prepare(logits,widths,canvas)
            extra=768-canvas
            dp=prior.exact.suffix(groups,lens-1,extra)
            tokens=prior.exact.exact_sample(lp,widths-1,dp,extra,identity['constraint_seed'])
            extras.update(log_mass=float(dp[0,-1]),dp_cells=int(dp.size))
        return dict(failure=None,free_bytes=int(widths[free].sum())),tokens,free,decode(tokens,book,16,arm)
    hooks=[layer.register_forward_hook(meter) for layer in (model.input,model.body,model.head)]
    try:
        status,ids,free,rgb=prior.generate(model,words,None,[dict(key,bpe_length=canvas)],
                                           timings={},endpoint=finish,device='cpu')[0]
    finally:
        for hook in hooks:
            hook.remove()
    assert len(paid)==48 and sum(paid)==charge(16*canvas,len(words),2)['total']
    assert status['failure'] is None
    return ids,free,rgb,extras,paid


def sample(out):
    lock,old,book=lock_check(out)
    training=read(out/'training.json')
    assert training['lock']==sha(out/'lock.json')
    directory=out/'samples'
    directory.mkdir()
    reports={}
    for side in SIDES:
        for arm in ARMS:
            name=f'{side}-{arm}'
            cell=training['cells'][name]
            path=Path(cell['path'])
            assert sha(path)==cell['sha256']
            c=cell['classes']
            model=prior.NATIVE_ENDPOINT(c)
            model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'])
            model.eval()
            if side==32:
                old_path,src,manifest=panels.old_paths(SEED,arm)
                assert old_path==path
                with np.load(src,allow_pickle=False) as z:
                    cached=dict(z)
            records,storage,images=[],{},[]
            for j,key in enumerate(lock['roster'][str(side)]):
                guard()
                n=key['bpe_length'] if arm=='bpe' else side*side*3
                entry={k:key[k] for k in ('flow_seed','identity')}
                if arm=='bpe':
                    entry.update({k:key[k] for k in ('fit_index','bpe_length','constraint_seed')})
                try:
                    if side==32:
                        oldrow=manifest['rows'][j]
                        assert oldrow['failure'] is None and all(oldrow[k]==v for k,v in entry.items() if k!='fit_index')
                        ids,free=cached[f'ids_{j:02d}'],cached[f'free_{j:02d}']
                        tag,h=('rgb','rgb_sha256') if arm=='raw' else ('bpe','exact_sha256')
                        rgb=cached[f'{tag}_{j:02d}']
                        assert frozen.digest(rgb)==oldrow[h]
                        if arm=='bpe':
                            entry.update(log_mass=-oldrow['negative_log_mass'],dp_cells=(n+1)*(3072-n+1))
                    else:
                        ids,free,rgb,extra,paid=generate16(model,book,key,arm)
                        storage[f'last_{j:02d}']=extra.pop('last')
                        storage[f'conv_{j:02d}']=np.array(paid).reshape(16,3)
                        entry.update(extra)
                    assert ids.shape==free.shape==(n,) and (free>=0).all() and (free<c).all()
                    np.testing.assert_array_equal(decode(ids,book,side,arm),rgb,strict=True)
                    size=sum(len(book[1][i]) for i in free)
                    if side==32:
                        assert size==oldrow['free_bytes']
                    if arm=='raw':
                        np.testing.assert_array_equal(ids,free)
                    else:
                        assert np.isfinite(entry['log_mass'])
                    with (directory/f'{name}-{j:02d}.png').open('xb') as f:
                        Image.fromarray(rgb).save(f,format='PNG')
                    with Image.open(directory/f'{name}-{j:02d}.png') as f:
                        np.testing.assert_array_equal(np.asarray(f),rgb,strict=True)
                    storage[f'ids_{j:02d}']=ids
                    storage[f'free_{j:02d}']=free
                    images.append(rgb)
                    entry.update(failure=None,slots=n,nfe=16,paid=16*n,free_bytes=size,rgb_sha=frozen.digest(rgb),
                                 byte_count=rgb.size,**charge(n*16,c,2))
                except Exception as exc:
                    entry.update(failure=repr(exc))
                records.append(entry)
            storage['rgb']=np.stack(images) if images else np.empty((0,side,side,3),np.uint8)
            file=directory/(name+'.npz')
            archive(file,storage)
            reports[name]=dict(rows=records,attempts=12,valid=len(images),checkpoint=cell['sha256'],
                source=sha(src) if side==32 else None,samples=sha(file),reused=side==32,
                lock=sha(out/'lock.json'))
            save(file.with_suffix('.json'),reports[name])
            print(name,len(images),'/ 12',flush=True)
    save(out/'samples.json',reports)
    if any(v['valid']!=v['attempts'] for v in reports.values()):
        raise RuntimeError('incomplete panel; no scoring')


@torch.inference_mode()
def score(out):
    lock,old,book=lock_check(out)
    report=read(out/'samples.json')
    assert len(report)==4 and all(x['attempts']==x['valid']==12 for x in report.values())
    asset=metric.cover.ASSET
    net=metric.ViTForImageClassification.from_pretrained(str(asset),local_files_only=True).eval()
    pre=metric.ViTImageProcessor.from_pretrained(str(asset),local_files_only=True)
    rng=np.random.default_rng(291203263)
    label=np.array(lock['labels'])
    assert np.bincount(label).tolist()==[2]*10
    gp=metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)
    rp=metric.frequencies(rng,label,1999)
    features=dict(labels=label,gp=gp,rp=rp)
    statements={}
    with np.load(out/'stream.npz') as source:
        for side in SIDES:
            guard()
            ref=metric.cover.features(source[f'rgb{side}'][80:],net,pre)
            features[f'{side}-reference']=ref
            stats,draws={},{}
            for arm in ARMS:
                name=f'{side}-{arm}'
                case=report[name]
                file=out/'samples'/(name+'.npz')
                assert case['samples']==sha(file)
                assert case['lock']==sha(out/'lock.json')
                with np.load(file) as rec:
                    images=rec['rgb']
                assert images.shape==(12,side,side,3)
                assert [frozen.digest(x) for x in images]==[r['rgb_sha'] for r in case['rows']]
                assert [r['identity'] for r in case['rows']]==[r['identity'] for r in lock['roster'][str(side)]]
                x=metric.cover.features(images,net,pre)
                features[name]=x
                probe=metric.Decomposition(x,ref,ref)
                point=metric.cover.mmd(x,ref)
                assert abs(probe.evaluate(unbiased=True)[0,0]-point)<1e-10
                draws[arm]=probe.evaluate(gp,rp,unbiased=True)[:,0]
                stats[arm]=prior.base.summarize(point,draws[arm])
                if side==32:
                    original=read(panels.OLD/'report.json')
                    assert original['features_sha256']==sha(panels.OLD/'features.npz')
                    with np.load(panels.OLD/'features.npz') as previous:
                        np.testing.assert_allclose(previous['reference'],ref,atol=2e-5,rtol=0)
                        np.testing.assert_allclose(previous[f'36_291203_{arm}'],x,atol=2e-5,rtol=0)
                    assert abs(original['slots']['36-291203']['scores'][arm]['estimate']-point)<1e-4
            diff=stats['bpe']['estimate']-stats['raw']['estimate']
            stats['bpe_minus_raw']=prior.base.summarize(diff,draws['bpe']-draws['raw'])
            stats['direction']=prior.infer_direction([diff],stats['bpe_minus_raw'])
            statements[str(side)]=stats
            print(side,stats,flush=True)
    archive(out/'features.npz',features)
    save(out/'scores.json',dict(by_side=statements,features=sha(out/'features.npz'),
          sample_record=sha(out/'samples.json'),assets=old['feature_assets'],formal_read=False))


def minimum(raw,lookup,widths):
    # At prefix i choose any dictionary word whose entire expansion matches.
    # No requirement to respect training merge priority, so this relaxes actual BPE.
    x=raw.tobytes()
    best=[len(x)+1]*(len(x)+1)
    best[-1]=0
    pick=[None]*len(x)
    for i in range(len(x)-1,-1,-1):
        for width in widths:
            if i+width>len(x):
                break
            k=lookup.get(x[i:i+width])
            if k is not None and 1+best[i+width]<best[i]:
                best[i]=1+best[i+width]
                pick[i]=(k,i+width)
    offset=0
    tokens=[]
    while offset<len(x):
        k,offset=pick[offset]
        tokens.append(k)
    assert offset==len(x) and len(tokens)==best[0]
    return np.asarray(tokens,dtype=np.int64)


def bounds(out):
    lock,old,book=lock_check(out)
    lookup={word:i for i,word in enumerate(book[1])}
    assert len(lookup)==1280
    widths=sorted(set(map(len,lookup)))
    assert widths[0]==1
    work=read(out/'training.json')['cells']
    scores=read(out/'scores.json')
    samples=read(out/'samples.json')
    assert scores['sample_record']==sha(out/'samples.json')
    extra,table,stats={},[],{}
    for side in SIDES:
        guard()
        r,b=f'{side}-raw',f'{side}-bpe'
        raw,canon=streams(out,side,'raw'),streams(out,side,'bpe')
        short=[]
        for j,(xs,tokens) in enumerate(zip(raw,canon,strict=True)):
            row=xs.astype(np.uint8)
            optimum=minimum(row,lookup,widths)
            assert len(optimum)<=len(tokens)
            np.testing.assert_array_equal(decode(optimum,book,side,'bpe'),unscan(row[None],side)[0])
            short.append(optimum)
            table.append(dict(index=j,side=side,role='fit' if j<80 else 'seen',
                              raw=len(row),actual=len(tokens),shortest=len(optimum),
                              ratio_floor=charge(len(optimum),1280)['total']/charge(len(row),256)['total']))
        panels.write_streams(extra,str(side),short)
        result={}
        for role,area in (('fit',slice(0,80)),('seen',slice(80,100))):
            anchor=lock['work'][r][role]
            costs=lock['work'][b][role]
            minimum_len=list(map(len,short[area]))
            lower=paired(minimum_len,1280,side)
            assert anchor['pairs']==lower['pairs']==costs['pairs']
            result[role]=dict(
                ratio=costs['total']/anchor['total'],position_saving=1-costs['paid']/anchor['paid'],
                no_pad=charge(costs['valid'],1280)['total']/anchor['total'],
                shortest_paid=lower['paid'],shortest_valid=lower['valid'],
                shortest_b2=lower['total']/anchor['total'],
                shortest_no_pad=charge(lower['valid'],1280)['total']/anchor['total'],
                break_even_paid=int(anchor['paid']*8808//33384),
                count_at_or_below_break_even=sum(n*33384<=3*side**2*8808 for n in minimum_len))
        # Idealized upper bound on purchased optimizer steps, not a new training trajectory.
        floor=list(map(len,short[:80]))
        used=0
        for i,(x,y) in enumerate(batches(SEED,80)):
            next_work=charge(floor[x]+floor[y],1280)['total']
            if abs(used+next_work-TARGET)>=abs(used-TARGET):
                break
            used+=next_work
        result['upper_updates_shortest_zero_pad']=i
        result['training_ratio']=work[b]['per_pixel']/work[r]['per_pixel']
        result['update_ratio']=work[b]['step_count']/work[r]['step_count']
        result['generation']={}
        for name in (r,b):
            manifest=samples[name]
            assert manifest['valid']==12
            rows=manifest['rows']
            cost={k:sum(v[k] for v in rows) for k in ('paid','trunk','head','total','slots')}
            cost['per_pixel']=cost['total']/(side**2*12)
            cost['free_ok']=sum(v['free_bytes']==3*side**2 for v in rows)
            cost['sum_dp_cells']=sum(v.get('dp_cells',0) for v in rows)
            cost['mean_nats_per_pixel']=float(np.mean([-v.get('log_mass',0) for v in rows])/side**2)
            result['generation'][name]=cost
        result['generation_ratio']=result['generation'][b]['total']/result['generation'][r]['total']
        result['parity']=all(x<=1 for x in (result['fit']['ratio'],result['seen']['ratio'],
                         result['training_ratio'],result['generation_ratio'])) and result['update_ratio']>=.95
        stats[str(side)]=result
    change={k:stats['32'][k]['ratio']/stats['16'][k]['ratio']-1 for k in ('fit','seen')}
    for k in ('training_ratio','update_ratio','generation_ratio'):
        change[k]=stats['32'][k]/stats['16'][k]-1
    trend=all(change[k]<=-.05 for k in ('fit','seen','generation_ratio')) and change['update_ratio']>=.05
    parity=all(a['parity'] for a in stats.values())
    quality=all(a['direction']=='first arm improves' for a in scores['by_side'].values())
    with (out/'shortest.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    archive(out/'shortest.npz',extra)
    summary=dict(stats=stats,change=change,break_even_fraction=8808/33384,
                 parity=parity,trend=trend,quality=quality,nominate=quality and (trend or parity),
                 samples=sha(out/'samples.json'),training=sha(out/'training.json'),
                 lock=sha(out/'lock.json'),scores=sha(out/'scores.json'),shortest=sha(out/'shortest.npz'))
    save(out/'decision.json',summary)
    print(change,summary['nominate'],flush=True)


if __name__=='__main__':
    root,phase=setup()
    if phase=='prepare':
        prepare(root)
    elif phase=='first':
        first(root)
    elif phase=='train':
        train(root)
    elif phase=='sample':
        sample(root)
    elif phase=='score':
        score(root)
    elif phase=='bounds':
        bounds(root)
    else:
        raise ValueError('unknown phase')
