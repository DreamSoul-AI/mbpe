"""CPU-only zero-update development pairs for three archived generator seeds."""
from pathlib import Path
from unittest.mock import patch
from itertools import islice
import json
import struct
import hashlib
import numpy as np
import torch
from PIL import Image

import cifar10_five_init as base
from cifar10_five_init import (discrete,delivery,guard,setup,archive,read,save,sha,
    digest,metrics,prior,interval,write_csv,ReachIndex,CPU)
from cifar10_fm_first_budget_support import in_budget

SEEDS=(291203,291204,291205)
ARMS=('raw','bpe')
SMALL=Path('tmp/2026-12-04-cifar-dev-mmd/run')
NEAR=Path('tmp/2026-12-04-cifar-fit-neighbor/run')
DENSE=Path('tmp/2026-12-07-cifar-bpe80-dense-terminal/run-r02')
HIGH=Path('tmp/2026-12-07-cifar-bpe80-seed40')
FIVE=Path('tmp/2026-12-13-cifar-five-init/run-r01')
KEYS=('identity','training_seed','flow_seed','constraint_seed','bpe_length')
FUN={}


def main():
    out,stage=setup()
    guard()
    FUN[stage](out)


def get_model(seed,arm):
    # Capture actual parameters before optimization. The callback cannot step.
    class Halt(Exception):
        pass
    captured=[]
    def observe(params,**kwargs):
        captured.extend(p.detach().clone() for p in params)
        raise Halt
    size=256 if arm=='raw' else 1280
    with patch.object(torch.optim,'AdamW',observe):
        try:
            discrete.train(None,1280,size,CPU,2**38,seed=seed)
        except Halt:
            pass
    with patch.object(base,'SEED',seed):
        model=base.initial(arm).eval()
    for saved,v in zip(captured,model.parameters(),strict=True):
        assert torch.equal(saved,v)
    return model


def philox_x(n,seed,call):
    # DistributionTemplates.h: first lane for each element in these small contiguous launches.
    # Counter [offset/4,0,linear thread,0], key from the 64-bit seed.
    mask=0xffffffff
    a=np.full(n,call,dtype=np.uint64)
    b=np.zeros(n,dtype=np.uint64)
    c=np.arange(n,dtype=np.uint64)
    d=b.copy()
    for i in range(10):
        p,q=a*0xd2511f53,c*0xcd9e8d57
        a,b,c,d=((q>>32)^b^((seed+i*0x9e3779b9)&mask),q&mask,
                 (p>>32)^d^(((seed>>32)+i*0xbb67ae85)&mask),p&mask)
    return a


def uniform(x):
    v=((x.astype(np.float64)+.5)*2**-32).astype(np.float32)
    return torch.from_numpy(np.where(v==1,np.float32(0),v))


def first_batch(seed,arm,model,rows,entry,out):
    width=max(map(len,rows))
    assert list(map(len,rows))==entry['active_lengths'] and entry['fit_indices']==[23,20]
    x=torch.full((2,width),-100)
    for i,row in enumerate(rows):
        x[i,:len(row)]=torch.tensor(row,dtype=torch.long)
    classes=model.head.out_channels
    t=uniform(philox_x(2,seed+1,0))
    noise=torch.from_numpy((philox_x(x.numel(),seed+1,1)%classes).astype('int64')).view_as(x)
    u=uniform(philox_x(x.numel(),seed+1,2)).view_as(x)
    assert (u-t[:,None]).abs().min()>2e-7
    state=torch.where(u<t[:,None],x,noise)
    logits=model(state,t,x!=-100)
    loss=torch.nn.functional.cross_entropy(logits,x).item()
    diff=abs(loss-entry['loss'])
    print(seed,arm,'CPU with reconstructed Philox',t.tolist(),loss,'archive',entry['loss'],'error',diff,flush=True)
    assert diff<=1e-5
    data=dict(t=t,noise=noise,u=u,state=state,x=x,logits=logits)
    f=out/f'first-{seed}-{arm}.npz'
    archive(f,{k:v.numpy() for k,v in data.items() if k!='logits'})
    return dict(loss=loss,original=entry['loss'],difference=diff,fit_indices=entry['fit_indices'],times=t.tolist(),
                hashes={k:digest(v.numpy()) for k,v in data.items()},file=sha(f))


def history(slot,seed,power,arm,model,fit,words_sha,flat_sha,lengths):
    path=Path(slot['path'])
    assert sha(path)==slot['sha256']
    if 'protocol_sha256' in slot:
        assert sha(path.parent/'protocol.json')==slot['protocol_sha256']
    data=torch.load(path,map_location='cpu',weights_only=True)
    fingerprint=discrete.overlay(model)
    if (seed,power,arm)==(291203,38,'raw'):
        cfg=read(path.parent/'protocol.json')
        assert cfg['seed']==seed and cfg['identity']['fit']==fit
        report=read(path.parent/'report.json')['raw']
        assert report['shared_initial_sha256']==fingerprint
        trace=report['updates']
        loaded=data
        cursor=None
    else:
        bind,state=data['binding'],data['state']
        assert data['power']==power and bind['fit_sha256']==fit and bind['classes']==model.head.out_channels
        assert state['seed']==bind['training_seed']==seed and bind['schedule_seed']==SEEDS[0]
        assert bind['batch']==2 and bind['device']==state['device']=='cuda:0'
        assert state['initial']==fingerprint
        if arm=='bpe':
            assert bind['vocabulary_sha256']==words_sha and bind['fit_id_payload_sha256']==flat_sha
        trace=state['trace']
        cursor=struct.unpack('<QQ',bytes(state['rng'].tolist()))
        assert cursor==(seed+1,12*len(trace))
        assert state['total']==trace[-1]['cumulative_conv_flop']
        assert len(state['optimizer']['state'])==7 and all(int(row['step'])==len(trace) for row in state['optimizer']['state'].values())
        loaded=state['model']
    assert len(trace)==slot['steps']
    assert set(loaded)==set(model.state_dict())
    for name,v in model.state_dict().items():
        assert v.shape==loaded[name].shape and loaded[name].dtype==v.dtype and torch.isfinite(loaded[name]).all()
    bill=dict(input=0,body=0,head=0)
    paid=active=total=0
    for ids,row in zip(islice(discrete.groups(80),len(trace)),trace,strict=True):
        ns=lengths[ids].tolist()
        assert ids.tolist()==row['fit_indices'] and ns==row['active_lengths']
        pos=2*max(ns)
        assert row['logit_values']==pos*model.head.out_channels
        assert row['conv_train_flop']==discrete.cost(model,pos)
        for k,v in row['conv_train_flop'].items():bill[k]+=v
        total+=sum(row['conv_train_flop'].values())
        assert row['cumulative_conv_flop']==total
        paid+=pos
        active+=sum(ns)
    assert total==slot.get('flop',slot.get('work'))
    return dict(path=str(path),sha256=slot['sha256'],overlay=fingerprint,steps=len(trace),total=total,
                paid=paid,active=active,device='cuda:0',cursor=cursor,bill=bill),trace


def sources():
    protocol=read(DENSE/'protocol.json')
    src=read(SMALL/'manifest.json')
    near=read(NEAR/'manifest.json')
    upper=read(HIGH/'endpoints-r02/report.json')
    assert sha(SMALL/'manifest.json')==read(SMALL/'report.json')['manifest_sha256']
    assert sha(DENSE/'protocol.json')==read(DENSE.parent/'audit/independent-dense-terminal.json')['protocol_sha256']
    assert not any([src['formal_reference_or_output_read'],protocol['formal_data_read'],upper['formal_data_read'],
                    near['formal_reference_loaded'],near['formal_outputs_loaded']])
    assert src['reference']==protocol['reference']
    assert upper['preflight_sha256']==sha(HIGH/'preflight.json')
    cases=protocol['cases']
    cases['291204_40']=upper['arms']
    slots={(x['seed'],38,x['arm']):x for x in near['checkpoints']}
    top=read(base.BENCH/'manifest.json')['slots']
    for name in ['raw','bpe80']:
        slots[291203,40,name]=top['raw40' if name=='raw' else 'bpe80-40']
        meta=read(HIGH/'verified/report.json')['arms'][name]
        assert meta['exact_old_trace']
        slots[291204,40,name]=dict(path=str(HIGH/'verified'/f'{name}-40.pt'),sha256=meta['checkpoint_sha256'],
                                    steps=meta['steps'],work=meta['work'])
    return near,src,protocol,cases,slots


def token_rows(near,words):
    f=base.VOCAB/'streams.npz'
    assert sha(f)==read(base.VOCAB/'protocol.json')['streams_sha256']
    with np.load(f) as z:
        raw=z['raw'][:80]
        flat=z['full80_ids']
        length=z['full80_lengths'][:80]
        bpe=np.split(flat,np.cumsum(length))[:80]
    assert len(raw)==len(bpe)==80
    for i,(x,y) in enumerate(zip(raw,bpe,strict=True)):
        np.testing.assert_array_equal(discrete.pilot.pixel_rows(words,y),x)
        assert digest(discrete.pilot.pixels(x))==near['fit'][i]
    return dict(raw=raw,bpe=bpe),hashlib.sha256(np.concatenate(bpe).astype('<u2').tobytes()).hexdigest()



@torch.inference_mode()
def qualify(out):
    assert philox_x(1,0,0)[0]==0x6627e8d5
    near,src,protocol,cases,slots=sources()
    five=read(FIVE/'init.json')
    assert near['fit']==five['fit'] and near['diagnostic']==five['reference']==src['reference']['hashes']
    assert len(set(near['fit']+near['diagnostic']))==100
    words=[bytes.fromhex(x) for x in read(base.FIT80/'report.json')['fit80_words']]
    vocab=sha(base.FIT80/'fit80-bpe.json')
    assert vocab==near['vocab_sha256']==protocol['vocabulary_sha256']
    data,flat_sha=token_rows(near,words)
    funds,panels,initials,arms={},{},{},{}
    for seed in SEEDS:
        pairs=[x for x in src['pairs'] if x['seed']==seed]
        assert [row['cohort'] for row in pairs]==['existing_bpe']*6+['new_pairs']*6
        roster=[{k:r[k] for k in KEYS} for r in cases[f'{seed}_38']['raw'][:12]]
        assert len(roster)==12 and [r['identity'] for r in roster]==[row['identity'] for row in pairs]
        panels[seed]=roster
        for j,arm in enumerate(ARMS):
            guard()
            model=get_model(seed,arm)
            name='raw' if j==0 else 'bpe80'
            key=f'{seed}_{arm}'
            earlier=None
            for p in ([38,40] if seed!=291205 else [38]):
                kk=f'{seed}_{p}_{arm}'
                slot=slots[seed,p,name]
                print('checking',kk,slot['path'],flush=True)
                info,trace=history(slot,seed,p,arm,model,near['fit'],vocab,flat_sha,np.array(list(map(len,data[arm]))))
                rows=cases[f'{seed}_{p}'][name][:12]
                for i,(row,identity) in enumerate(zip(rows,roster,strict=True)):
                    assert row['failure'] is None and row['steps']==16 and row.get('tensor_batch',1)==1
                    assert all(row[k]==v for k,v in identity.items())
                    assert row['training_seed']==seed and row['checkpoint_sha256']==slot['sha256']
                    if p==38:
                        assert pairs[i]['checkpoints'][j]==slot['sha256'] and pairs[i]['rgb_sha256'][j]==row['rgb_sha256']
                arms[kk]=rows
                if earlier is None:
                    first=first_batch(seed,arm,model,[data[arm][i] for i in (23,20)],trace[0],out)
                    earlier=trace
                else:
                    info['prefix_max_loss_error']=max(abs(x['loss']-y['loss']) for x,y in zip(earlier,trace))
                    assert info['prefix_max_loss_error']<=1e-5
                    if seed==291204 or arm=='bpe':
                        assert trace[:len(earlier)]==earlier
                funds[kk]=info
            path=out/f'init-{key}.npz'
            archive(path,{k:v.numpy() for k,v in model.state_dict().items()})
            initials[key]=dict(full=base.digest_weights(model),shared=info['overlay'],first=first,sha=sha(path))
            if seed==291203:
                assert initials[key]['full']==five['routes'][arm]['full']
        assert initials[f'{seed}_raw']['shared']==initials[f'{seed}_bpe']['shared']
    assert len({v['shared'] for v in initials.values()})==3
    for k in KEYS[:1]+KEYS[2:4]:
        assert len({x[k] for group in panels.values() for x in group+[]})==36
        assert not {x[k] for group in panels.values() for x in group}.intersection(x[k] for x in five['roster'])
    sources_list=[DENSE/'protocol.json',SMALL/'manifest.json',NEAR/'manifest.json',HIGH/'endpoints-r02/report.json',
                  FIVE/'init.json',FIVE/'effects.json',FIVE/'pixels.npz',FIVE/'features.npz',base.VOCAB/'streams.npz',
                  base.FIT80/'fit80-bpe.json',Path(discrete.__file__),Path(discrete.pilot.__file__),Path(base.__file__),
                  base.FIVE/'measure.py',out.parent/'protocol.md']
    save(out/'qualification.json',dict(roster=panels,arms=arms,initials=initials,training=funds,fit=near['fit'],
         refs=near['diagnostic'],dev=True,formal=False,files={str(x):sha(x) for x in sources_list}))
    print('OK',len(funds),len(initials))

FUN['qualify']=qualify

def locked(out):
    q=read(out/'qualification.json')
    assert not q['formal'] and q['dev']
    for f,h in q['files'].items():
        assert sha(Path(f))==h
    return q


def folder(seed,p,arm):
    return f'{seed}_{p}_{arm}'


@torch.inference_mode()
def generate(out):
    q=locked(out)
    _,measure,sources,words,widths,dll=delivery.paired_assets()
    assert [w.hex() for w in words]==read(base.FIT80/'report.json')['fit80_words']
    book={'raw':words[:256],'bpe':words}
    assert book['raw']==[bytes([j]) for j in range(256)] or list(book['raw'])==[bytes([j]) for j in range(256)]
    track=[]
    bad=[]
    for seed in SEEDS:
        roster=q['roster'][str(seed)]
        reach=ReachIndex(dll,widths,tuple(x['bpe_length'] for x in roster),3072)
        models={}
        for arm in ARMS:
            path=out/f'init-{seed}_{arm}.npz'
            meta=q['initials'][f'{seed}_{arm}']
            assert sha(path)==meta['sha']
            pkg=models[arm]=measure['Package'](arm,sources)
            with np.load(path) as z:
                pkg.network.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files},strict=True)
            pkg.move(CPU)
            assert base.digest_weights(pkg.network)==meta['full']
            (out/folder(seed,0,arm)).mkdir()
        for i,item in enumerate(roster):
            for arm in (ARMS if i%2==0 else ARMS[::-1]):
                guard()
                pkg=models[arm]
                n=3072 if arm=='raw' else item['bpe_length']
                path=out/folder(seed,0,arm)/f'{i:02d}.npz'
                row=dict(**item,i=i,arm=arm,failure=None,slots=n,init=q['initials'][f'{seed}_{arm}']['full'])
                states,times,work=[],[],[]
                def keep(layer,args):
                    assert args[0].shape==(1,n) and args[2].all()
                    times.append(args[1].item())
                    states.append(args[0].numpy().copy())
                def count(layer,args,result):
                    assert result.shape[-1]==args[0].shape[-1]==n and result.shape[0]==1
                    work.append(2*n*layer.weight.numel())
                hooks=[pkg.network.register_forward_pre_hook(keep)]
                hooks.extend(layer.register_forward_hook(count) for layer in pkg.network.modules() if isinstance(layer,torch.nn.Conv1d))
                try:
                    packet,timing=measure['request'](pkg,item,book[arm],reach if arm=='bpe' else None,CPU)
                    assert times==[k/16 for k in range(16)] and len(work)==48
                    assert sum(work)==base.footprint(arm,n)
                    assert packet['ids'].size==n
                    noise=base.noise(arm,item,n)
                    np.testing.assert_array_equal(noise,states[0],strict=True)
                    info=base.check_packet(arm,packet,book[arm],None)
                    archive(path,dict(**packet,inputs=np.concatenate(states),times=np.array(times),noise=noise))
                    row.update(timing=timing,info=info,nfe=16,flop=work,sha=sha(path),
                               rgb=digest(packet['rgb']),index_bytes=reach.allocation_bytes if arm=='bpe' else 0,
                               png=base.emit(path.parent,path.stem,packet['rgb'][0]))
                except (ValueError,AssertionError,RuntimeError) as e:
                    row['failure']=repr(e)
                    bad.append([seed,arm,i,row['failure']])
                finally:
                    for hook in hooks:hook.remove()
                save(path.with_suffix('.json'),row)
                track.append(row)
                print(seed,i,arm,row['failure'] or row['rgb'][:12],flush=True)
    save(out/'generated.json',dict(rows=track,failures=bad,expected=72,qualification=sha(out/'qualification.json'),dll=sha(Path(dll))))
    assert not bad and len(track)==72

FUN['generate']=generate

def original(record,arm,words):
    path=Path(record['path'])
    assert sha(path)==record['sha256']
    with np.load(path) as z:
        if 'native_ids' in z:
            ids,rgb=z['native_ids'],z['native_rgb']
        elif z['ids'].ndim==3:
            assert arm=='bpe'
            ids,rgb=z['ids'][0,0],z['rgb'][0,0]
            meta=json.loads(z['meta'].item())
            assert meta['identity']['endpoint_seeds'][0]==record['constraint_seed']
            assert meta['identity']['flow_seed']==record['flow_seed']
            np.testing.assert_array_equal(z['initial'],base.noise(arm,record,len(ids))[0])
        else:
            ids,rgb=z['ids'],z['rgb']
        if 'free' in z:
            if arm=='raw':
                np.testing.assert_array_equal(z['free'],ids)
            assert sum(len(words[x]) for x in z['free'])==record.get('free_bytes',3072)
    assert record.get('rgb_sha256',digest(rgb))==digest(rgb)
    return ids,rgb


@torch.inference_mode()
def collect(out):
    q=locked(out)
    gen=read(out/'generated.json')
    assert not gen['failures'] and gen['qualification']==sha(out/'qualification.json')
    zeros={(x['training_seed'],x['arm'],x['i']):x for x in gen['rows']}
    assert len(zeros)==72
    words=[bytes.fromhex(w) for w in read(base.FIT80/'report.json')['fit80_words']]
    assert sha(FIVE/'pixels.npz')==read(FIVE/'panel.json')['pixels']
    with np.load(FIVE/'pixels.npz') as ref:
        reference=ref['reference']
    assert [digest(x) for x in reference]==q['refs']
    data={'reference':reference}
    ledger=[]
    identified=[]
    for seed in SEEDS:
        for p in [0,38]+([40] if seed!=291205 else []):
            for arm in ARMS:
                key=folder(seed,p,arm)
                guard()
                train=q['training'].get(key)
                if p:assert sha(Path(train['path']))==train['sha256']
                gallery=[]
                costs=[]
                for i,item in enumerate(q['roster'][str(seed)]):
                    row=zeros[seed,arm,i]
                    assert all(row[k]==v for k,v in item.items())
                    n=row['slots']
                    assert n==(3072 if arm=='raw' else item['bpe_length'])
                    src=out/key/f'{i:02d}.npz'
                    if p:
                        info=q['arms'][key][i]
                        ids,img=original(info,arm,words)
                        free=info.get('free_bytes',3072)
                        src=Path(info['path'])
                        assert info['checkpoint_sha256']==train['sha256']
                    else:
                        assert sha(src)==row['sha']
                        with np.load(src) as z:
                            ids,img=z['ids'],z['rgb'][0]
                            assert digest(img)==row['rgb']
                        free=row['info']['free_bytes']
                    assert ids.shape==(n,) and ids.dtype.kind in 'ui'
                    assert ids.min()>=0 and ids.max()<(256 if arm=='raw' else 1280)
                    x=np.frombuffer(b''.join(words[j] for j in ids),dtype=np.uint8)
                    assert x.size==3072
                    np.testing.assert_array_equal(discrete.pilot.pixels(x),img,strict=True)
                    assert img.shape==(32,32,3)
                    gallery.append(img)
                    layers=np.asarray(row['flop']).reshape(16,3).sum(0)
                    assert layers.sum()==base.footprint(arm,n) and row['nfe']==16
                    costs.append(layers)
                    identified.append(dict(key=key,i=i,**item,source=str(src),sha=sha(src),rgb=digest(img),
                        n=n,ids=digest(ids),free_bytes=free,flop=int(layers.sum()),failure=None))
                data[key]=np.stack(gallery)
                part=np.sum(costs,0)
                bill=0 if not p else train['total']
                ledger.append(dict(key=key,seed=seed,power=p,arm=arm,updates=train['steps'] if p else 0,
                    active=train['active'] if p else 0,paid=train['paid'] if p else 0,
                    train_body=sum(train['bill'][x] for x in ('input','body')) if p else 0,
                    train_head=train['bill']['head'] if p else 0,training=bill,
                    slots=sum(x['n'] for x in identified[-12:]),nfe=192,request_body=int(part[:2].sum()),
                    request_head=int(part[-1]),request_total=int(part.sum()),combined=int(part.sum())+bill,
                    free_invalid=sum(x['free_bytes']!=3072 for x in identified[-12:])))
    assert len(identified)==192
    gates=[]
    for seed in SEEDS:
        for p in ([38,40] if seed!=291205 else [38]):
            rows=[row for row in ledger if row['power']==p and row['seed']==seed]
            assert len(rows)==2
            for category in ('training','combined'):
                amounts=[row[category] for row in rows]
                errors=[(v/2**p-1)*100 for v in amounts]
                gates.append(dict(seed=seed,power=p,category=category,raw_pct=errors[0],bpe_pct=errors[1],
                    span_pct=abs(errors[0]-errors[1]),matched=in_budget(amounts,2**p)))
                print(gates[-1],flush=True)
    for key,panel in data.items():
        if key=='reference':continue
        if '_0_' not in key:(out/key).mkdir()
        for i,x in enumerate(panel):
            if '_0_' in key:
                with Image.open(out/key/f'{i:02d}.png') as im:
                    assert im.tobytes()==x.tobytes()
            else:
                base.emit(out/key,f'{i:02d}',x)
    archive(out/'pixels.npz',data)
    write_csv(out/'origins.csv',identified)
    write_csv(out/'budget.csv',ledger)
    write_csv(out/'gates.csv',gates)
    save(out/'panel.json',dict(pixels=sha(out/'pixels.npz'),origins=sha(out/'origins.csv'),budget=sha(out/'budget.csv'),
                              gates=gates,attempted=192,valid=192,prior=120,formal=False))

FUN['collect']=collect

@torch.inference_mode()
def score(out):
    q=locked(out)
    panel=read(out/'panel.json')
    assert sha(out/'pixels.npz')==panel['pixels'] and panel['valid']==panel['attempted']==192
    assert sha(NEAR/'distance.npz')==read(NEAR/'report.json')['distance_sha256']
    local=read(NEAR/'manifest.json')['feature_assets']
    assert all(sha(prior.ASSET/k)==v for k,v in local.items())
    gallery=read(FIVE/'scores.json')
    assert gallery['references']==q['refs'] and not gallery['formal']
    model,proc=metrics.meter.model_assets()
    features={}
    with np.load(out/'pixels.npz') as z:
        for k,stack in z.items():
            guard()
            if k!='reference':
                for i,x in enumerate(stack):
                    with Image.open(out/k/f'{i:02d}.png') as im:
                        assert im.mode=='RGB' and im.size==(32,32) and im.tobytes()==x.tobytes()
            features[k]=prior.features(stack,model,proc)
    ref=features['reference']
    assert ref.shape==(20,192)
    with np.load(FIVE/'features.npz') as f:
        np.testing.assert_array_equal(ref,f['reference'])
    old=Path('tmp/2026-12-07-cifar-bpe80-two-seed-budget/run')
    with np.load(NEAR/'distance.npz') as near,np.load(old/'features.npz') as hi:
        np.testing.assert_array_equal(ref,near['dev_feat'])
        np.testing.assert_array_equal(ref,hi['reference'])
        for seed in SEEDS:
            ids=[x['indices'] for x in read(SMALL/'manifest.json')['pairs'] if x['seed']==seed]
            for j,arm in enumerate(ARMS):
                np.testing.assert_array_equal(features[folder(seed,38,arm)],near['gen_feat'][np.array(ids)[:,j]])
                if seed!=291205:
                    np.testing.assert_array_equal(features[folder(seed,40,arm)],hi[f'seed{seed}'][3+j])
    scores={}
    radius=gallery['radius']
    for key,feat in features.items():
        if key=='reference':continue
        scores[key]=dict(mmd=float(metrics.mmd(feat,ref)),cover=metrics.meter.cover(feat,ref,radius))
        print(key,scores[key]['mmd'],scores[key]['cover']['covered'],flush=True)
    archive(out/'features.npz',features)
    save(out/'scores.json',dict(scores=scores,radius=radius,sha=sha(out/'features.npz'),old_features=sha(old/'features.npz'),
         low_features=sha(NEAR/'distance.npz'),assets=local,formal=False))

FUN['score']=score

def effects(out):
    q=locked(out)
    scores=read(out/'scores.json')
    assert sha(out/'features.npz')==scores['sha']
    with np.load(out/'features.npz') as z:
        data=dict(z)
    y=data.pop('reference')
    rng=np.random.default_rng(291203047)
    labels=np.array(read(FIVE/'panel.json')['labels'])
    np.testing.assert_array_equal(labels,np.repeat(np.arange(10),2))
    rw=metrics.frequencies(rng,labels,1999)
    wg={s:metrics.frequencies(rng,np.zeros(12,int),1999) for s in SEEDS}
    archive(out/'weights.npz',dict(reference=rw,**{str(k):w for k,w in wg.items()}))
    def within(k,w):
        n=k.shape[0]
        return ((w@k*w).sum(1)-w@np.diag(k))/(n*(n-1))
    ref=within(metrics.kernel(y,y),rw)
    groups={}
    for k,x in data.items():
        w=wg[int(k.split('_')[0])]
        score=scores['scores'][k]['mmd']
        estimates=within(metrics.kernel(x,x),w)+ref-2*(w@metrics.kernel(x,y)*rw).sum(1)/(len(x)*len(y))
        groups[k]=np.r_[score,estimates]
    contrasts={}
    estimates={}
    def record(key,v):
        point=float(v[0])
        bounds=interval(point,v[1:])
        contrasts[key]=dict(value=point,basic95=bounds)
        estimates[key]=v
        print(key,round(point,4),np.round(bounds,4),flush=True)
    by_seed=[]
    split=[]
    for s in SEEDS:
        for p in ([0,38,40] if s!=291205 else [0,38]):
            raw,bpe=[folder(s,p,k) for k in ARMS]
            d=groups[bpe]-groups[raw]
            record(f'D_{s}_{p}',d)
            row=dict(seed=s,power=p,n=12,raw=float(groups[raw][0]),bpe=float(groups[bpe][0]),
                     raw_cover=scores['scores'][raw]['cover']['covered'],bpe_cover=scores['scores'][bpe]['cover']['covered'],
                     D=d[0],D_lo=contrasts[f'D_{s}_{p}']['basic95'][0],D_hi=contrasts[f'D_{s}_{p}']['basic95'][1],
                     I='',I_lo='',I_hi='',raw_change='',bpe_change='')
            if p:
                for arm in ARMS:
                    key=f'change_{s}_{p}_{arm}'
                    record(key,groups[folder(s,p,arm)]-groups[folder(s,0,arm)])
                    row[arm+'_change']=contrasts[key]['value']
                inc=d-estimates[f'D_{s}_0']
                np.testing.assert_allclose(inc,estimates[f'change_{s}_{p}_bpe']-estimates[f'change_{s}_{p}_raw'],atol=1e-12)
                record(f'I_{s}_{p}',inc)
                lo,hi=contrasts[f'I_{s}_{p}']['basic95']
                row.update(I=inc[0],I_lo=lo,I_hi=hi)
                for i,name in enumerate(('existing_bpe','new_pairs')):
                    idx=slice(i*6,(i+1)*6)
                    def gap(power):
                        a,b=[data[folder(s,power,k)][idx] for k in ARMS]
                        return float(metrics.mmd(b,y)-metrics.mmd(a,y))
                    split.append(dict(seed=s,power=p,source=name,n=6,D0=gap(0),Dp=gap(p),I=gap(p)-gap(0)))
                if p==40:
                    record(f'T_{s}',inc-estimates[f'I_{s}_38'])
            by_seed.append(row)
    gates={}
    for p,subset in [(38,SEEDS),(40,SEEDS[:2])]:
        matrix=np.stack([estimates[f'I_{s}_{p}'] for s in subset])
        for key,arr in [('I',matrix),('D',np.stack([estimates[f'D_{s}_{p}'] for s in subset])),
                        ('D0',np.stack([estimates[f'D_{s}_0'] for s in subset]))]:
            record(f'{key}_mean_{p}',arr.mean(0))
        lo,hi=contrasts[f'I_mean_{p}']['basic95']
        gates[p]=dict(training_seeds=list(subset),negative=int((matrix[:,0]<0).sum()),
                      leave_train_seed_out={s:float(np.delete(matrix[:,0],j).mean()) for j,s in enumerate(subset)},
                      consistent_improvement=bool(max(matrix[:,0])<0 and hi<0),
                      consistent_regression=bool(min(matrix[:,0])>0 and lo>0))
    record('T_mean',np.mean([estimates[f'T_{s}'] for s in SEEDS[:2]],axis=0))
    older=read(FIVE/'effects.json')['contrasts']
    # Same seed, disjoint identities. Reuse its existing estimates rather than reweighting the primary panels.
    other={k:v for k,v in older.items() if '_bpe_raw_' in k}
    assert read(FIVE/'init.json')['routes']['raw']['full']==q['initials']['291203_raw']['full']
    assert read(FIVE/'init.json')['routes']['bpe']['full']==q['initials']['291203_bpe']['full']
    write_csv(out/'paired.csv',by_seed)
    write_csv(out/'cohorts.csv',split)
    archive(out/'draws.npz',{k:v[1:] for k,v in estimates.items()})
    save(out/'effects.json',dict(contrasts=contrasts,gates=gates,previous_separate=other,draws=sha(out/'draws.npz'),
        weights=sha(out/'weights.npz'),primary='I_mean_38',formal=False))
    print(gates)

FUN['effects']=effects

def component_variance(pairs):
    """Exact resampling variance for the empirical design, with shared stratified reference."""
    refs=[]
    var_g=var_x=0.
    for k,c in pairs:
        n,m=c.shape
        v=c.mean(1)
        h=k-v[:,None]-v[None,:]
        a=h.mean(0)-h.mean()
        deg=h-h.mean()-a[:,None]-a[None,:]
        var_g+=4*np.mean(a*a)/n+2*np.mean(deg*deg)/(n*(n-1))
        by=c.reshape(n,m//2,2)
        refs.append(by.mean(0))
        residual=by-by.mean(0,keepdims=True)
        residual=residual-residual.mean(2,keepdims=True)
        var_x+=4*np.mean(residual**2)/(m*n)
    ref=np.mean(refs,axis=0)
    var_r=4*np.mean((ref-ref.mean(1,keepdims=True))**2)/m
    return np.array([var_g/len(pairs)**2,var_r,var_x/len(pairs)**2])


def tiny_check():
    from itertools import product
    k=np.array([[3,1,0],[1,2,7],[0,7,4]],float)
    c=np.array([[3,7,5,2],[1,1,4,6],[3,4,5,8]],float)
    ix=list(product(range(3),repeat=3))
    iy=list(product(range(2),range(2),range(2,4),range(2,4)))
    def grid(a,b):
        return np.array([[sum(a[i,j] for l,i in enumerate(x) for t,j in enumerate(x) if l!=t)/6
                           -2*b[np.ix_(x,y)].mean() for y in iy] for x in ix])
    test=(grid(k,c)[:,None,:]+grid(k*.2,-c*.5)[None,:,:])/2
    v=component_variance([(k,c),(k*.2,-c*.5)])
    np.testing.assert_allclose([test.mean(2).var(),test.mean((0,1)).var(),test.var()],
                               [v[0],v[1],v.sum()],atol=1e-12)
    return dict(combinations=test.size,exact=float(test.var()),formula=v.sum().item())


def precision(out):
    scope=out.parent/'precision-scope.md'
    tiny=tiny_check()
    with np.load(out/'features.npz') as z,np.load(out/'weights.npz') as w,np.load(out/'draws.npz') as old:
        data,weights,draws=dict(z),dict(w),dict(old)
    y=data.pop('reference')
    table=read(out/'effects.json')['contrasts']
    r=weights['reference']
    counts=np.indices([3]*10).reshape(10,-1).T
    probs=np.prod(np.array([.25,.5,.25])[counts],axis=1)
    assert len(probs)==59049 and probs.sum()==1
    cases={}
    all_stats=[]
    for p,ss in [(38,SEEDS),(40,SEEDS[:2])]:
        for seeds in [(s,) for s in ss]+[ss]:
            tag=str(seeds[0]) if len(seeds)==1 else 'mean'
            label=f'I_{tag}_{p}'
            point=table[label]['value']
            pairs=[]
            for s in seeds:
                def terms(power):
                    a,b=[data[folder(s,power,arm)] for arm in ARMS]
                    return metrics.kernel(b,b)-metrics.kernel(a,a),metrics.kernel(b,y)-metrics.kernel(a,y)
                k,c=terms(p)
                k0,c0=terms(0)
                pairs.append((k-k0,c-c0))
            sd=component_variance(pairs)
            across=np.mean([c.mean(0) for k,c in pairs],axis=0)
            diffs=(across[::2]-across[1::2])*(-2/20)
            enumeration=point+(counts-1)@diffs
            np.testing.assert_allclose([probs@enumeration,probs@((enumeration-point)**2)],
                                       [point,sd[1]],atol=1e-12)
            def reweight(gallery,ids):
                return np.mean([metrics.sampled_effect(k,c,weights[str(s)] if ids else np.ones_like(weights[str(s)]),
                                                r if gallery else np.ones_like(r)) for s,(k,c) in zip(seeds,pairs)],axis=0)
            both=reweight(True,True)
            partial_g=reweight(False,True)
            partial_r=reweight(True,False)
            np.testing.assert_allclose(both,draws[label],atol=1e-12)
            np.testing.assert_allclose(reweight(False,False),point,atol=1e-12)
            d0,dp=[np.mean([draws[f'D_{s}_{stage}'] for s in seeds],axis=0) for stage in (0,p)]
            np.testing.assert_allclose(both,dp-d0,atol=1e-12)
            covariance=np.cov(d0,dp,ddof=1)
            np.testing.assert_allclose(both.var(ddof=1),np.trace(covariance)-2*covariance[0,1],atol=1e-12)
            sd_g,sd_r,sd_mix=np.sqrt(sd)
            fields=dict(contrast=label,point=point,exact_sd=float(np.sqrt(sd.sum())),sd_identity=sd_g,sd_reference=sd_r,
                        sd_mixed=sd_mix,identity_var_pct=float(sd[0]*100/sd.sum()),
                        ref_min=enumeration.min(),ref_max=enumeration.max(),
                        paired_sd=both.std(ddof=1),identity_mc=partial_g.std(ddof=1),reference_mc=partial_r.std(ddof=1),
                        cov_D0_Dp=covariance[0,1],wrong_unpaired_sd=np.sqrt(np.trace(covariance)))
            all_stats.append(fields)
            cases[label]=enumeration
            print(label,'sd',np.round(np.sqrt(sd),4),'all',round(np.sqrt(sd.sum()),4),'ref range',np.round([enumeration.min(),enumeration.max()],4))
    write_csv(out/'precision.csv',all_stats)
    archive(out/'reference_grid.npz',dict(counts=counts,probabilities=probs,**cases))
    save(out/'precision.json',dict(scope=sha(scope),tiny=tiny,table=sha(out/'precision.csv'),grid=sha(out/'reference_grid.npz')))


FUN['precision']=precision

def review(out):
    from base64 import b64encode
    q=locked(out)
    stats=read(out/'effects.json')['contrasts']
    scores=read(out/'scores.json')['scores']
    with np.load(out/'pixels.npz') as pixels:
        photos={}
        for key,v in scores.items():
            images=[]
            for i in range(12):
                path=out/key/f'{i:02d}.png'
                with Image.open(path) as im:
                    np.testing.assert_array_equal(np.array(im),pixels[key][i],strict=True)
                images.append(b64encode(path.read_bytes()).decode())
            photos[key]=dict(score=v['mmd'],cover=v['cover']['covered'],png=images)
    def xpos(v):
        return 175+70*(4+v)
    chart=['<svg role="img" aria-label="分种子训练增量和配对区间" viewBox="0 0 970 340">']
    for x in [-4,-3,-2,-1,0,1,2,3,4]:
        linecolor='#516375' if x==0 else '#dae3ec'
        chart.append(f'<path d="M{xpos(x)} 36 v278" stroke="{linecolor}"/><text x="{xpos(x)}" y="334" text-anchor="middle">{x}</text>')
    chart.append('<text x="165" y="22">← BPE 相对改善</text><text x="725" y="22" text-anchor="end">原字节相对改善 →</text>')
    for idx,(label,key) in enumerate([(str(s),f'I_{s}_38') for s in SEEDS]+[('三枚等权','I_mean_38')]+
                                      [(str(s),f'I_{s}_40') for s in SEEDS[:2]]+[('两枚等权','I_mean_40')]):
        row=stats[key]
        y=56+idx*37+int(idx>=4)*18
        tier='2³⁸' if idx<4 else '2⁴⁰'
        lo,hi=row['basic95']
        x=row['value']
        color='#006a68' if idx<4 else '#994316'
        if 'mean' in key:
            chart.append(f'<rect x="0" y="{y-16}" width="967" height="32" fill="{color}" opacity="0.08"/>')
        chart.append(f'<text x="8" y="{y+5}">{tier}　{label}</text><path stroke="{color}" stroke-width="3" d="M{xpos(lo)} {y} H{xpos(hi)}"/><circle fill="{color}" cx="{xpos(x)}" cy="{y}" r="6"/><text x="750" y="{y+5}">{x:+.3f} [{lo:+.3f}, {hi:+.3f}]</text>')
    chart.append('</svg>')
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三枚种子的像素分词对照</title>
<style>body{max-width:995px;margin:auto;padding:16px;color:#192d42;font:16px/1.6 system-ui;background:#f7f9fc}
h1{font-size:26px}h2{font-size:20px}section{overflow:auto}svg{display:block;width:100%;min-width:760px;font-size:15px;fill:#192d42}
svg,table{background:white;font-variant-numeric:tabular-nums}header{background:#e3eeee;padding:10px}
select,button{font:inherit;background:white;border:1px solid #87a0ad;border-radius:5px;padding:4px 8px;margin:3px}
table{width:100%;border-collapse:collapse}td,th{text-align:center;padding:6px;border-bottom:1px solid #cedbe4;white-space:nowrap}
img{vertical-align:middle;image-rendering:pixelated}small{color:#475c73}</style>
<h1>起点已经有分差，训练后变了多少？</h1>
<p>低档三枚训练种子的终点都由 BPE 领先，扣除起点后只剩两枚相对改善。高档两个种子方向相反。</p>
<section>"""+''.join(chart)+"""</section>
<small>训练增量 = 训练后（BPE − 原字节）减零更新（BPE − 原字节）。横线为同身份和共享参考配对的 95% 区间。等权结果只覆盖列出的初始化。计入 12 图交付后，低档 BPE 超预算。</small>
<h2>核对同身份原图</h2>
<header>训练种子 <select id="seed"><option>291203</option><option>291204</option><option>291205</option></select>
<button id="back">上一对</button><select id="pick"></select><button id="next">下一对</button>
<div id="identity"></div></header>
<section><table><thead><tr><th>路线</th><th>零更新</th><th>2³⁸</th><th>2⁴⁰</th></tr></thead><tbody id="rows"></tbody></table></section>
<p>每格图片下为该组全部 12 图的 MMD² 和命中参考数。不同训练种子的同序号使用不同随机身份。每张 32×32 RGB8 按最近邻放大。仅供已见开发评估。</p><script>
const samples="""+json.dumps(photos)+""", roster="""+json.dumps(q['roster'])+""";
const $=k=>document.getElementById(k), pick=$('pick');
for(let i=0;i<12;i++)pick.add(new Option((i<6?'已有 ':'新增 ')+String(i%6+1),i));
function show(i){
 i=(i+12)%12;pick.selectedIndex=i;const seed=$('seed').value, id=roster[seed][i];
 $('identity').textContent=id.identity+'　BPE 词槽 '+id.bpe_length;
 let html='';
 for(const arm of ['raw','bpe']){
  html+='<tr><th>'+(arm==='raw'?'原字节':'BPE-80')+'</th>';
  for(const p of [0,38,40]){
   const key=seed+'_'+p+'_'+arm, cell=samples[key];
   if(!cell){html+='<td>无同档原件</td>';continue}
   html+='<td><img alt="'+key+'" src="data:image/png;base64,'+cell.png[i]+'" width="128" height="128"><br>'+cell.score.toFixed(3)+' · '+cell.cover+'/20</td>';
  }
  html+='</tr>';
 }
 $('rows').innerHTML=html;
}
$('back').onclick=()=>show(pick.selectedIndex-1);$('next').onclick=()=>show(pick.selectedIndex+1);
$('seed').onchange=pick.onchange=()=>show(pick.selectedIndex);
show(0)</script></html>"""
    with (out/'review.html').open('x',encoding='utf8') as stream:
        stream.write(page)
    print(len(photos)*12,sha(out/'review.html'))

FUN['review']=review

@torch.inference_mode()
def binding_tests(out):
    """Negative controls on saved first inputs. No new endpoints, no updates."""
    q=locked(out)
    rows=[]
    for arm in ARMS:
        for s in SEEDS:
            k=f'{s}_{arm}'
            record=q['initials'][k]
            batch=out/f'first-{s}-{arm}.npz'
            assert sha(batch)==record['first']['file']
            with np.load(batch) as inputs:
                x,t,noisy=(torch.from_numpy(inputs[key]) for key in ('x','t','state'))
            def probe(model,state,clock,source,tag):
                guard()
                output=model(state,clock,x!=-100)
                error=abs(torch.nn.functional.cross_entropy(output,x).item()-record['first']['original'])
                accepted=error<=1e-5
                overlay=discrete.overlay(model)==record['shared']
                rows.append(dict(seed=s,arm=arm,init_seed=source,test=tag,shared=overlay,
                                 loss_abs_error=error,loss_ok=accepted,full_logits=digest(output.numpy())==record['first']['hashes']['logits']))
                return accepted
            for candidate in SEEDS:
                model=get_model(candidate,arm)
                assert probe(model,noisy,t,candidate,'same_state')==(candidate==s)
                if candidate!=s:continue
                g=torch.Generator().manual_seed(s+1)
                t_cpu=torch.rand(2,generator=g)
                noisy_cpu=discrete.pilot.transition(x,t_cpu,model.head.out_channels,g)
                assert not probe(model,noisy_cpu,t_cpu,s,'same_seed_cpu_rng')
                if arm=='raw':
                    torch.manual_seed(s)
                    assert not probe(discrete.pilot.Endpoint(256).eval(),noisy,t,s,'native_small_embedding')
    write_csv(out/'binding_tests.csv',rows)
    print(len(rows),'tests, matched',sum(row['loss_ok'] for row in rows),
          'min wrong error',min(row['loss_abs_error'] for row in rows if not row['loss_ok']))

FUN['binding_tests']=binding_tests
if __name__=='__main__':main()
