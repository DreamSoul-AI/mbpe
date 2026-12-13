"""Five frozen CIFAR-10 development pathways, before the first generator update."""
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import csv
import hashlib
import inspect
import json
import platform
import numpy as np
import torch
from PIL import Image

import cifar10_continuous_fm as continuous
import cifar10_discrete_fm_budget as discrete
import cifar10_fm_bpe212_delivery as delivery
import cifar10_fm_common_vae as common
import cifar10_fm_five_exclusive40 as high
import cifar10_fm_latent_shuffle as shuffle
import cifar10_fm_hilbert_rgb as metrics
from cifar10_fm_common_vae import guard,archive,setup,digest,read,save,sha,prior
from cifar10_fm_first_budget_support import decode_native,in_budget
from cifar10_fm_five_exclusive38 import FIVE,CODECS,codec_model,vq
from cifar10_fm_five_budget_quality import QUALITY_NAMES,ARMS,SEED,ATTRIBUTION,BPE_RUNS,BENCH,RAW_HIGH,FIT80
from cifar10_fm_cost_ledger import cost
from cifar10_tile_init import interval
from cifar10_fm_reach_index import ReachIndex

CPU=torch.device('cpu')
RAW=Path('tmp/2026-12-01-cifar-fm-38/dense')
PREV=prior.FIVE_ROUTES
VOCAB=Path('tmp/2026-12-08-cifar-vocab-coverage/run')
SOURCES=dict(raw=Path('tmp/2026-12-01-cifar-fm-budget/verified'),bpe=common.PAID,
             pixel=Path('tmp/2026-12-01-cifar-cont-flow/cpu-verified'),
             vae=Path('tmp/2026-12-01-cifar-vae-flow/cpu'),vq=Path('tmp/2026-12-01-cifar-vq-flow/matched-verified'))
SUPPLEMENT=Path('tmp/2026-12-12-cifar-latent-shuffle/run-r01')
DISCRETE={'raw':(1280,256),'bpe':(1280,1280),'vq':(128,128)}
FUN={}

def write_csv(path,records):
    with path.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def initial(arm):
    torch.manual_seed(SEED)
    if arm not in DISCRETE:
        return continuous.Velocity()
    count,classes=DISCRETE[arm]
    model=discrete.pilot.Endpoint(count)
    if classes!=count:
        layer=torch.nn.Conv1d(discrete.pilot.WIDTH,classes,1)
        layer.load_state_dict({k:v[:classes] for k,v in model.head.state_dict().items()})
        model.head=layer
    return model


def intercept(arm):
    # Stop at the constructor of AdamW. Neither optimizer construction nor a forward occurs.
    captured=[]
    class StopBeforeOptimizer(Exception):
        pass
    def blocked(params,*args,**kwargs):
        captured.extend(x.detach().clone() for x in params)
        raise StopBeforeOptimizer()
    with patch.object(torch.optim,'AdamW',blocked):
        try:
            if arm in DISCRETE:
                discrete.train(None,*DISCRETE[arm],CPU,2**38)
            else:
                continuous.train(None,CPU,2**38)
        except StopBeforeOptimizer:
            assert captured
            return captured
        raise RuntimeError('optimizer interception missed')


def first_batch(arm,model,fit,words):
    root=SOURCES[arm]
    if arm=='bpe':
        s=delivery.load(root,212)
        assert s['binding']['fit_sha256']==fit and s['state']['initial']==discrete.overlay(model)
        record=s['state']['trace'][0]
    else:
        proto=read(root/'protocol.json')
        assert proto['device']=='cpu' and proto['seed']==SEED
        assert (proto['identity'] if arm=='raw' else proto)['fit']==fit
        report=read(root/'report.json')
        if arm=='raw':
            record=report['raw']['updates'][0]
        elif arm=='vq':
            assert report['codec_sha256']==sha(CODECS['vq'])
            record=report['train'][0]
        else:
            record=report['trace'][0]
    idx=next(discrete.groups(80))
    assert idx.tolist()==record.get('rows',record.get('fit_indices'))==[23,20]
    g=torch.Generator(device='cpu').manual_seed(SEED+1)
    t=torch.rand(2,generator=g)
    src=VOCAB/'streams.npz'
    assert sha(src)==read(VOCAB/'protocol.json')['streams_sha256']
    with np.load(src) as z:
        raw=z['raw'][idx]
        assert [digest(discrete.pilot.pixels(row)) for row in raw]==[fit[i] for i in idx]
        ids=np.split(z['full80_ids'],np.cumsum(z['full80_lengths'])[:-1])
    if arm in DISCRETE:
        if arm=='raw':
            rows=raw
        elif arm=='vq':
            src=root/'endpoint.npz'
            with np.load(src) as z:
                rows=z['fit_codes'][idx].reshape(2,64)
        else:
            rows=[ids[i] for i in idx]
            for j,v in enumerate(rows):
                np.testing.assert_array_equal(discrete.pilot.pixel_rows(words,v),raw[j])
        assert list(map(len,rows))==record['active_lengths']
        target=torch.full((2,max(map(len,rows))),-100)
        for j,x in enumerate(rows):
            target[j,:len(x)]=torch.as_tensor(x,dtype=torch.long)
        state=discrete.pilot.transition(target,t,DISCRETE[arm][1],g)
        score=model(state,t,target!=-100)
        loss=torch.nn.functional.cross_entropy(score,target)
    else:
        if arm=='pixel':
            batch=torch.from_numpy(raw).float()/127.5-1
        else:
            assert proto['codec_sha256']==sha(CODECS[arm])
            src=root/'fit-normalized.npy'
            batch=torch.from_numpy(np.load(src)[idx])
        state,target=continuous.bridge(torch.randn(batch.shape,generator=g),batch,t)
        score=model(state,t)
        loss=torch.nn.functional.mse_loss(score,target)
    diff=abs(loss.item()-record['loss'])
    print(arm,'first CPU forward',loss.item(),record['loss'],diff,flush=True)
    assert diff<=1e-5
    return dict(indices=idx.tolist(),time=t.tolist(),source=str(src),sha256=sha(src),input=digest(state.numpy()),
                label=digest(target.numpy()),prediction=digest(score.numpy()),loss=loss.item(),saved=record['loss'],
                abs_error=diff,origin=str(root),record=record)


def digest_weights(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode('ascii')+b'\0')
        h.update(v.numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def qualify(out):
    guard()
    manifest,measure,packages,words,widths,dll=delivery.paired_assets()
    assert SEED==continuous.SEED==discrete.SEED==291203 and vq.codec.CODES==128
    lo,hi=[read(PREV[p]/'preflight.json') for p in [38,40]]
    fit,refs=[lo['roles'][k] for k in ['fit','seen_diagnostic']]
    assert hi['roles']==lo['roles'] and len(set(fit+refs))==100 and len(fit)==80
    assert manifest['ref_keys']==refs and hi['identities']==manifest['identities']
    assert lo['codecs']==hi['codec'] and not hi['formal_data']
    assert len(words)==1280 and [w.hex() for w in words]==read(FIT80/'report.json')['fit80_words']
    assert read(RAW/'protocol.json')['identity']['fit']==fit
    assert len(read(RAW/'protocol.json')['words_hex'])==1280
    assert read(RAW/'protocol.json')['seed']==SEED
    assert all(read(BPE_RUNS[p]/'protocol.json')['training_seed']==SEED and
               read(BPE_RUNS[p]/'protocol.json')['fit_sha256']==fit for p in (38,40))
    assert [k['identity'] for k in manifest['identities']]==[f'mbpe-dev-budget24-v1-291203-{i:02d}' for i in range(12)]
    files=[out.parent/'protocol.md',FIVE/'measure.py',FIVE/'cpu/frozen.json',ATTRIBUTION/'manifest.json',
           PREV[38]/'preflight.json',PREV[40]/'preflight.json',RAW/'protocol.json',RAW/'report.json',
           Path(dll),FIT80/'fit80-bpe.json',CODECS['vae'].parent/'codec-endpoint.npz',*CODECS.values()]
    for mod in (continuous,discrete,discrete.pilot,common,delivery,prior,vq):
        files.append(Path(mod.__file__))
    routes={}
    for arm in ARMS:
        name=QUALITY_NAMES[arm]
        model=initial(arm)
        recovered=intercept(arm)
        for x,y in zip(model.parameters(),recovered,strict=True):
            assert torch.equal(x,y)
        pkg=measure['Package'](name,packages)
        pkg.move(CPU)
        if arm in ('raw','bpe'):
            old=packages['discrete']['raw' if arm=='raw' else 'bpe_reference']
            original=Path(old['path'])
            assert sha(original)==old['sha256']
        else:
            old=packages['packages'][name]
            original=Path(old['root'])/'flow.pt'
            assert sha(original)==old['flow_sha256']
            proto=read(original.parent/'protocol.json')
            assert proto['fit']==fit and proto['seed']==SEED
            if arm in CODECS:
                assert sha(CODECS[arm])==proto['codec_sha256']==lo['codecs'][arm]['codec_sha256']
        assert all(x.shape==y.shape for x,y in zip(model.parameters(),pkg.network.parameters(),strict=True))
        assert digest_weights(model)!=digest_weights(pkg.network)
        files.extend([original,original.parent/'protocol.json'])
        root=SOURCES[arm]
        files.extend([root/x for x in (['state-212.pt','train-212.json'] if arm=='bpe' else ['protocol.json','report.json'])])
        fingerprint=discrete.overlay(model) if arm in DISCRETE else None
        if arm=='raw':
            assert fingerprint==read(RAW/'report.json')['raw']['shared_initial_sha256']==read(RAW_HIGH/'report.json')['raw']['40']['initial_sha256']
        if arm=='bpe':
            assert all(fingerprint==read(BPE_RUNS[p]/'report.json')['initial'] for p in (38,40))
        if arm=='vq':
            assert fingerprint==read(PREV[38]/arm/'train.json')['initial_sha256']==read(root/'report.json')['initial_sha256']
        first=first_batch(arm,model,fit,words)
        state={k:v.numpy() for k,v in model.state_dict().items()}
        file=out/f'init-{arm}.npz'
        archive(file,state)
        routes[arm]=dict(full=digest_weights(model),overlay=fingerprint,archived_snapshot=False,
            intercepted=True,first=first,params=sum(x.size for x in state.values()),file=sha(file),
            tensor_sha256={k:digest(v) for k,v in state.items()},shapes={k:list(v.shape) for k,v in state.items()})
    assert routes['pixel']['full']==routes['vae']['full']
    save(out/'init.json',dict(routes=routes,seed=SEED,roster=manifest['identities'],fit=fit,reference=refs,
         files={str(f):sha(f) for f in files},cpu=platform.platform(),torch=str(torch.__version__),
         python=platform.python_version(),numpy=np.__version__,formal=False))
    print('Frontier locked',[(k,v['full']) for k,v in routes.items()])


FUN.update(qualify=qualify)

def main():
    out,stage=setup()
    guard()
    FUN[stage](out)



def locked(out):
    lock=read(out/'init.json')
    for name,expected in lock['files'].items():
        assert sha(Path(name))==expected,name
    return lock


def noise(arm,item,n):
    g=torch.Generator(device='cpu').manual_seed(item['flow_seed'])
    if arm in DISCRETE:
        return torch.randint(DISCRETE[arm][1],(1,n),generator=g).numpy()
    return torch.randn((1,n),generator=g).numpy()


def footprint(arm,n):
    return 16*sum(x['forward'] for x in cost(arm,n)[1].values())//2


def check_packet(arm,packet,book,module):
    rgb=packet['rgb']
    assert rgb.dtype==np.uint8 and rgb.shape==(1,32,32,3)
    detail={}
    if arm in ('vae','vq'):
        latent=packet['codes' if arm=='vq' else 'normalized']
        assert np.isfinite(latent).all()
        if arm=='vq':
            assert latent.size==64 and latent.min()>=0 and latent.max()<128
        else:
            assert latent.size==1024
        detail=decode_native(arm,latent,rgb,module)
    else:
        if arm=='pixel':
            values=packet['scan_bytes'].ravel()
        else:
            ids=packet['ids'].ravel()
            assert ids.min()>=0 and ids.max()<len(book)
            values=np.frombuffer(b''.join(book[t] for t in ids),np.uint8)
            detail['free_bytes']=sum(len(book[t]) for t in packet['free'].ravel())
            detail['changed_tokens']=int((ids!=packet['free'].ravel()).sum())
        assert values.size==3072 and values.dtype==np.uint8
        np.testing.assert_array_equal(values.reshape(16,16,2,2,3).transpose(0,2,1,3,4).reshape(32,32,3),rgb[0])
    return detail


def emit(out,stem,img):
    assert img.shape==(32,32,3) and img.dtype==np.uint8
    dest=out/(stem+'.png')
    with dest.open('xb') as f:
        Image.fromarray(img).save(f,format='PNG')
    with Image.open(dest) as im:
        assert im.size==(32,32) and im.mode=='RGB' and im.tobytes()==img.tobytes()
    return sha(dest)


@torch.inference_mode()
def generate(out):
    lock=locked(out)
    manifest,measure,sources,words,widths,dll=delivery.paired_assets()
    ids=lock['roster']
    assert manifest['identities']==ids
    start=perf_counter()
    index=ReachIndex(dll,widths,tuple(x['bpe_length'] for x in ids),3072)
    setup_s=perf_counter()-start
    models,meta,log={},{},[]
    for arm in ARMS:
        guard()
        pkg=models[arm]=measure['Package'](QUALITY_NAMES[arm],sources)
        init=out/f'init-{arm}.npz'
        assert sha(init)==lock['routes'][arm]['file']
        with np.load(init) as z:
            pkg.network.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files},strict=True)
        pkg.move(CPU)
        assert digest_weights(pkg.network)==lock['routes'][arm]['full']
        if arm in CODECS:
            assert digest_weights(pkg.codec)==digest_weights(codec_model(arm))
        meta[arm]=pkg.parameter_bytes()
        (out/arm).mkdir()
    base=[bytes([j]) for j in range(256)]
    failed=[]
    for i,item in enumerate(ids):
        for arm in ARMS[i%5:]+ARMS[:i%5]:
            guard()
            pkg=models[arm]
            n=dict(raw=3072,bpe=item['bpe_length'],pixel=3072,vae=1024,vq=64)[arm]
            states,times,ops=[],[],[]
            def record(layer,args):
                states.append(args[0].numpy().copy())
                times.append(float(args[1].item()))
                assert args[0].shape==(1,n)
                if arm in DISCRETE:
                    assert args[2].all()
            def matrix(layer,args,value):
                assert torch.isfinite(value).all()
                dims=args[0].shape if isinstance(layer,torch.nn.ConvTranspose2d) else value.shape
                flops=2*int(np.prod([dims[0],*dims[2:]]))*layer.weight.numel()
                ops.append(dict(type=type(layer).__name__,input=list(args[0].shape),output=list(value.shape),flop=flops))
            hooks=[pkg.network.register_forward_pre_hook(record)]
            hooks.extend(x.register_forward_hook(matrix) for x in pkg.network.modules() if isinstance(x,torch.nn.Conv1d))
            if pkg.codec is not None:
                hooks.extend(x.register_forward_hook(matrix) for x in pkg.codec.decoder.modules()
                             if isinstance(x,(torch.nn.Conv2d,torch.nn.ConvTranspose2d)))
            book=base if arm=='raw' else words if arm=='bpe' else None
            path=out/arm/f'{i:02d}.npz'
            row=dict(**item,i=i,arm=arm,n=n,failure=None)
            try:
                packet,timing=measure['request'](pkg,item,book,index if arm=='bpe' else None,CPU)
                row.update(timing=timing)
            except (ValueError,RuntimeError,AssertionError) as e:
                row['failure']=repr(e)
            finally:
                for h in hooks:h.remove()
            if row['failure'] is None:
                try:
                    assert times==[k/16 for k in range(16)] and len(ops)==48+3*(arm in CODECS)
                    trajectory=np.concatenate(states,axis=0)
                    z=noise(arm,item,n)
                    np.testing.assert_array_equal(trajectory[:1],z,strict=True)
                    info=check_packet(arm,packet,book,pkg.codec)
                    assert sum(m['flop'] for m in ops[:48])==footprint(arm,n)
                    assert sum(m['flop'] for m in ops[48:])==info.get('flop',0)
                    if arm in ('raw','bpe'):
                        assert len(packet['ids'].ravel())==n
                    values=dict(**packet,inputs=trajectory,times=np.array(times),noise=z)
                    archive(path,values)
                    row.update(ops=ops,forward=footprint(arm,n),decoder=info.get('flop',0),check=info,nfe=len(times),
                        sha256=sha(path),rgb=digest(packet['rgb']),noise=digest(z),inputs=digest(trajectory),
                        png=emit(path.parent,path.stem,packet['rgb'][0]))
                except (ValueError,RuntimeError,AssertionError) as e:
                    row['failure']=repr(e)
            if row['failure'] is not None:
                failed.append([arm,i,row['failure']])
            log.append(row)
            save(path.with_suffix('.json'),row)
            print(arm,i,row['failure'] or row['rgb'][:10],len(times),flush=True)
        if failed and i==0 and len(failed)==5:break
    assert all(digest_weights(m.network)==lock['routes'][a]['full'] for a,m in models.items())
    save(out/'generated.json',dict(order=log,attempted=len(log),failed=failed,expected=60,models=meta,
        setup_s=setup_s,index_bytes=index.allocation_bytes,init=sha(out/'init.json'),formal=False))
    print('Failures',failed)
    assert len(log)==60 and not failed


FUN.update(generate=generate)

def source(arm,p):
    if arm=='raw':
        if p==38:
            row=read(RAW/'report.json')['raw']
            return RAW/'raw.pt',row['steps'],row['training_flop']
        row=read(RAW_HIGH/'report.json')['raw']['40']
        return RAW_HIGH/'raw-40.pt',row['steps'],row['work']
    if arm=='bpe':
        row=read(BPE_RUNS[p]/'report.json')
        return BPE_RUNS[p]/f'bpe80-{p}.pt',row['steps'],row['work']
    if arm=='pixel':
        root=Path('tmp/2026-12-01-cifar-cont-flow-38/gpu') if p==38 else high.PIXEL
        row=read(root/'report.json')
        return root/'flow.pt',row['steps'],row['flop']
    root=PREV[p]/arm
    row=read(root/'train.json')
    assert sha(root/'flow.pt')==row['flow_sha256']
    return root/'flow.pt',row['steps'],row['generation_flop' if p==38 else 'generator_flop']


def origin(p,arm,i):
    if arm in CODECS or (arm=='pixel' and p==40):
        folder=PREV[p]/arm
        return folder/'endpoint.npz',i
    if p==38:
        row=read(ATTRIBUTION/'endpoints.json')['proofs'][QUALITY_NAMES[arm]][i]
    else:
        key='raw40' if arm=='raw' else 'bpe80-40'
        row=read(BENCH/f'gen-{key}.json')['rows'][i]
    return Path(row['path']),None


@torch.inference_mode()
def collect(out):
    lock=locked(out)
    gen=read(out/'generated.json')
    assert sha(out/'init.json')==gen['init'] and not gen['failed'] and gen['attempted']==60
    ids=lock['roster']
    meta=read(prior.GALLERY/'manifest.json')
    assert meta['ref_keys']==lock['reference'] and meta['fit']==lock['fit'] and not meta['formal_reference_or_output_read']
    assert sha(prior.GALLERY/'panel.npz')==read(prior.GALLERY/'report.json')['panel_sha256']
    with np.load(prior.GALLERY/'panel.npz') as z:
        y,labels=z['truth'],z['labels']
    assert [digest(row) for row in y]==lock['reference'] and labels.tolist()==np.repeat(np.arange(10),2).tolist()
    pixels={'reference':y}
    sources={}
    trained={}
    costs={}
    for p in (38,40):
        guard()
        trained[p],_=prior.collect(p,ids)
        pre=read(PREV[p]/'preflight.json')
        costs[p]=pre['exclusive_work' if p==38 else 'costs']
        assert in_budget(costs[p].values(),2**p)
        for f in ('quality.json','preflight.json','features.npz'):
            file=PREV[p]/f
            sources[str(file)]=sha(file)
    assert high.old_discrete(None,pre)==pre['upper_discrete_archives']
    assert read(BENCH/'manifest.json')['pairs']==ids
    assert not read(BENCH/'manifest.json')['formal_reference_or_output_read']
    setup=pre['codec']
    modules={arm:codec_model(arm) for arm in CODECS}
    direct=read(SUPPLEMENT/'decode.json')
    assert direct['roster']==ids and direct['reference_ids']==lock['reference'] and not direct['formal_data_read']
    assert sha(SUPPLEMENT/'panel.npz')==direct['panel_sha256']
    with np.load(SUPPLEMENT/'panel.npz') as z:
        np.testing.assert_array_equal(z['reference'],y)
        for arm in CODECS:
            value=z[arm+'__noise__rgb']
            latent=shuffle.original_noise(arm,ids)
            np.testing.assert_array_equal(latent,z[arm+'__noise__latent'])
            np.testing.assert_array_equal(shuffle.native_decode(arm,modules[arm],latent),value)
            pixels['noise_'+arm]=value
    sources[str(SUPPLEMENT/'panel.npz')]=direct['panel_sha256']
    base=[bytes([i]) for i in range(256)]
    words=[bytes.fromhex(w) for w in read(FIT80/'report.json')['fit80_words']]
    low=read(FIVE/'cpu/frozen.json')
    entries=[]
    ledger=[]
    saved={}
    by_id={(row['arm'],row['i']):row for row in gen['order']}
    for arm in ARMS:
        fixed=setup.get(arm,{})
        codec=fixed.get('exclusive_flop',0)
        for p in [0,38,40]:
            guard()
            if p:
                weight,steps,work=source(arm,p)
                assert work+codec==costs[p][arm]
                if arm not in CODECS:
                    if p==38:
                        expected=low['packages'][QUALITY_NAMES[arm]]['flow_sha256'] if arm=='pixel' else low['discrete'][
                            'raw' if arm=='raw' else 'bpe_reference']['sha256']
                    else:
                        expected=pre['parents'][str(weight)] if arm=='pixel' else pre['upper_discrete_archives'][arm]['checkpoint_sha256']
                    assert sha(weight)==expected
            else:
                steps=work=0
                weight=out/f'init-{arm}.npz'
            sources[str(weight)]=sha(weight)
            name=f'{p}_{arm}'
            imgs=[]
            infer=decode=free=slots=invalid=0
            for i,item in enumerate(ids):
                zero=by_id[arm,i]
                if p:
                    path,j=origin(p,arm,i)
                    with np.load(path) as packet:
                        selected={'rgb','ids','free','scan_bytes','normalized','codes'}&set(packet.files)
                        values={k:packet[k] if j is None else packet[k][j:j+1] for k in selected}
                    values['rgb']=values['rgb'].reshape(1,32,32,3)
                    np.testing.assert_array_equal(values['rgb'][0],trained[p][arm][i])
                else:
                    path=out/arm/f'{i:02d}.npz'
                    assert sha(path)==zero['sha256'] and read(path.with_suffix('.json'))==zero
                    assert all(zero[k]==v for k,v in item.items())
                    with np.load(path) as packet:
                        values=dict(packet)
                    assert digest(values['rgb'])==zero['rgb']
                    if arm in CODECS:
                        np.testing.assert_array_equal(values['noise'].ravel(),shuffle.original_noise(arm,[item])[0].transpose(2,0,1).ravel())
                sources[str(path)]=sha(path)
                extra=check_packet(arm,values,base if arm=='raw' else words,modules.get(arm))
                assert extra.get('flop',0)==zero['decoder']==fixed.get('decoder_convolution_flop_per_generated_rgb8',0)
                n=zero['n']
                if arm in ('raw','bpe'):
                    assert values['ids'].size==n
                elif arm=='pixel':
                    assert values['scan_bytes'].size==n
                forward=footprint(arm,n)
                assert forward==zero['forward']
                infer+=forward
                decode+=zero['decoder']
                slots+=n
                if arm=='bpe':
                    free+=extra['free_bytes']
                    invalid+=int(extra['free_bytes']!=3072)
                imgs.append(values['rgb'][0])
                entries.append(dict(key=name,i=i,**item,source=str(path),source_sha=sha(path),rgb=digest(imgs[-1]),
                    free_bytes=extra.get('free_bytes',''),changed_tokens=extra.get('changed_tokens',''),
                    slots=n,generator=forward,decoder=zero['decoder'],steps=16,weight=str(weight),weight_sha=sources[str(weight)]))
            pixels[name]=np.stack(imgs)
            ledger.append(dict(key=name,steps=steps,training=work,codec_fit=fixed.get('fit_flop',0),
                preencode=codec-fixed.get('fit_flop',0),prep_plus_training=work+codec,slots=slots,flow12=infer,
                decode12=decode,delivery12=decode+infer,total=work+codec+decode+infer,
                free_invalid=invalid if arm=='bpe' else '',mean_free_bytes=free/12 if arm=='bpe' else ''))
    keys={x['key']:x for x in ledger}
    match={p:in_budget([keys[f'{p}_{arm}']['total'] for arm in ARMS],2**p) for p in (38,40)}
    for k,batch in pixels.items():
        if k=='reference' or k.startswith('0_'):continue
        folder=out/k
        folder.mkdir()
        for i,img in enumerate(batch):
            saved[f'{k}/{i:02d}']=emit(folder,f'{i:02d}',img)
    write_csv(out/'origins.csv',entries)
    write_csv(out/'budget.csv',ledger)
    archive(out/'pixels.npz',pixels)
    save(out/'panel.json',dict(formal=False,labels=labels.tolist(),sources=sources,files=saved,
        n=len(entries),noise=24,delivery_in_band=match,ledger=keys,pixels=sha(out/'pixels.npz'),deit=meta['feature_assets']))
    print('RGB8',len(entries),'+24 direct controls, training+delivery 5% gates',match)


FUN.update(collect=collect)

@torch.inference_mode()
def score(out):
    lock=locked(out)
    panel=read(out/'panel.json')
    assert not panel['formal'] and panel['n']==180 and sha(out/'pixels.npz')==panel['pixels']
    assert all(sha(prior.ASSET/x)==v for x,v in panel['deit'].items())
    for f,h in panel['sources'].items():
        assert sha(Path(f))==h
    model,proc=metrics.meter.model_assets()
    features={}
    with np.load(out/'pixels.npz') as images:
        for key,stack in images.items():
            guard()
            if key!='reference':
                for i,expected in enumerate(stack):
                    folder=key[2:] if key.startswith('0_') else key
                    with Image.open(out/folder/f'{i:02d}.png') as im:
                        assert im.mode=='RGB' and im.size==(32,32) and im.tobytes()==expected.tobytes()
            features[key]=prior.features(stack,model,proc)
    y=features['reference']
    assert y.shape==(20,192) and len(features)==18
    qc=read(metrics.meter.QC/'qualification.json')
    assert sha(metrics.meter.QC/'controls.npz')==qc['controls_sha256']
    radius=qc['coverage']['radius']
    with np.load(metrics.meter.QC/'controls.npz') as z:
        np.testing.assert_array_equal(y,z['true_ref_cls'])
    table={k:v for k,v in features.items() if k!='reference'}
    scores={k:metrics.mmd(x,y) for k,x in table.items()}
    cover={k:metrics.meter.cover(x,y,radius) for k,x in table.items()}
    for power,folder in PREV.items():
        q=read(folder/'quality.json')
        assert sha(folder/'features.npz')==q['features_sha256']
        with np.load(folder/'features.npz') as z:
            np.testing.assert_allclose(y,z['reference'],atol=1e-6,rtol=0)
            for arm in ARMS:
                key=f'{power}_{arm}'
                np.testing.assert_allclose(table[key],z[arm],atol=1e-6,rtol=0)
                old=q['quality']['panel']['mmd2'][arm] if power==38 else q['quality'][arm]['high']
                assert abs(scores[key]-old)<1e-6
    for name in table:
        print(name,round(scores[name],6),cover[name]['covered'],cover[name]['covered_slots'])
    labels=np.asarray(panel['labels'])
    rng=np.random.default_rng(291203047)
    rw=metrics.frequencies(rng,labels,1999)
    gw=metrics.frequencies(rng,np.zeros(12,int),1999)
    archive(out/'features.npz',features)
    save(out/'scores.json',dict(scores=scores,coverage=cover,radius=radius,
        features=sha(out/'features.npz'),formal=False,identities=lock['roster'],references=lock['reference']))
    archive(out/'weights.npz',dict(rw=rw,gw=gw,labels=labels))


FUN.update(score=score)

PAIRS=(('bpe','raw'),('vae','bpe'),('vq','bpe'),('pixel','raw'))

def evaluate(out):
    s=read(out/'scores.json')
    assert sha(out/'features.npz')==s['features']
    with np.load(out/'features.npz') as z,np.load(out/'weights.npz') as w:
        data=dict(z)
        y=data.pop('reference')
        rw,gw=w['rw'],w['gw']
    scores=s['scores']
    assert gw.shape==(1999,12) and rw.shape==(1999,20)
    def boots(g,w):
        return ((w@g*w).sum(1)-w@g.diagonal())/(w.shape[1]*(w.shape[1]-1))
    ref=boots(metrics.kernel(y,y),rw)
    per={}
    for k,x in data.items():
        g,c=metrics.kernel(x,x),metrics.kernel(x,y)
        dist=boots(g,gw)+ref-2*(gw@c*rw).sum(1)/240
        leave=[metrics.mmd(np.delete(x,j,0),y) for j in range(12)]
        leave_ref=[metrics.mmd(x,np.delete(y,j,0)) for j in range(20)]
        per[k]=np.r_[scores[k],dist,leave,leave_ref]
    results={}
    draws={}
    leave=[]
    def output(key,v):
        point=float(v[0])
        boot=draws[key]=v[1:2000]
        bounds=interval(point,boot)
        record=results[key]=dict(value=point,basic95=bounds)
        for typ,q in [('generated',v[2000:2012]),('reference',v[2012:])]:
            record[typ]=[float(q.min()),float(q.max())]
            leave.extend(dict(contrast=key,removed=typ,index=j,value=d) for j,d in enumerate(q))
        return 1 if bounds[0]>0 else -1 if bounds[1]<0 else 0
    decisions={}
    for a in ARMS:
        if a in CODECS:
            output('zero_minus_noise_'+a,per['0_'+a]-per['noise_'+a])
        for power in (38,40):
            output(f'change_{a}_{power}',per[f'{power}_{a}']-per[f'0_{a}'])
    for a,b in PAIRS:
        key=a+'_'+b
        diffs={p:per[f'{p}_{a}']-per[f'{p}_{b}'] for p in [0,38,40]}
        signs=[output(f'D_{key}_{p}',d) for p,d in diffs.items()]
        interactions=[output(f'I_{key}_{p}',diffs[p]-diffs[0]) for p in (38,40)]
        for p in [38,40]:
            from_changes=draws[f'change_{a}_{p}']-draws[f'change_{b}_{p}']
            np.testing.assert_allclose(from_changes,draws[f'I_{key}_{p}'],atol=1e-12,rtol=0)
        decisions[key]=dict(initial_advantage_both=signs==[-1]*3,direction=signs,
            relative_change=interactions,stable_increase=interactions==[-1,-1],stable_decrease=interactions==[1,1])
    order={}
    for p in (0,38,40):
        order[p]=sorted(ARMS,key=lambda a:scores[f'{p}_{a}'])
    matches={}
    for p in (38,40):
        counts=np.zeros(2000)
        switched=[]
        for i,a in enumerate(ARMS):
            for b in ARMS[:i]:
                same=(per['0_'+a]-per['0_'+b])*(per[f'{p}_{a}']-per[f'{p}_{b}'])>0
                counts+=same[:2000]
                if not same[0]:switched.append([a,b])
        matches[p]=dict(same=int(counts[0]),switched=switched,bootstrap_histogram=np.bincount(
            counts[1:].astype(int),minlength=11).tolist())
    write_csv(out/'delete.csv',leave)
    archive(out/'draws.npz',draws)
    save(out/'effects.json',dict(contrasts=results,decisions=decisions,order=order,matches=matches,
         weights=sha(out/'weights.npz'),draws=sha(out/'draws.npz'),formal=False))
    print('order',order,matches)
    for k,v in results.items():
        print(k,round(v['value'],4),np.round(v['basic95'],4).tolist())


FUN.update(evaluate=evaluate)

@torch.inference_mode()
def transitions(out):
    """Audit stored model inputs individually. Never advance from a substituted state."""
    lock=locked(out)
    generated=read(out/'generated.json')
    rows=[]
    cost_rows={}
    for arm in ARMS:
        model=initial(arm).eval()
        assert digest_weights(model)==lock['routes'][arm]['full']
        detail=[x for x in generated['order'] if x['arm']==arm]
        total=0
        for entry in detail:
            guard()
            i,n=entry['i'],entry['n']
            file=out/arm/f'{i:02d}.npz'
            assert sha(file)==entry['sha256']
            rng=torch.Generator().manual_seed(entry['flow_seed'])
            with np.load(file) as archive_file:
                stored=dict(archive_file)
            first=(torch.randint(DISCRETE[arm][1],(1,n),generator=rng)
                   if arm in DISCRETE else torch.randn((1,n),generator=rng))
            inputs=torch.from_numpy(stored['inputs'])
            assert torch.equal(first,inputs[:1])
            elapsed=0
            for step in range(16):
                start=perf_counter()
                x=inputs[step:step+1]
                t=torch.tensor([step/16])
                before=digest(rng.get_state().numpy())
                if arm in DISCRETE:
                    logits=model(x,t,torch.ones_like(x,dtype=torch.bool))[0].T
                    mask=torch.rand(n,generator=rng)<1/(16-step)
                    result=x.clone()
                    count=int(mask.sum())
                    if count:
                        result[0,mask]=torch.multinomial(logits[mask].softmax(1),1,generator=rng)[:,0]
                    assert step!=15 or count==n
                else:
                    result=x+model(x,t)/16
                    count=n
                if step<15:
                    target=inputs[step+1:step+2].numpy()
                elif arm in DISCRETE:
                    target=stored['codes' if arm=='vq' else 'free'].reshape(1,-1)
                elif arm=='pixel':
                    target=stored['scan_bytes']
                    result=continuous.to_byte(result)
                else:
                    target=stored['normalized']
                np.testing.assert_array_equal(result.numpy(),target,strict=True)
                elapsed+=perf_counter()-start
                total+=count
                rows.append(dict(arm=arm,i=i,step=step,time=t.item(),source=digest(x.numpy()),rng_before=before,
                    rng_after=digest(rng.get_state().numpy()),output=digest(target),state_width=n,
                    hazard=1/(16-step) if arm in DISCRETE else '',predictions=n,updates=count))
        fees=[sum(x['ops'][j]['flop'] for x in detail for j in range(offset,48,3)) for offset in range(3)]
        assert sum(fees)==sum(x['forward'] for x in detail)
        cost_rows[arm]=dict(input=fees[0],body=fees[1],head=fees[2],all=sum(fees),updates=total,
            head_fraction=fees[2]/sum(fees),host_s_instrumented=sum(x['timing']['wall_s'] for x in detail),
            constraint_s=sum(x['timing']['diagnostic'].get('constraint_s',0) for x in detail),
            predicted_positions=sum(x['n']*16 for x in detail))
        print(arm,cost_rows[arm],flush=True)
    assert len(rows)==960
    table=FIT80/'fit80-bpe.json'
    summary=read(FIT80/'report.json')
    assert sha(table)==summary['fit80_sha256'] and summary['fit_identity']==lock['fit']
    setup=dict(dictionary_bytes=table.stat().st_size,fit=summary['train_cost'],
        historical_preencode_s={p:read(BPE_RUNS[p]/'protocol.json')['fitting_preencode_s'] for p in (38,40)})
    write_csv(out/'transitions.csv',rows)
    save(out/'resources.json',dict(count=len(rows),archived_bpe_setup=setup,arms=cost_rows,extra_audit=True))


FUN.update(transitions=transitions)

def review(out):
    """Offline file viewer. All 204 PNGs are embedded without recompression."""
    from base64 import b64encode
    data=read(out/'scores.json')
    effects=read(out/'effects.json')['contrasts']
    roster=read(out/'init.json')['roster']
    assert data['identities']==roster
    with np.load(out/'pixels.npz') as rgb:
        cells={}
        for key,value in data['scores'].items():
            folder=key.removeprefix('0_')
            imgs=[]
            for i in range(12):
                f=out/folder/f'{i:02d}.png'
                with Image.open(f) as image:
                    np.testing.assert_array_equal(np.asarray(image),rgb[key][i],strict=True)
                imgs.append(b64encode(f.read_bytes()).decode('ascii'))
            cells[key]=dict(score=round(value,3),cover=data['coverage'][key]['covered'],imgs=imgs)
    assert len(cells)==17
    headings=['生成路线','直接解码','零更新','2³⁸','2⁴⁰']
    labels={'raw':'原字节','bpe':'BPE-80','pixel':'连续像素','vae':'VAE','vq':'VQ-VAE'}
    rows=''
    for name,label in labels.items():
        row=f'<tr><th scope="row">{label}</th>'
        for period in ('noise','0','38','40'):
            key=period+'_'+name
            if key not in cells:
                row+='<td>—</td>'
                continue
            cell=cells[key]
            row+=f'<td><img width="96" height="96" data-key="{key}" alt="{label} {period}"><br>{cell["score"]:.3f} · {cell["cover"]}/20</td>'
        rows+=row+'</tr>'
    diffs=''
    for a,b in [('bpe','raw'),('vae','bpe'),('vq','bpe'),('pixel','raw')]:
        diffs+=f'<tr><th>{labels[a]} − {labels[b]}</th>'
        for tier in [38,40]:
            item=effects[f'I_{a}_{b}_{tier}']
            lo,hi=item['basic95']
            diffs+=f'<td>{item["value"]:+.3f}　[{lo:+.3f}, {hi:+.3f}]</td>'
        diffs+='</tr>'
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>同一身份的五路 RGB8 输出</title>
<style>body{max-width:930px;margin:0 auto;padding:20px;font:15px/1.65 system-ui;color:#16273a;background:#f7f9fb}
h1,h2{line-height:1.35}h1{font-size:26px}h2{font-size:20px}header{position:sticky;top:0;background:#e2eeef;padding:10px}
button,select{font:inherit;background:white;border:1px solid #aec4c8;border-radius:5px;padding:3px 9px;margin:2px}
section{overflow:auto}table{background:#fff;border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #e2eaf1;text-align:center;padding:6px;white-space:nowrap}
thead th{color:#035558;background:#edf5f5}img{image-rendering:pixelated;vertical-align:top}
small{color:#495966}</style>
<h1>同一生成身份下，五路排序有多少在起点就出现？</h1>
<p>两个训练档各有 8/10 个两两方向与起点一致。直接连续像素训练后超过原字节与 BPE。两条 latent 路线的起点已包含训练过的编解码器。</p>
<header><button id="back">上一张</button><label>生成身份 <select id="pick"></select></label><button id="next">下一张</button></header>
<p>每格下方为整组 12 张的 MMD²（低为好）及命中参考数。切换身份只换图片。原始 32×32 RGB8 以整数倍放大。</p>
<section><table><thead><tr>"""+''.join(f'<th>{s}</th>' for s in headings)+'</tr></thead><tbody>'+rows+"""</tbody></table></section>
<small>直接解码跳过生成器。零更新使用初始化生成器走完 16 步。训练档计独占准备与训练，另加 12 图交付后低档 BPE 超目标 12.74%。</small>
<h2>两路分差从起点到训练后变化多少？</h2>
<p>负值表示左侧方法相对改善。区间按同一组生成身份、同一类内参考共同重抽 1,999 次，只反映该种子与已见图库的测量不确定性。</p>
<section><table><thead><tr><th>候选 − 对照</th><th>2³⁸ 差上差与 95% 区间</th><th>2⁴⁰ 差上差与 95% 区间</th></tr></thead><tbody>"""+diffs+"""</tbody></table></section>
<p>所有实验仅供开发诊断。覆盖统计按固定半径的最近参考去重。分数与覆盖不能代替独立评估或认定视觉质量。</p>
<script>
const files="""+json.dumps(cells)+""", names="""+json.dumps([v['identity'] for v in roster])+""";
const pick=document.querySelector('#pick');
names.forEach((n,i)=>pick.add(new Option(n,i)));
function show(k){pick.selectedIndex=(k+12)%12;document.querySelectorAll('img').forEach(i=>{
i.src='data:image/png;base64,'+files[i.dataset.key].imgs[pick.selectedIndex]})}
pick.onchange=()=>show(pick.selectedIndex);
document.querySelector('#back').onclick=()=>show(pick.selectedIndex-1);
document.querySelector('#next').onclick=()=>show(pick.selectedIndex+1);
show(0)</script></html>"""
    with (out/'review.html').open('x',encoding='utf8') as f:
        f.write(page)
    print(len(cells)*12,'PNG payloads,',sha(out/'review.html'))


FUN.update(review=review)
if __name__=='__main__':main()
