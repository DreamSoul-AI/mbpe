"""Frozen RGB8 -> posterior mean -> RGB8, with independent source and reference switches."""
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_fm_reference_coverage as prior
from cifar10_fm_bpe212_delivery import sample_pixels
from cifar10_fm_cost_ledger import read, sha, validate_panel
from cifar10_fm_five_exclusive38 import CODECS, codec_model, vae, vq
from cifar10_fm_hilbert import setup, save


OLD = Path('tmp/2026-12-08-cifar-three-budget-codec/run-r01')
PAID = Path('tmp/2026-12-12-cifar-bpe212-delivery/run-r01')
BASE = prior.OUT/'run-r01'
GALLERY = prior.GALLERY
ARMS = ('raw','bpe','pixel','vae','vq')
digest = prior.array_hash


def guard():
    if psutil.virtual_memory().available < 4*1024**3:
        raise MemoryError('Pilot host reserve')
    if torch.get_num_threads()!=1 or torch.cuda.is_initialized():
        raise RuntimeError('Expected single-thread CPU execution')


def archive(path, arrays):
    with path.open('xb') as stream:
        np.savez_compressed(stream, **arrays)
    with np.load(path, allow_pickle=False) as z:
        assert set(z.files)==set(arrays)
        for key,value in arrays.items():
            np.testing.assert_array_equal(z[key],value,strict=True)


def bind(out):
    base = read(OLD/'manifest.json')
    meta = read(GALLERY/'manifest.json')
    source = read(BASE/'binding.json')
    fixed = read(prior.ATTRIBUTION/'manifest.json')['identities']
    paid = read(PAID/'quality.json')
    assert not any([base['formal_data_read'],source['formal_data'],paid['formal_data'],
                    meta['formal_reference_or_output_read']])
    assert base['training_seed']==291203 and paid['roster']==fixed
    ids = [item['identity'] for item in fixed]
    assert ids==base['identities']==source['all_identities'] and len(set(ids))==12
    refs = meta['ref_keys']
    assert refs==base['reference_ids']==source['references'] and len(refs)==20
    assert len(meta['fit'])==80 and len(set(meta['fit']+refs))==100
    codec = CODECS['vae']
    config = read(codec.parent/'codec-protocol.json')
    assert config['fit']==meta['fit'] and config['seen_diagnostic']==refs
    assert sha(codec)==meta['files'][str(codec)]
    assert sha(BASE/'pixels.npz')==source['pixels_sha256']
    assert sha(GALLERY/'panel.npz')==read(GALLERY/'report.json')['panel_sha256']
    for name,expect in meta['feature_assets'].items():
        assert sha(prior.ASSET/name)==expect
    bound = [BASE/'pixels.npz',BASE/'binding.json',GALLERY/'panel.npz',GALLERY/'manifest.json',
             codec,codec.parent/'codec-protocol.json',prior.ATTRIBUTION/'manifest.json']
    assert all(sha(f)==base['sources'][str(f)] for f in bound)
    previous = read(OLD/'report.json')
    assert sha(OLD/'postprocess-rgb8.npz')==previous['postprocess_rgb8_sha256']
    assert sha(OLD/'features.npz')==previous['features_sha256']
    assert sha(PAID/'features.npz')==paid['features_sha256']
    cost = read(PAID/'cost.json')
    expenses = {'delivery':{a:cost['arms'][a]['total'] for a in ARMS}}
    validate_panel(expenses['delivery'],2**38)
    pixels = {}
    with np.load(BASE/'pixels.npz') as z, np.load(GALLERY/'panel.npz') as gallery:
        ref = pixels['reference'] = gallery['truth']
        assert [digest(row) for row in ref]==refs
        assert gallery['labels'].tolist()==z['labels'].tolist()==np.repeat(np.arange(10),2).tolist()
        for key in ('raw','bpe'):
            np.testing.assert_array_equal(ref,gallery[key])
        np.testing.assert_array_equal(ref,z['reference'])
        for p in (38,40):
            panel,_ = prior.collect(p,fixed)
            expenses[str(p)] = base['actual_costs_flop'][str(p)]
            validate_panel(expenses[str(p)],2**p)
            cost_check = read(prior.FIVE_ROUTES[p]/'preflight.json')
            assert expenses[str(p)]==cost_check['exclusive_work' if p==38 else 'costs']
            for arm in ARMS+('exact',):
                key = f'{p}_{arm}'
                value = pixels[key] = z[key]
                if arm in panel:
                    np.testing.assert_array_equal(value,panel[arm],strict=True)
                if arm in ('bpe','exact'):
                    entries = source['streams'][str(p)]
                    assert [e['identity'] for e in entries]==ids
                    assert [e['slots'] for e in entries]==[item['bpe_length'] for item in fixed]
                    assert [digest(row) for row in value]==[e['exact' if arm=='exact' else 'native']['rgb_sha256']
                                                         for e in entries]
    pixels['delivery_bpe'],_ = sample_pixels(PAID,212,fixed)
    bound.extend([OLD/'manifest.json',OLD/'report.json',OLD/'features.npz',OLD/'postprocess-rgb8.npz',
                  PAID/'cost.json',PAID/'quality.json',PAID/'sample-212.json',PAID/'features.npz',
                  out.parent/'protocol.md',Path(__file__),Path(vae.__file__)])
    lock = dict(identities=fixed,references=refs,labels=base['labels'],fit=meta['fit'],costs=expenses,
                source_sha256={str(f):sha(f) for f in bound},deit=meta['feature_assets'],
                codec=str(codec),expected={k:len(x) for k,x in pixels.items()},sealed_read=False)
    save(out/'binding.json',lock)
    return pixels,lock


@torch.inference_mode()
def project(model,x):
    guard()
    raw = vq.codec.source.codecs.vq.scan(x.transpose(0,3,1,2))
    images = vq.pixels(raw)
    torch.testing.assert_close(images,torch.from_numpy(x.transpose(0,3,1,2)).float()/255,rtol=0,atol=0)
    before = torch.get_rng_state()
    mu,_,sample = vae.encode(model,images,torch.zeros(len(x),vae.D,8,8))
    assert mu.shape==(len(x),16,8,8) and torch.equal(mu,sample)
    encoded = model.decoder(mu)
    assert torch.isfinite(encoded).all() and encoded.min()>=0 and encoded.max()<=1
    result = vq.codec.rgb8(encoded).numpy()
    np.testing.assert_array_equal(result,encoded.mul(255).round().byte().permute(0,2,3,1).numpy())
    assert torch.equal(before,torch.get_rng_state())
    return result,mu.numpy()


def measure(a,b):
    delta = b.astype(np.float64)-a
    rmse = float(np.sqrt(np.mean(delta**2)))
    return dict(mae=float(np.abs(delta).mean()),rmse=rmse,psnr=float(20*np.log10(255/rmse)) if rmse else None,
                max_abs=int(np.abs(delta).max()),changed_values=int(np.count_nonzero(delta)),
                changed_pixels=int(np.any(delta!=0,axis=2).sum()),bias_rgb=delta.mean((0,1)).tolist())


def run(out):
    guard()
    pixels,lock = bind(out)
    model = codec_model('vae')
    assert not model.training and all(v.device.type=='cpu' for v in model.parameters())
    arrays,hidden,rows,times = {},{},{},{}
    calls = []
    def count(module,inputs,output):
        layer = type(module).__name__
        sites = (inputs[0] if layer=='ConvTranspose2d' else output).shape
        flop = 2*int(np.prod((sites[0],*sites[2:])))*module.weight.numel()
        calls.append(dict(layer=layer,input=list(inputs[0].shape),output=list(output.shape),flop=flop))
    for module in model.modules():
        if isinstance(module,(torch.nn.Conv2d,torch.nn.ConvTranspose2d)):
            module.register_forward_hook(count)
    with np.load(GALLERY/'panel.npz') as panel, np.load(OLD/'postprocess-rgb8.npz') as old:
        for name,x in pixels.items():
            ids = lock['references'] if name=='reference' else [v['identity'] for v in lock['identities']]
            assert x.shape==(len(ids),32,32,3) and x.dtype==np.uint8
            arrays[name+'_0'] = x
            for n in range(1,3 if name=='reference' or name.endswith(('_vae','_bpe')) else 2):
                key = f'{name}_{n}'
                start = perf_counter()
                value,mu = project(model,x)
                times[key] = perf_counter()-start
                assert value.shape==x.shape and value.dtype==np.uint8
                if key=='reference_1':
                    np.testing.assert_array_equal(value,panel['vae_mean'])
                    np.testing.assert_array_equal(mu,panel['vae_mean_latent'])
                if n==1 and name.endswith('_exact'):
                    np.testing.assert_array_equal(value,old[name[:2]+'_vae_mean'])
                arrays[key],hidden[key] = value,mu
                rows[key] = [dict(identity=identity,source=digest(a),result=digest(b),**measure(a,b))
                             for identity,a,b in zip(ids,x,value,strict=True)]
                x = value
    archive(out/'pixels.npz',arrays)
    archive(out/'posterior-means.npz',hidden)
    png = out/'png'
    png.mkdir()
    for key,value in arrays.items():
        for i,image in enumerate(value):
            path = png/f'{key}-{i:02d}.png'
            Image.fromarray(image).save(path)
            with Image.open(path) as check:
                assert check.mode=='RGB'
                np.testing.assert_array_equal(np.asarray(check),image,strict=True)
    total = sum(map(len,rows.values()))
    work = sum(row['flop'] for row in calls)
    assert work==total*7536640
    save(out/'projection.json',dict(rows=rows,calls=calls,total=total,seconds=times,work=work,failures=[],
         rgb_sha256=sha(out/'pixels.npz'),mu_sha256=sha(out/'posterior-means.npz'),
         parameters=sum(x.numel() for x in model.parameters()),torch=torch.__version__,numpy=np.__version__))
    print('Verified',total,'individual transforms,',work,'conv FLOP and',sum(map(len,arrays.values())),'RGB8 records')


@torch.inference_mode()
def extract(out):
    guard()
    assert sha(out/'pixels.npz')==read(out/'projection.json')['rgb_sha256']
    model = ViTForImageClassification.from_pretrained(str(prior.ASSET),local_files_only=True).eval()
    proc = ViTImageProcessor.from_pretrained(str(prior.ASSET),local_files_only=True)
    data,drift = {},{}
    with np.load(out/'pixels.npz') as source, np.load(OLD/'features.npz') as old, np.load(PAID/'features.npz') as paid:
        for key in source.files:
            guard()
            value = data[key] = prior.features(source[key],model,proc)
            name,stage = key.rsplit('_',1)
            if stage=='0':
                expected = old[name] if name!='delivery_bpe' else paid['bpe_cpu212']
                np.testing.assert_allclose(value,expected,atol=1e-6,rtol=0)
                if name.startswith('38_') and name!='38_exact':
                    np.testing.assert_allclose(value,paid[name[3:]],atol=1e-6,rtol=0)
            else:
                prev = data[f'{name}_{int(stage)-1}']
                drift[key] = np.linalg.norm(value-prev,axis=1).tolist()
                if key=='reference_1':
                    np.testing.assert_allclose(value,old['vae_mean_ref'],atol=1e-6,rtol=0)
                if name.endswith('_exact'):
                    np.testing.assert_allclose(value,old[name[:2]+'_vae_mean_postprocess_exact_bpe'],atol=1e-6,rtol=0)
    archive(out/'features.npz',data)
    save(out/'drift.json',dict(feature_l2=drift,features_sha256=sha(out/'features.npz')))
    print('Checked original and frozen control features, total views',len(data))


if __name__=='__main__':
    folder,phase = setup()
    if phase=='project':
        run(folder)
    elif phase=='extract':
        extract(folder)
    elif phase=='score':
        from cifar10_fm_common_vae_stats import score
        score(folder)
    else:
        raise ValueError(phase)
