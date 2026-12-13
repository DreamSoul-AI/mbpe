"""Common frozen VQ pixel treatment. No generation or fitting in this entry."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

from cifar10_fm_common_vae import (BASE, GALLERY, OLD, ARMS, CODECS, archive, codec_model,
    digest, guard, measure, prior, read, save, setup, sha, validate_panel, vq)
from cifar10_fm_coverage_layout import OUT as COVERAGE


PREV = Path('tmp/2026-12-13-cifar-common-vae/run-r01')
QUAL = COVERAGE/'run-r01'
CODEC = CODECS['vq']
POWERS = (38,40)
RADIUS = 21.968146447665628


def bind(out):
    old = read(PREV/'binding.json')
    rec = read(GALLERY/'manifest.json')
    book = read(CODEC.parent/'codec-protocol.json')
    score = read(PREV/'score.json')
    master = read(BASE/'binding.json')
    control = read(QUAL/'qualification.json')
    archived = read(OLD/'manifest.json')
    assert not any((old['sealed_read'],rec['formal_reference_or_output_read'],master['formal_data'],
                    control['formal_or_sealed_read'],archived['formal_data_read']))
    assert control['coverage']['validated'] and control['coverage']['radius']==RADIUS
    assert sha(QUAL/'controls.npz')==control['controls_sha256']
    assert sha(COVERAGE/'protocol.md')==control['protocol_sha256']
    assert book['fit']==old['fit']==rec['fit'] and len(book['fit'])==80
    assert book['seen_diagnostic']==rec['ref_keys']==old['references']==master['references']
    assert len(set(old['fit']+old['references']))==100 and len(old['references'])==20
    assert old['labels']==np.arange(10).repeat(2).tolist()
    roster = old['identities']
    assert roster==read(prior.ATTRIBUTION/'manifest.json')['identities']
    assert [a['identity'] for a in roster]==master['all_identities']==archived['identities']
    assert len(set(master['all_identities']))==12 and all(a['training_seed']==291203 for a in roster)
    sources = [CODEC,CODEC.parent/'codec-protocol.json',CODEC.parent/'codec-endpoint.npz']
    assert all(sha(k)==rec['files'][str(k)] for k in sources)
    assert sha(GALLERY/'panel.npz')==read(GALLERY/'report.json')['panel_sha256']
    assert sha(PREV/'pixels.npz')==read(PREV/'projection.json')['rgb_sha256']
    assert sha(PREV/'features.npz')==score['feature_sha256']
    assert sha(BASE/'pixels.npz')==master['pixels_sha256']
    assert sha(OLD/'postprocess-rgb8.npz')==read(OLD/'report.json')['postprocess_rgb8_sha256']
    assert all(sha(prior.ASSET/k)==v for k,v in rec['feature_assets'].items())
    sources += [Path(__file__),out.parent/'protocol.md',Path(vq.__file__),Path(vq.codec.__file__),
                GALLERY/'panel.npz',GALLERY/'manifest.json',BASE/'pixels.npz',BASE/'binding.json',
                OLD/'postprocess-rgb8.npz',OLD/'manifest.json',PREV/'pixels.npz',PREV/'features.npz',
                PREV/'binding.json',PREV/'score.json',QUAL/'qualification.json']
    panels = {}
    with np.load(PREV/'pixels.npz') as a, np.load(BASE/'pixels.npz') as b, np.load(GALLERY/'panel.npz') as truth:
        x = panels['reference'] = a['reference_0']
        np.testing.assert_array_equal(x,truth['truth'],strict=True)
        assert list(map(digest,x))==old['references']
        for p in POWERS:
            raw,_ = prior.collect(p,roster)
            work = old['costs'][str(p)]
            assert work==archived['actual_costs_flop'][str(p)]
            validate_panel(work,2**p)
            for arm in (*ARMS,'exact'):
                name = f'{p}_{arm}'
                x = panels[name] = a[name+'_0']
                np.testing.assert_array_equal(x,b[name],strict=True)
                if arm=='exact':
                    assert list(map(digest,x))==[item['exact']['rgb_sha256'] for item in master['streams'][str(p)]]
                else:
                    np.testing.assert_array_equal(x,raw[arm],strict=True)
    spec = dict(roster=roster,reference=old['references'],labels=old['labels'],fit=old['fit'],
                source_sha={str(k):sha(k) for k in sources},feature_assets=rec['feature_assets'],
                costs={str(k):old['costs'][str(k)] for k in POWERS},codec=str(CODEC),
                warm=book['warm'],quantized=book['quantized'],radius=RADIUS,
                attempted={k:len(v) for k,v in panels.items()},formal=False)
    save(out/'binding.json',spec)
    return spec,panels


def safe_rgb(tensor):
    if tensor.shape[1:]!=(3,32,32) or not torch.isfinite(tensor).all() or tensor.min()<0 or tensor.max()>1:
        raise ValueError('Invalid decoder output')
    result = vq.codec.rgb8(tensor).numpy()
    np.testing.assert_array_equal(result,tensor.mul(255).round().byte().permute(0,2,3,1).numpy(),strict=True)
    return result


def prepare(x):
    if x.dtype!=np.uint8 or x.shape[1:]!=(32,32,3):
        raise ValueError('Invalid RGB8 input')
    rows = vq.codec.source.codecs.vq.scan(x.transpose(0,3,1,2))
    images = vq.pixels(rows)
    torch.testing.assert_close(images,torch.from_numpy(x.transpose(0,3,1,2)).float()/255,atol=0,rtol=0)
    return images


def pair(model,x):
    """One encoder pass shared across the treatment branches, plus a separate native validation."""
    inputs = prepare(x)
    before = torch.get_rng_state()
    t0 = perf_counter()
    packed = torch.cat([model.features(b) for b in inputs.split(vq.codec.BATCH)])
    ze = packed.contiguous()
    assert ze.shape==(len(x),16,8,8) and torch.equal(ze,packed)
    held = ze.clone()
    t1 = perf_counter()
    ids = model.quantize(ze)
    zq = model.vectors(ids)
    t2 = perf_counter()
    assert ze.stride()==zq.stride() and ze.dtype==zq.dtype==torch.float32
    uq = model.decoder(zq)
    t3 = perf_counter()
    uu = model.decoder(ze)
    t4 = perf_counter()
    assert torch.equal(held,ze)
    q,u = safe_rgb(uq),safe_rgb(uu)
    native,_ = vq.encode_and_check(model,inputs,torch.device('cpu'))
    assert torch.equal(ids,native) and ids.min()>=0 and ids.max()<128
    normal = model.decode(native)
    torch.testing.assert_close(normal,uq,rtol=0,atol=0)
    np.testing.assert_array_equal(q,safe_rgb(normal),strict=True)
    assert torch.equal(before,torch.get_rng_state())
    return q,u,ze,zq,ids,packed,dict(encoder=t1-t0,lookup=t2-t1,decoder_q=t3-t2,decoder_u=t4-t3)


def distances(model,ze,zq,ids):
    book = model.book_values().double()
    for mat in (book,ze.permute(0,2,3,1).double(),zq.permute(0,2,3,1).double()):
        if not torch.isfinite(mat).all() or (mat.norm(dim=-1)-1).abs().max()>2e-6:
            raise ValueError('Unit vector support failure')
    assert list(book.shape)==[128,16] and len(torch.unique(book,dim=0))==128
    vectors = ze.permute(0,2,3,1).reshape(-1,16).double()
    sq = (vectors[:,None]-book[None]).square().sum(-1)
    best = sq.topk(2,largest=False,sorted=True).values
    taken = sq[torch.arange(len(sq)),ids.flatten()]
    assert (taken-best[:,0]).max()<=2e-6
    assert torch.equal(book[ids].permute(0,3,1,2),zq.double())
    return {k:v.reshape(ids.shape).numpy() for k,v in dict(dist=taken.sqrt(),
        margin=best[:,1]-best[:,0],excess=taken-best[:,0],mismatch=ids.flatten()!=sq.argmin(1)).items()}


def write_png(out,arrays):
    root = out/'png'
    root.mkdir(exist_ok=True)
    for key,imgs in arrays.items():
        for i,img in enumerate(imgs):
            p = root/f'{key}-{i:02}.png'
            with p.open('xb') as f:
                Image.fromarray(img).save(f,format='PNG')
            with Image.open(p) as f:
                assert f.mode=='RGB'
                np.testing.assert_array_equal(np.asarray(f),img,strict=True)


@torch.inference_mode()
def run(out):
    guard()
    lock,xs = bind(out)
    model = codec_model('vq')
    assert not model.training and all(v.device.type=='cpu' for v in model.parameters())
    latent,arrays,results,timing,legacy = {},{},{},{},{}
    latent['book'] = model.book_values().numpy()
    with np.load(GALLERY/'panel.npz') as ref, np.load(CODEC.parent/'codec-endpoint.npz') as endpoint, \
         np.load(OLD/'postprocess-rgb8.npz') as control:
        for name,x in xs.items():
            guard()
            q,u,ze,zq,ids,packed,timing[name] = pair(model,x)
            d = distances(model,ze,zq,ids)
            if name=='reference':
                for native in [ref['vq_codes'],endpoint['code']]:
                    np.testing.assert_array_equal(ids.numpy(),native)
                for native in [ref['vq'],endpoint['rgb']]:
                    np.testing.assert_array_equal(q,native,strict=True)
                old_u = safe_rgb(model.decoder(packed))
                np.testing.assert_array_equal(old_u,ref['vq_unquantized'],strict=True)
                legacy = dict(old_stride=list(packed.stride()),used_stride=list(ze.stride()),
                              unquantized_layout_changes=int(np.count_nonzero(u!=old_u)))
                ref_lo,ref_hi = d['dist'].min(),d['dist'].max()
            if name.endswith('_exact'):
                np.testing.assert_array_equal(q,control[name[:2]+'_vq'],strict=True)
            for k,v in dict(ze=ze.numpy(),zq=zq.numpy(),ids=ids.numpy(),**d).items():
                latent[name+'_'+k] = v
            arrays.update({name+'_O':x,name+'_Q':q,name+'_U':u})
            keys = lock['reference'] if name=='reference' else [r['identity'] for r in lock['roster']]
            results[name] = [dict(identity=key,source=digest(a),Q=digest(b),U=digest(c),
                OQ=measure(a,b),OU=measure(a,c),UQ=measure(c,b),
                dmean=float(dist.mean()),dmax=float(dist.max()),dmin=float(dist.min()),
                d95=float(np.quantile(dist,.95)),off_book=int(np.count_nonzero(dist>0)),
                above_reference=int(np.sum(dist>ref_hi)),below_reference=int(np.sum(dist<ref_lo)),
                used=int(len(np.unique(ids[j].numpy()))),margin=float(d['margin'][j].min()),
                fp64_disagree=int(d['mismatch'][j].sum()),excess=float(d['excess'][j].max()))
                for j,(key,a,b,c,dist) in enumerate(zip(keys,x,q,u,d['dist'],strict=True))]
            print(name,len(x),'normal verified. Minimum nearest-code squared distance margin',d['margin'].min())
    archive(out/'latent.npz',latent)
    archive(out/'pixels.npz',arrays)
    write_png(out,arrays)
    count = sum(map(len,xs.values()))
    assert count==164
    save(out/'paired.json',dict(rows=results,legacy=legacy,failed=[],seconds=timing,
        reference_range=[float(ref_lo),float(ref_hi)],input_count=count,quantized=count,continuous=count,
        parameters=sum(x.numel() for x in model.parameters()),rgb_sha=sha(out/'pixels.npz'),
        latent_sha=sha(out/'latent.npz'),torch=torch.__version__,numpy=np.__version__))


@torch.inference_mode()
def extract(out):
    guard()
    assert sha(out/'pixels.npz')==read(out/'paired.json')['rgb_sha']
    proc = ViTImageProcessor.from_pretrained(str(prior.ASSET),local_files_only=True)
    model = ViTForImageClassification.from_pretrained(str(prior.ASSET),local_files_only=True).eval()
    arrays = {}
    with np.load(out/'pixels.npz') as rgb, np.load(PREV/'features.npz') as old, \
         np.load(OLD/'features.npz') as first, np.load(GALLERY/'panel.npz') as ref:
        for key in rgb.files:
            guard()
            name,view = key.rsplit('_',1)
            f = arrays[key] = prior.features(rgb[key],model,proc)
            assert f.shape==(len(rgb[key]),192) and np.isfinite(f).all()
            if view=='O':
                np.testing.assert_allclose(f,old[name+'_0'],atol=1e-6,rtol=0)
            if view=='Q' and name=='reference':
                np.testing.assert_allclose(f,ref['vq_feat'],atol=1e-6,rtol=0)
            if view=='Q' and name.endswith('exact'):
                np.testing.assert_allclose(f,first[name[:2]+'_vq_postprocess_exact_bpe'],atol=1e-6,rtol=0)
    archive(out/'features.npz',arrays)
    print('Frozen features',len(arrays),sha(out/'features.npz'))


if __name__=='__main__':
    folder,phase = setup()
    if phase=='project':
        run(folder)
    elif phase=='extract':
        extract(folder)
    elif phase in ('score','explain'):
        from cifar10_fm_common_vq_stats import score, explain
        (score if phase=='score' else explain)(folder)
    else:
        raise ValueError(phase)
