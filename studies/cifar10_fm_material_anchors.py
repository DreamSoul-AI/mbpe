"""Calibration using only the existing two collections of seen real images."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont


ROOT = Path('tmp/2026-12-12-cifar-material-anchors')
REAL = Path('tmp/2026-12-11-cifar-semantic-probe/run-r01')
QC = Path('tmp/2026-12-12-cifar-coverage-layout/run-r01/qualification.json')
FROZEN = Path('tmp/2026-12-03-cifar-blind-decision/verified/protocol.json')
DECIDER = Path('studies/cifar10_fm_blind_decision.py')
PANELS = ('C','L','D','K')
REFS = ('R0','R1')
SHEET = (0,1,2,3,8,10,14,18)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with path.open('x',encoding='utf8') as f:
        json.dump(data,f,indent=2,allow_nan=False)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def digest(image):
    return sha256(image.tobytes()).hexdigest()


def damage(rgb):
    out = rgb.copy()
    region = rgb[...,8:24,8:24,:]
    out[...,8:24,8:24,:] = region[...,np.arange(16)^4,:]
    return out


def donors(offset):
    if not 0 <= offset < 5:
        raise ValueError(offset)
    return np.repeat(np.arange(4)*5+offset,5)


def board(query, q, path):
    # Each source and its counterfactual occupy the same row.
    image = Image.new('RGB',(632,1162),'#f8fafc')
    draw = ImageDraw.Draw(image)
    header = ImageFont.truetype('arial.ttf',19)
    draw.text((15,12),f'Q{q}    32 x 32 RGB   /   4x nearest display',fill='#173654',font=header)
    for j,name in enumerate(('Original','Shift +1','Tile swap','Repeated')):
        draw.text((52+145*j,48),name,fill='#173654',font=header)
    for y,i in enumerate(SHEET):
        top = 78+135*y
        draw.text((10,top+49),f'{i:02d}',fill='#173654',font=header)
        for j,k in enumerate(PANELS):
            left = 52+145*j
            src = query[k][q,i]
            image.paste(Image.fromarray(src).resize((128,128),Image.Resampling.NEAREST),(left,top))
            np.testing.assert_array_equal(np.asarray(image.crop((left,top,left+128,top+128)))[::4,::4],src)
    image.save(path)


def rgb_counts(rgb):
    return np.sort((rgb.astype(np.uint32)@np.array([65536,256,1],np.uint32)).reshape(3,20,-1),axis=-1)


def freeze(out):
    files = [REAL/f for f in ('input-lock.json','qualification.json','probe-rgb8.npz','probe-inputs.npz')]
    source,meta = map(read,files[:2])
    qc,rule = read(QC),read(FROZEN)
    assert rule['material_margin'] is None and rule['implementation_sha256']==sha(DECIDER)
    assert not source['formal_or_sealed_read'] and not meta['formal_or_sealed_read']
    assert not meta['generated_inputs_opened'] and not qc['generated_inputs_opened']
    assert not qc['formal_or_sealed_read'] and qc['coverage']['validated']
    assert sha(files[0])==meta['input_lock_sha256'] and sha(files[2])==meta['rgb8_archive_sha256']
    assert sha(files[3])==meta['feature_archive_sha256']
    with np.load(files[2]) as data, np.load(files[3]) as tags:
        fit,dev = data['fit'],data['original']
        np.testing.assert_array_equal(tags['fit_labels'],np.repeat(np.arange(10),8))
        np.testing.assert_array_equal(tags['development_labels'],np.repeat(np.arange(10),2))
    assert list(map(digest,fit))==source['fit'] and list(map(digest,dev))==source['development']
    assert fit.dtype==dev.dtype==np.uint8 and fit.shape==(80,32,32,3) and dev.shape==(20,32,32,3)
    ix = np.arange(80).reshape(10,4,2).transpose(1,0,2).reshape(4,20)
    original = fit[ix[:3]]
    light = original[:,:,:,np.maximum(np.arange(32)-1,0),:]
    broken = damage(original)
    np.testing.assert_array_equal(damage(broken),original)
    np.testing.assert_array_equal(rgb_counts(broken),rgb_counts(original))
    np.testing.assert_array_equal(light[:,:,:,1:],original[:,:,:,:-1])
    np.testing.assert_array_equal(light[:,:,:,0],original[:,:,:,0])
    fixed = np.ones((32,32),bool)
    fixed[8:24,8:24] = False
    np.testing.assert_array_equal(original[:,:,fixed],broken[:,:,fixed])
    panels = dict(C=original,L=light,D=broken,K=original[:,donors(0)],R0=dev,R1=fit[ix[3]])
    names = [digest(x) for k in ('C',*REFS) for x in panels[k].reshape(-1,32,32,3)]
    assert len(set(names))==len(names)==100
    assert qc['coverage']['radius']==21.968146447665628
    assert sorted(qc['coverage']['calibration_fit_slots'])==sorted(ix[:2].ravel())
    directory = out/'png'
    directory.mkdir()
    receipts = []
    for k,data in panels.items():
        for q,images in enumerate(data.reshape(-1,20,32,32,3)):
            prefix = k if k in REFS else f'Q{q}-{k}'
            if k=='K':
                assert len(set(map(digest,images)))==4
            for j,im in enumerate(images):
                path = directory/f'{prefix}-{j:02d}.png'
                im0 = im if k in REFS else original[q,j]
                Image.fromarray(im).save(path)
                with Image.open(path) as check:
                    assert check.mode=='RGB'
                    np.testing.assert_array_equal(np.asarray(check),im)
                receipts.append(dict(key=prefix,slot=j,source=digest(im0),rgb=digest(im),png=sha(path),
                    donor=int(donors(0)[j]) if k=='K' else j,changed_pixels=int(np.any(im!=im0,axis=-1).sum()),
                    mae=float(np.abs(im.astype(int)-im0).mean())))
    for q in range(3):
        board(panels,q,out/f'Q{q}.png')
    with (out/'pixels.npz').open('xb') as fp:
        np.savez_compressed(fp,**panels)
    save(out/'lock.json',dict(sources={str(p):sha(p) for p in files+[QC,FROZEN,DECIDER,ROOT/'protocol.md']},
        fit_indices=ix.tolist(),radius=qc['coverage']['radius'],sheet=SHEET,pixels=sha(out/'pixels.npz'),
        original_count=100,reference_labels=np.repeat(np.arange(10),2).tolist(),images=receipts,
        formal_read=False,margin_changed=False))
    print('unique original images',len(set(names)),'PNG readbacks',len(receipts))


def locked(out):
    note = read(out/'lock.json')
    assert not note['formal_read'] and not note['margin_changed']
    assert all(sha(Path(k))==h for k,h in note['sources'].items())
    assert note['pixels']==sha(out/'pixels.npz') and len(note['images'])==280
    return note


def extract(out):
    import torch
    from cifar10_fm_coverage_layout import ASSET, features, model_assets
    note = locked(out)
    torch.set_num_threads(1)
    assets = read(FROZEN)['feature_asset_sha256']
    assert all(sha(ASSET/name)==h for name,h in assets.items())
    model,processor = model_assets()
    vectors = {}
    with torch.inference_mode(),np.load(out/'pixels.npz') as data:
        for k in (*PANELS,*REFS):
            rgb = data[k]
            for row in (x for x in note['images'] if x['key'].split('-')[-1]==k):
                path = out/'png'/f"{row['key']}-{row['slot']:02d}.png"
                assert sha(path)==row['png']
                im = rgb[row['slot']] if k in REFS else rgb[int(row['key'][1]),row['slot']]
                assert digest(im)==row['rgb']
            x = features(rgb.reshape(-1,32,32,3),model,processor)
            vectors[k] = x.reshape(*rgb.shape[:-3],192)
            assert np.isfinite(vectors[k]).all()
    # Batch boundaries can differ from the old cache.
    with np.load(REAL/'probe-inputs.npz') as z:
        ix = np.array(note['fit_indices'])
        old = dict(C=z['fit'][ix[:3]],R0=z['rgb__original'],R1=z['fit'][ix[3]])
    err = {}
    for k in old:
        np.testing.assert_allclose(vectors[k],old[k],rtol=0,atol=2e-5)
        err[k] = float(np.max(abs(vectors[k]-old[k])))
    np.testing.assert_allclose(vectors['K'],vectors['C'][:,donors(0)],rtol=0,atol=2e-5)
    # Use the original feature for each repeated source, never count roundoff as diversity.
    err['K'] = float(np.max(abs(vectors['K']-vectors['C'][:,donors(0)])))
    vectors['K'] = vectors['C'][:,donors(0)]
    with (out/'features.npz').open('xb') as fp:
        np.savez_compressed(fp,**vectors)
    save(out/'features.json',dict(lock=sha(out/'lock.json'),features=sha(out/'features.npz'),
        asset=assets,absolute_error=err))
    print('max cache abs errors',err)


def setup():
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    available = psutil.virtual_memory().available
    if available<4*1024**3:
        raise RuntimeError('Insufficient memory')
    print('available',available,flush=True)
    parser = ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('phase')
    return parser.parse_args()


if __name__=='__main__':
    args = setup()
    {'freeze':freeze,'extract':extract}[args.phase](args.out)
