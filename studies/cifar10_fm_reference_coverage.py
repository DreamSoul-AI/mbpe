"""Diagnose reference concentration on the frozen two-budget CIFAR-10 panel."""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_bpe_fit_exposure as bpe_codec
from cifar10_fm_blind_decision import kernel
from cifar10_fm_cost_ledger import read, sha
from cifar10_fm_five_budget_quality import (
    ARMS, ASSET, ATTRIBUTION, BENCH, FIT80, FROZEN, QUALITY_NAMES, ROOT, features, images, mmd, rgb8,
)
from cifar10_fm_five_exclusive38 import OUT as LOW
from cifar10_fm_five_exclusive40 import OUT as HIGH
from cifar10_fm_length_template import save

OUT = ROOT/'2026-12-08-cifar-five-reference-coverage'
PREVIOUS = ROOT/'2026-12-07-cifar-bpe80-dense-terminal/run-r02'
GALLERY = ROOT/'2026-12-04-cifar-codec-drift/run'
FIVE_ROUTES = {38: LOW/'run-r01', 40: HIGH/'run-r01'}
PANEL = (0,3,6,9)


def array_hash(array):
    return sha256(array.tobytes()).hexdigest()


def collect(power, fixed):
    previous = FIVE_ROUTES[power]
    quality = read(previous/'quality.json')
    ids = [x['identity'] for x in fixed]
    assert quality['identities']==ids and not quality['formal_data']
    assert all(row['valid']==row['attempted']==12 for row in quality['counts'].values())
    data, bpe_rows = {}, None
    for arm in ARMS:
        if arm in ('vae','vq') or (arm=='pixel' and power==40):
            path = previous/arm
            sample = read(path/'samples.json')
            assert [r['identity'] for r in sample['rows']]==ids and sample['attempted']==sample['successes']==12
            assert sha(path/'endpoint.npz')==sample['rgb_archive_sha256']
            rgb = images(path/'endpoint.npz',12)
            assert all(array_hash(im)==r['rgb_sha256'] and r['failure'] is None
                       for im,r in zip(rgb,sample['rows'],strict=True))
        else:
            if power==38:
                manifest = read(ATTRIBUTION/'endpoints.json')
                assert not manifest['failed'] and manifest['manifest_sha256']==sha(ATTRIBUTION/'manifest.json')
                rows = manifest['proofs'][QUALITY_NAMES[arm]]
            else:
                key = 'bpe80-40' if arm=='bpe' else 'raw40'
                record = read(BENCH/f'gen-{key}.json')
                assert record['manifest_sha256']==sha(BENCH/'manifest.json')
                rows = record['rows']
                assert all(all(a[k]==v for k,v in b.items()) and a['failure'] is None
                           for a,b in zip(rows,fixed,strict=True))
            assert [r['identity'] for r in rows]==ids
            pictures = []
            for r in rows:
                path = Path(r['path'])
                assert sha(path)==r['sha256']
                im = images(path,1)[0]
                assert r.get('rgb_sha256',array_hash(im))==array_hash(im)
                pictures.append(im)
            rgb = np.stack(pictures)
            if arm=='bpe':
                bpe_rows = rows
        data[arm] = rgb
    return data,bpe_rows


def bpe_sensitivity(power,fixed,primary,rows,loaded):
    cell = f'291203_{power}'
    exact_roster = read(PREVIOUS/f'cell-{cell}.json')
    index = {row['identity']:(i,row) for i,row in enumerate(exact_roster)}
    alt, checks, byte_lists = [], [], []
    words = loaded[1]
    for item, expected, source in zip(fixed,primary,rows,strict=True):
        i, entry = index[item['identity']]
        assert all(entry[k]==v for k,v in item.items()) and entry['failure'] is None
        path = PREVIOUS/'paths'/f'{cell}-{i:02d}.npz'
        assert sha(path)==entry['output_sha256']
        with np.load(path,allow_pickle=False) as packet, np.load(source['path'],allow_pickle=False) as native:
            np.testing.assert_array_equal(packet['native_rgb'],expected)
            np.testing.assert_array_equal(packet['native_ids'],native['ids'].ravel())
            row = {'identity':item['identity'],'slots':item['bpe_length'],'archive_sha256':entry['output_sha256'],
                   'free_length':entry['free_bytes'],'preterminal_length':entry['preterminal_bytes']}
            for protocol in ('native','exact'):
                ids = packet[f'{protocol}_ids']
                rgb = packet[f'{protocol}_rgb']
                assert ids.ndim==1 and ids.size==item['bpe_length'] and ids.min()>=0 and ids.max()<len(words)
                flat = np.frombuffer(b''.join(words[t] for t in ids),np.uint8)
                assert len(flat)==3072
                np.testing.assert_array_equal(rgb,bpe_codec.pilot.pixels(flat))
                pixels = flat.reshape(-1,3)
                tail = np.flatnonzero(np.any(pixels!=pixels[-1],axis=1))
                repeated = len(pixels)-1-int(tail[-1]) if tail.size else len(pixels)
                assert repeated==entry[f'{protocol}_tail']
                row[protocol] = {'expanded_bytes':len(flat),'token_count':len(ids),'constant_tail_pixels':repeated,
                                 'rgb_sha256':array_hash(rgb)}
                byte_lists.append(flat)
            alt.append(packet['exact_rgb'])
        checks.append(row)
    reencoded = bpe_codec.encode(loaded,np.stack(byte_lists))
    for row,native,exact in zip(checks,reencoded[::2],reencoded[1::2],strict=True):
        row['native']['canonical_tokens'] = len(native)
        row['exact']['canonical_tokens'] = len(exact)
    return np.stack(alt),checks


def blind(out,bank):
    rng = np.random.default_rng(291203049)
    keys = {}
    for power in FIVE_ROUTES:
        for kind,names in (('five',ARMS),('terminal',('bpe','exact'))):
            columns = rng.permutation(names).tolist()
            title = f'{kind}-{power}'
            keys[title] = dict(zip('ABCDE',columns))
            canvas = Image.new('RGB',(28+110*len(columns), 22+112*len(PANEL)),(244,244,244))
            draw = ImageDraw.Draw(canvas)
            for c, arm in enumerate(columns):
                draw.text((28+110*c,5),'ABCDE'[c],fill=(16,16,16))
                for j,k in enumerate(PANEL):
                    im = Image.fromarray(bank[f'{power}_{arm}'][k]).resize((96,96),Image.Resampling.NEAREST)
                    canvas.paste(im,(28+110*c,22+112*j))
            for j,k in enumerate(PANEL):
                draw.text((3,60+112*j),f'{k:02d}',fill=(16,16,16))
            canvas.save(out/f'blind-{title}.png')
    save(out/'blind-key.json',keys)


def prepare(out):
    roles = read(FROZEN)['roles']
    panel = read(ATTRIBUTION/'manifest.json')
    fixed = panel['identities']
    assert fixed==read(BENCH/'manifest.json')['pairs'] and len(fixed)==12
    assert len(set(roles['fit']+roles['seen_diagnostic']))==100
    ref = read(GALLERY/'manifest.json')
    assert ref['ref_keys']==panel['ref_keys']==roles['seen_diagnostic'] and not ref['formal_reference_or_output_read']
    assert sha(GALLERY/'panel.npz')==read(GALLERY/'report.json')['panel_sha256']
    with np.load(GALLERY/'panel.npz',allow_pickle=False) as z:
        truth, labels = rgb8(z['truth'],20),z['labels']
    assert [array_hash(im) for im in truth]==ref['ref_keys'] and np.bincount(labels).tolist()==[2]*10
    assert all(sha(ASSET/name)==value for name,value in ref['feature_assets'].items())
    table = FIT80/'fit80-bpe.json'
    assert sha(table)==read(FIT80/'report.json')['fit80_sha256']
    loaded = bpe_codec.table(table)
    bank = {'reference':truth,'labels':labels}
    stream = {}
    for power in FIVE_ROUTES:
        data, rows = collect(power,fixed)
        alt, stream[str(power)] = bpe_sensitivity(power,fixed,data['bpe'],rows,loaded)
        bank.update({f'{power}_{arm}':rgb for arm,rgb in data.items()})
        bank[f'{power}_exact'] = alt
    with (out/'pixels.npz').open('xb') as file:
        np.savez_compressed(file,**bank)
    blind(out,bank)
    save(out/'binding.json',{'proposal_sha256':sha(OUT/'protocol.md'),'pixels_sha256':sha(out/'pixels.npz'),
         'all_identities':[x['identity'] for x in fixed],'references':ref['ref_keys'],'generation_sets':{str(p):60 for p in FIVE_ROUTES},
         'bpe_alternative_count':24,'blind_key_sha256':sha(out/'blind-key.json'),'streams':stream,'formal_data':False})
    print('120 primary and 24 matched exact RGB8, 20 references; opaque sheets ready.',flush=True)


def proximity(g,r,metric):
    if metric=='rms':
        return ((g[:,None,:]-r[None,:,:])**2).mean(2)**.5
    cross = kernel(g,r)
    square = kernel(g,g).diagonal()[:,None]+kernel(r,r).diagonal()[None,:]-2*cross
    return np.sqrt(np.maximum(0,square))


def describe(d, radii):
    to_ref = d.min(1)
    to_gen = d.min(0)
    hits = np.bincount(d.argmin(1),minlength=d.shape[1])
    return {'gen_to_ref':to_ref.tolist(), 'ref_to_gen':to_gen.tolist(),
            'gen_to_ref_median':float(np.median(to_ref)), 'ref_to_gen_median':float(np.median(to_gen)),
            'gen_to_ref_mean':float(to_ref.mean()),'ref_to_gen_mean':float(to_gen.mean()),
            'assigned_reference_indices':d.argmin(1).tolist(),'assigned_generated_indices':d.argmin(0).tolist(),
            'assignment_hits':hits.tolist(),'reference_assigned_count':int((hits>0).sum()),
            'assign_ties':int((np.isclose(d,to_ref[:,None],rtol=0,atol=1e-12).sum(1)>1).sum()),
            'covered':(to_gen<=radii+1e-12).tolist(),'covered_count':int((to_gen<=radii+1e-12).sum())}


def fixtures():
    prototypes = np.array([0,.2,10,10.2,20,20.2,30,30.2])[:,None]
    categories = np.repeat(np.arange(4),2)
    reference = proximity(prototypes,prototypes,'rms')
    np.fill_diagonal(reference,np.inf)
    radius = reference.min(0)
    generated = {'balanced':prototypes+.025,'duplicated':np.tile(prototypes[:2],(4,1)),
                 'class_absent':prototypes[[0,1,2,3,4,5,0,1]]}
    cases = {name:describe(proximity(g,prototypes,'rms'),radius) for name,g in generated.items()}
    assert [cases[name]['covered_count'] for name in generated]==[8,2,6]
    assert cases['duplicated']['gen_to_ref_median']==cases['class_absent']['gen_to_ref_median']==0
    assert all(cases[name]['gen_to_ref_median']<cases['balanced']['gen_to_ref_median'] for name in ('duplicated','class_absent'))
    for case in cases.values():
        case['fully_uncovered_classes'] = [int(c) for c in np.unique(categories)
            if not np.array(case['covered'])[categories==c].any()]
    assert cases['class_absent']['fully_uncovered_classes']==[3]
    assert cases['duplicated']['fully_uncovered_classes']==[1,2,3]
    return cases


def less(d):
    return int((d < -1e-12).sum())


def relative(g,b,r,labels,metric):
    dg, db = proximity(g,r,metric),proximity(b,r,metric)
    diff = dg.min(0)-db.min(0)
    classes = np.unique(labels)
    cls = np.array([diff[labels==c].mean() for c in classes])
    med_g = float(np.median(dg.min(1))-np.median(db.min(1)))
    med_r = float(np.median(dg.min(0))-np.median(db.min(0)))
    return {'reference_pair_diff':diff.tolist(),'class_pair_mean_diff':cls.tolist(),
            'reference_wins':less(diff),'reference_ties':len(diff)-less(diff)-less(-diff),
            'class_wins':less(cls),'class_ties':len(cls)-less(cls)-less(-cls),
            'gen_median_diff':med_g,'ref_median_diff':med_r,
            'majority_condition':less(diff)>=11 and less(cls)>=6 and med_g<0 and med_r<0}


def leaveouts(g,b,r,labels):
    gap = float(mmd(g,r)-mmd(b,r))
    contribution = -2*(kernel(g,r).mean(0)-kernel(b,r).mean(0))
    left, cc = {}, {}
    for name, groups, points in (('ref',np.arange(len(r)),left),('class',labels,cc)):
        for group in np.unique(groups):
            mask = groups!=group
            gg = proximity(g,r[mask],'rms')
            bg = proximity(b,r[mask],'rms')
            trimmed = float(mmd(g,r[mask])-mmd(b,r[mask]))
            # Only the cross-kernel average changes when the common gallery is trimmed.
            np.testing.assert_allclose(trimmed-gap,contribution[mask].mean()-contribution.mean(),rtol=0,atol=1e-11)
            points[str(group)] = {'gap':trimmed,'gen_to_ref_mean_diff':float(gg.min(1).mean()-bg.min(1).mean()),
                                   'ref_to_gen_mean_diff':float(gg.min(0).mean()-bg.min(0).mean())}
    return {'gap':gap, 'reference':left,'class':cc,'ref_cross_contribution':contribution.tolist(),
            'all_negative':max(d['gap'] for d in (*left.values(),*cc.values()))<0}


def diagnostic(out):
    controls = fixtures()
    binding = read(out/'binding.json')
    assert binding['proposal_sha256']==sha(OUT/'protocol.md') and not binding['formal_data']
    assert (out/'blind-observations.md').is_file() and binding['blind_key_sha256']==sha(out/'blind-key.json')
    assert binding['pixels_sha256']==sha(out/'pixels.npz')
    with np.load(out/'pixels.npz',allow_pickle=False) as z:
        pixels = {k:z[k] for k in z.files}
    lab = pixels.pop('labels')
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    model = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    with torch.inference_mode():
        feat = {k:features(v,model,processor) for k,v in pixels.items()}
    r = feat['reference']
    with np.load(PREVIOUS/'features.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(r,archive['reference'])
        for p in FIVE_ROUTES:
            np.testing.assert_array_equal(feat[f'{p}_exact'],archive[f'exact_291203_{p}'][-12:])
    for p, origin in FIVE_ROUTES.items():
        meta = read(origin/'quality.json')
        assert meta['features_sha256']==sha(origin/'features.npz')
        with np.load(origin/'features.npz',allow_pickle=False) as previous:
            np.testing.assert_array_equal(r,previous['reference'])
            for arm in ARMS:
                np.testing.assert_array_equal(feat[f'{p}_{arm}'],previous[arm])
    report = {'synthetic':controls,'primary':{},'exact_sensitivity':{},'formal_data':False,
              'binding_sha256':sha(out/'binding.json'),'blind_notes_sha256':sha(out/'blind-observations.md')}
    metrics = ('rms','kernel')
    radii = {}
    for metric in metrics:
        local = proximity(r,r,metric)
        np.fill_diagonal(local,np.inf)
        radii[metric] = local.min(0)
    report['radius_by_reference'] = {k:v.tolist() for k,v in radii.items()}
    for power in FIVE_ROUTES:
        current = {arm:feat[f'{power}_{arm}'] for arm in (*ARMS,'exact')}
        scores = {arm:float(mmd(g,r)) for arm,g in current.items()}
        profiles = {arm:{metric:describe(proximity(g,r,metric),radii[metric]) for metric in metrics} for arm,g in current.items()}
        for arm in profiles:
            profiles[arm]['distinct_rgb8'] = len({array_hash(im) for im in pixels[f'{power}_{arm}']})
        contrasts = {}
        for comparator, section in (('bpe',report['primary']),('exact',report['exact_sensitivity'])):
            for arm in ('vae','vq'):
                b,g = current[comparator],current[arm]
                differences = {metric:relative(g,b,r,lab,metric) for metric in metrics}
                stability = leaveouts(g,b,r,lab)
                contrasts[arm] = {'nearest':differences,'leaveouts':stability,'supports_majority':stability['all_negative']
                                 and all(case['majority_condition'] for case in differences.values())}
            available = (*ARMS,) if comparator=='bpe' else ('exact',)
            section[str(power)] = {'profiles':{k:profiles[k] for k in available},'mmd2':{k:scores[k] for k in available},
                                   'contrasts':contrasts.copy()}
    report['labels'] = lab.tolist()
    with (out/'features.npz').open('xb') as stream:
        np.savez_compressed(stream,**feat)
    report['features_sha256'] = sha(out/'features.npz')
    save(out/'diagnostic.json',report)
    print('Recomputed frozen DeiT and MMD, reference-space diagnostics and matched sensitivity.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','diagnostic'))
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    if args.phase=='prepare':
        fixtures()
        prepare(args.out)
    else:
        diagnostic(args.out)


if __name__=='__main__':
    main()
