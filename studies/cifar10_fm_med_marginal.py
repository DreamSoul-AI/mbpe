"""Read natural generation and two offline marginal controls as complete RGB8."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zlib

import numpy as np
import psutil
import torch

import cifar10_fm_med_spatial_permutation as prior
from cifar10_fm_med_channel_alignment import correlations


ROOT = Path('tmp/2026-12-10-cifar-med-marginal')
SOURCE = prior.ROOT/'run-r01'
factor,pair,med,wire = prior.factor,prior.pair,prior.med,prior.wire
READ,SAVE,SHA = prior.READ,prior.SAVE,prior.SHA
SEEDS = prior.SEEDS
ARMS = ('raw','spatial')
MODES = ('natural','shuffle','iid')
ROOT_SEED = 291210704
DIRECT = 'iid_med_direct'
GROUPS = tuple(f'{arm}_{mode}' for arm in ARMS for mode in MODES)+(DIRECT,)
METRICS = ('horizontal','vertical','low_frequency','red-green','red-blue','green-blue')


def fit_counts():
    proto = pair.base.locked(factor.low)
    with np.load(factor.low/'inputs.npz',allow_pickle=False) as data:
        raw = data['raw_fit']
    assert raw.shape==(80,3072) and raw.dtype==np.uint8
    rgb = [med.offset_inverse(row,32,32) for row in raw]
    assert list(map(med.hash_array,rgb))==proto['fit'] and len(set(proto['fit']+proto['reference']))==100
    result = {}
    for arm in ARMS:
        domain = np.stack([factor.forward(x,arm) for x in rgb]).reshape(-1,3)
        result[arm] = np.stack([np.bincount(domain[:,c],minlength=256) for c in range(3)])
        assert np.array_equal(result[arm].sum(axis=1),np.full(3,81920))
    return result,proto


def random_stream(flow_seed, channel, iid=False):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([ROOT_SEED+iid,flow_seed,channel])))


def shuffled(grid, flow_seed):
    source = grid.reshape(1024,3)
    output = np.empty_like(source)
    for channel in range(3):
        order = random_stream(flow_seed,channel).permutation(1024)
        output[:,channel] = source[order,channel]
        np.testing.assert_array_equal(output[np.argsort(order),channel],source[:,channel])
    result = output.reshape(32,32,3)
    np.testing.assert_array_equal(prior.marginal(result),prior.marginal(grid))
    return result


def independent(counts, flow_seed):
    choices = []
    for channel,c in enumerate(counts):
        draw = random_stream(flow_seed,channel,iid=True).integers(81920,size=1024)
        values = np.searchsorted(np.cumsum(c),draw,side='right')
        assert np.all(c[values]>0)
        choices.append(values)
    return np.column_stack(choices).astype(np.uint8).reshape(32,32,3)


def prepare(out):
    old,_,_ = prior.locked(SOURCE)
    counts,proto = fit_counts()
    assert old['fit']==proto['fit'] and old['reference']==proto['reference']
    assert len(old['panels'])==2 and old['panels']['main']==proto['identity']
    assert len({d['flow_seed'] for source in old['panels'].values() for d in source})==24
    sources = [Path(__file__),Path(factor.__file__),Path(prior.__file__),ROOT/'protocol.md',SOURCE/'lock.json',
               factor.low/'inputs.npz',factor.low/'protocol.json']
    for arm in ARMS:
        side,_,_ = prior.old_wire(arm)
        sources.append(side)
    reused = {}
    for name,identities in old['panels'].items():
        reused[name] = {}
        for seed in SEEDS:
            for arm in ARMS:
                path,archived = prior.old_cell(name,seed,arm)
                pixels,valid,receipt = factor.load_pixels(path,name,seed,arm,identities,archived=archived)
                assert valid==12 and len(pixels)==12
                source_weight = prior.source_state(seed,arm)
                train_receipt = READ(source_weight.with_suffix('.json'))
                assert train_receipt['checkpoint_sha256']==SHA(source_weight)
                assert old['verified_anchors'][f'{seed}-{arm}']['checkpoint_sha256']==SHA(source_weight)
                if not archived or name=='supplement':
                    assert receipt['checkpoint_sha256']==SHA(source_weight)
                reused[name][f'{seed}-{arm}'] = {'path':str(path),'sha256':SHA(path),'archived':archived,
                    'seed':seed,'arm':arm,'checkpoint_sha256':SHA(source_weight)}
                sources.extend((path,path.with_suffix('.json'),source_weight,source_weight.with_suffix('.json')))
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'fit-counts.npz',**counts)
    SAVE(out/'lock.json',{'sources':{str(f):SHA(f) for f in sources},'fit':old['fit'],'reference':old['reference'],
        'labels':old['labels'],'panels':old['panels'],'feature_assets':old['model_assets'],'reused':reused,
        'counts_sha256':SHA(out/'fit-counts.npz'),'random_root':ROOT_SEED,'training_updates':0,
        'sampling_model_calls':0,'formal_or_sealed_read':False})
    print('frozen 80-only byte marginals and 96 natural streams',flush=True)


def locked(out):
    lock = READ(out/'lock.json')
    assert not lock['formal_or_sealed_read'] and all(SHA(Path(f))==h for f,h in lock['sources'].items())
    assert SHA(out/'fit-counts.npz')==lock['counts_sha256'] and lock['random_root']==ROOT_SEED
    return lock


def packet(path, arm, mode, ids, rgb, probability):
    side,table,_ = probability
    digest = sha256(side.read_bytes()).digest()
    payload,bits = wire.ac.arithmetic_encode(ids,table)
    header = (b'MMC1',32,32,MODES.index(mode),ARMS.index(arm),0,digest)
    path.write_bytes(wire.HEADER.pack(*header)+wire.RECORD.pack(len(payload),bits,zlib.crc32(rgb.tobytes()))+payload)
    stream = BytesIO(path.read_bytes())
    assert wire.HEADER.unpack(wire.read_exact(stream,wire.HEADER.size))==header
    length,nbits,crc=wire.RECORD.unpack(wire.read_exact(stream,wire.RECORD.size))
    exact = wire.read_exact(stream,length)
    arr,decoded = wire.ac.arithmetic_decode(exact,table,pair.base.BYTE_WORDS,3072)
    restored = factor.inverse(med.offset_inverse(np.frombuffer(arr,dtype=np.uint8),32,32),arm)
    np.testing.assert_array_equal(ids,decoded)
    np.testing.assert_array_equal(rgb,restored)
    assert wire.ac.arithmetic_encode(decoded,table)==(exact,nbits) and zlib.crc32(restored.tobytes())==crc and not stream.read(1)
    counts = np.bincount(ids,minlength=256)
    ideal = -np.dot(counts,np.log2(table.freq.astype(np.float64)/wire.TOTAL))
    return {'path':str(path),'sha256':SHA(path),'bytes':path.stat().st_size,'ideal_bits':float(ideal),'arithmetic_bits':bits,
            'frequency_side_bytes':side.stat().st_size,'histogram_sha256':sha256(counts.astype('<u4').tobytes()).hexdigest()}


def group_file(out,panel,stem,arm,mode,keys,grids,probability):
    output,rows = {},[]
    for i,(key,grid) in enumerate(zip(keys,grids,strict=True)):
        ids = med.scan(grid)
        assert ids.dtype==np.uint8 and ids.shape==(3072,)
        rgb = factor.inverse(grid,arm)
        np.testing.assert_array_equal(factor.forward(rgb,arm),grid)
        output[f'ids_{i:02d}'],output[f'rgb_{i:02d}'] = ids,rgb
        crc = packet(out/'codec'/f'{panel}-{stem}-{i:02d}.mmb',arm,mode,ids,rgb,probability)
        row = key|{'failure':None,'rgb_sha256':med.hash_array(rgb),'packet':crc,
                   'channel_histogram_sha256':sha256(prior.marginal(grid).astype('<u4').tobytes()).hexdigest()}
        if arm=='spatial' and mode=='iid':
            output[f'direct_{i:02d}'] = grid
            row['direct_sha256'] = med.hash_array(grid)
        rows.append(row)
    path = out/panel/f'{stem}.npz'
    np.savez_compressed(path,**output)
    SAVE(path.with_suffix('.json'),{'arm':arm,'mode':mode,'attempted':12,'rows':rows,'sha256':SHA(path)})
    return rows


def run(out):
    lock = locked(out)
    (out/'codec').mkdir()
    probabilities = {arm:prior.old_wire(arm) for arm in ARMS}
    ledger = {}
    with np.load(out/'fit-counts.npz',allow_pickle=False) as f:
        counts = {arm:f[arm] for arm in ARMS}
    for panel,keys in lock['panels'].items():
        (out/panel).mkdir()
        entries = {}
        for arm in ARMS:
            draws = [independent(counts[arm],k['flow_seed']) for k in keys]
            entries[f'iid-{arm}'] = group_file(out,panel,f'iid-{arm}',arm,'iid',keys,draws,probabilities[arm])
        for seed in SEEDS:
            for arm in ARMS:
                anchor = lock['reused'][panel][f'{seed}-{arm}']
                path = Path(anchor['path'])
                assert SHA(path)==anchor['sha256']
                rgb,valid,_ = factor.load_pixels(path,panel,seed,arm,keys,archived=anchor['archived'])
                assert valid==12
                with np.load(path,allow_pickle=False) as f:
                    maps = [med.offset_inverse(f[f'ids_{i:02d}'].astype(np.uint8),32,32) for i in range(12)]
                for grid,image in zip(maps,rgb,strict=True):
                    np.testing.assert_array_equal(factor.inverse(grid,arm),image)
                perm = [shuffled(grid,key['flow_seed']) for grid,key in zip(maps,keys,strict=True)]
                for mode,grids in (('natural',maps),('shuffle',perm)):
                    stem = f'{seed}-{arm}-{mode}'
                    entries[stem] = group_file(out,panel,stem,arm,mode,keys,grids,probabilities[arm])
                a,b = (entries[f'{seed}-{arm}-{mode}'] for mode in ('natural','shuffle'))
                assert all(x['channel_histogram_sha256']==y['channel_histogram_sha256'] and
                           x['packet']['histogram_sha256']==y['packet']['histogram_sha256'] and
                           x['packet']['ideal_bits']==y['packet']['ideal_bits'] for x,y in zip(a,b,strict=True))
        ledger[panel] = {stem:{'images':len(rows),'physical_bytes':sum(r['packet']['bytes'] for r in rows),
                        'arithmetic_bits':sum(r['packet']['arithmetic_bits'] for r in rows),
                        'ideal_bits':sum(r['packet']['ideal_bits'] for r in rows)} for stem,rows in entries.items()}
        print('materialized',panel,len(entries)*12,'true RGB8 frames including reused natural',flush=True)
    SAVE(out/'codec.json',{'panels':ledger,'training_updates':0,'sampling_model_calls':0,
                           'formal_or_sealed_read':False,'counts_sha256':lock['counts_sha256']})


def read_group(out,panel,stem,keys):
    file = out/panel/f'{stem}.npz'
    meta = READ(file.with_suffix('.json'))
    rows = meta['rows']
    assert len(rows)==meta['attempted']==12 and SHA(file)==meta['sha256']
    assert all(all(r[k]==v for k,v in key.items()) for r,key in zip(rows,keys,strict=True))
    assert all(r['failure'] is None for r in rows)
    with np.load(file,allow_pickle=False) as f:
        images = np.stack([f[f'rgb_{i:02d}'] for i in range(12)])
        other = np.stack([f[f'direct_{i:02d}'] for i in range(12)]) if stem=='iid-spatial' else None
        for i,(rgb,row) in enumerate(zip(images,rows,strict=True)):
            ids = f[f'ids_{i:02d}']
            assert ids.shape==(3072,) and row['rgb_sha256']==med.hash_array(rgb)
            np.testing.assert_array_equal(factor.inverse(med.offset_inverse(ids,32,32),meta['arm']),rgb)
            if other is not None:
                assert row['direct_sha256']==med.hash_array(other[i])
                np.testing.assert_array_equal(med.scan(other[i]),ids)
    return images,other


def physical(images):
    f = np.fft.fftfreq(32)
    low = (np.abs(f)[:,None]<=.125)&(np.abs(f)[None,:]<=.125)
    low[0,0] = False
    spec = np.abs(np.fft.fft2(images.astype(np.float64),axes=(1,2)))**2
    spec[:,0,0] = 0
    energy = spec.sum(axis=(1,2,3))
    retained = np.divide(spec[:,low].sum(axis=(1,2)),energy,out=np.zeros(len(images)),where=energy>0)
    return np.column_stack((factor.gradients(images),retained,np.asarray([correlations(x) for x in images])))


def contrasts(draws, metric):
    def arm(a,m):
        return f'{a}_{m}'

    effects = {}
    for mode in MODES:
        effects[f'{mode}:med-rgb'] = {arm('spatial',mode):1,arm('raw',mode):-1}
    for control in ('shuffle','iid'):
        for name in ARMS:
            effects[f'{name}:{control}-natural'] = {arm(name,control):1,arm(name,'natural'):-1}
        effects[f'{control}:change_med_gap'] = {arm('spatial',control):1,arm('raw',control):-1,
                                               arm('spatial','natural'):-1,arm('raw','natural'):1}
    effects['iid-med:inverse-direct'] = {'spatial_iid':1,DIRECT:-1}
    results = {}
    for label,weights in effects.items():
        values = np.stack([sum(draws[s][g] * w for g,w in weights.items()) for s in SEEDS])
        mean = values.mean(axis=0)
        results[label] = {'by_seed':{s:pair.base.summarize(float(v[0]),v[1:]) for s,v in zip(SEEDS,values,strict=True)},
                          'mean':pair.base.summarize(float(mean[0]),mean[1:]),'metric':metric}
    return results


def decide(panels,key):
    a,b = (panels[n]['mmd2'][key] for n in ('main','supplement'))
    pa,pb = ([v['estimate'] for v in x['by_seed'].values()] for x in (a,b))
    lo,hi = a['mean']['conditional_95_basic']
    if min(pa)>=.1 and lo>0 and min(pb)>0:
        return 'higher'
    if max(pa)<=-.1 and hi<0 and max(pb)<0:
        return 'lower'
    if all(abs(v)<=.25 for v in pa+pb+a['mean']['conditional_95_basic']+b['mean']['conditional_95_basic']):
        return 'near-equivalent'
    return 'unresolved'


def score(out):
    lock = locked(out)
    metric = pair.base.metric
    assets = metric.cover.ASSET
    assert all(SHA(assets/k)==v for k,v in lock['feature_assets'].items())
    model = metric.ViTForImageClassification.from_pretrained(str(assets),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(assets),local_files_only=True)
    with np.load(factor.low/'inputs.npz',allow_pickle=False) as f:
        ref = f['reference']
    assert list(map(med.hash_array,ref))==lock['reference']
    ref_features = metric.cover.features(ref,model,proc)
    ref_stats = physical(ref)
    labels = np.asarray(lock['labels'])
    panels = {}
    for panel,keys in lock['panels'].items():
        rng = np.random.default_rng(291203263+(panel=='supplement'))
        g = np.vstack((np.ones(12),metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)))
        r = np.vstack((np.ones(20),metric.frequencies(rng,labels,1999)))
        ref_means = r@ref_stats/r.sum(axis=1,keepdims=True)
        features,stats,physical_points = {},{},{}

        def add(stem,images):
            features[stem] = metric.cover.features(images,model,proc)
            values = physical(images)
            stats[stem] = g@values/g.sum(axis=1,keepdims=True)
            physical_points[stem] = values.tolist()

        for arm in ARMS:
            images,direct = read_group(out,panel,f'iid-{arm}',keys)
            add(f'{arm}_iid',images)
            if direct is not None:
                add(DIRECT,direct)
        for seed in SEEDS:
            for arm in ARMS:
                for m in MODES[:2]:
                    source,_ = read_group(out,panel,f'{seed}-{arm}-{m}',keys)
                    add(f'{seed}_{arm}_{m}',source)
        quality = {key:metric.Decomposition(f,ref_features,ref_features).evaluate(g,r,unbiased=True)[:,0]
                   for key,f in features.items()}
        def by_seed(values):
            return {s:{k:values[k if k.endswith('_iid') or k==DIRECT else f'{s}_{k}'] for k in GROUPS} for s in SEEDS}

        metrics = {key:contrasts(by_seed({k:v[:,idx] for k,v in stats.items()}),key) for idx,key in enumerate(METRICS)}
        gaps = {key:contrasts(by_seed({k:np.abs(v[:,idx]-ref_means[:,idx]) for k,v in stats.items()}),key)
                for idx,key in enumerate(METRICS)}
        artifact = out/f'features-{panel}.npz'
        np.savez_compressed(artifact,reference=ref_features,labels=labels,**features)
        panels[panel] = {'mmd2':contrasts(by_seed(quality),'mmd2'),'physical':metrics,'gap_to_reference':gaps,
             'all_points_mmd2':{k:float(v[0]) for k,v in quality.items()},'rgb_physical_means':{k:v[0].tolist() for k,v in stats.items()},
             'rgb_physical_per_image':physical_points,'reference_physical_mean':ref_means[0].tolist(),'features_sha256':SHA(artifact),
             'all_output_frames_verified':True}
        print('scored',panel,flush=True)
    keys = ('shuffle:med-rgb','iid:med-rgb','raw:shuffle-natural','spatial:shuffle-natural','raw:iid-natural',
            'spatial:iid-natural','shuffle:change_med_gap','iid:change_med_gap','iid-med:inverse-direct')
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'codec_sha256':SHA(out/'codec.json'),'panels':panels,
          'decisions':{key:decide(panels,key) for key in keys},'iid_reused_across_seeds':True,
          'training_updates':0,'sampling_model_calls':0,'formal_or_sealed_read':False})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','run','score'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {'prepare':prepare,'run':run,'score':score}[args.phase](args.out)
