"""Test channel correspondence while retaining each channel's byte marginal."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zlib

import numpy as np
import psutil
import torch

import cifar10_fm_med_spatial_permutation as common
from cifar10_fm_sample_shards import generate


ROOT = Path('tmp/2026-12-10-cifar-med-channel-alignment')
PRIOR = common.ROOT/'run-r01'
SEEDS = common.SEEDS
MAP_SEEDS = (291210519,291210520,291210521)
NEW = ('raw_independent','spatial_independent')
ARMS = ('raw_shared','spatial_shared',*NEW)
COLORS = ((0,1),(0,2),(1,2))
CONTRASTS = {'shared_med_minus_rgb':(-1,1,0,0),'independent_med_minus_rgb':(0,0,-1,1),
             'interaction':(1,-1,-1,1),'alignment_rgb':(-1,0,1,0),'alignment_med':(0,-1,0,1)}
factor,pair,med,wire = common.factor,common.pair,common.med,common.wire
READ,SAVE,SHA = common.READ,common.SAVE,common.SHA


def maps():
    return np.stack([np.random.Generator(np.random.PCG64(s)).permutation(1024).astype('<u2') for s in MAP_SEEDS])


def gather(grid, orders):
    return np.take_along_axis(grid.reshape(1024,3),orders.T,axis=0).reshape(32,32,3)


def name(arm):
    return arm.split('_')[0]


def inverse(grid, arm, backwards):
    return factor.inverse(gather(grid,backwards),name(arm))


def correlations(grid):
    vec = grid.reshape(-1,3).astype(np.float64)
    vec -= vec.mean(axis=0)
    scale = np.linalg.norm(vec,axis=0)
    return [float(vec[:,a]@vec[:,b]/(scale[a]*scale[b])) if scale[a]*scale[b] else 0. for a,b in COLORS]


def geometry(orders):
    assert orders.shape==(3,1024)
    for row in orders:
        assert np.array_equal(np.sort(row),np.arange(1024))
    same = [int(np.count_nonzero(orders[a]==orders[b])) for a,b in COLORS]
    assert all(x/1024<=.01 for x in same)
    neighbors = [common.neighbors(row) for row in orders]
    assert all(n[axis]['old_4_neighbor']/n[axis]['pairs']<=.05 for n in neighbors for axis in ('horizontal','vertical'))
    coordinate_grid = np.arange(3072).reshape(32,32,3)
    scan = med.scan(coordinate_grid)
    pixels,channels = np.divmod(scan,3)
    inside = pixels[:-1]==pixels[1:]
    origin = orders[channels,pixels]
    local = (origin[:-1]==origin[1:])&inside
    return {'pairwise_source_pixel_matches':same,'pixels':1024,'neighbors':neighbors,
            'same_destination_pixel_channel_edges':int(inside.sum()),'same_source_at_within_pixel_edges':int(local.sum())}


def state_archive(seed,arm):
    return PRIOR/'train'/f'{seed}-{name(arm)}_perm.pt'


def prepare(out):
    old,shared,shared_back = common.locked(PRIOR)
    stats = READ(PRIOR/'report.json')
    assert not stats['formal_or_sealed_read'] and stats['lock_sha256']==SHA(PRIOR/'lock.json')
    assert all(x['complete'] for x in stats['panels'].values())
    orders = maps()
    np.testing.assert_array_equal(orders[0],shared)
    back = np.argsort(orders,axis=1)
    np.testing.assert_array_equal(np.take_along_axis(orders,back,axis=1),np.broadcast_to(np.arange(1024),orders.shape))
    np.testing.assert_array_equal(np.take_along_axis(back,orders,axis=1),np.broadcast_to(np.arange(1024),orders.shape))
    summary = {'shared':geometry_summary_shared(shared),'independent':geometry(orders)}
    proto,_,_ = factor.roles()
    images,natural = factor.domain_data(proto)
    assert proto['fit']==old['fit'] and proto['reference']==old['reference']
    training,correlation_rows = {},{}
    with np.load(PRIOR/'domains.npz',allow_pickle=False) as f:
        for role,rgb in images.items():
            correlation_rows[role] = {}
            for arm in NEW:
                mixed,rows = [],[]
                for original,x,y in zip(rgb,natural[role,name(arm)],f[f'{role}_{name(arm)}_perm'],strict=True):
                    domain = med.offset_inverse(x,32,32)
                    aligned = med.offset_inverse(y,32,32)
                    disrupted = gather(domain,orders)
                    np.testing.assert_array_equal(aligned,common.gather(domain,shared))
                    np.testing.assert_array_equal(common.marginal(domain),common.marginal(disrupted))
                    np.testing.assert_array_equal(inverse(disrupted,arm,back),original)
                    stream = med.scan(disrupted)
                    assert stream.shape==(3072,) and stream.dtype==np.uint8
                    rows.append({'shared_pearson':correlations(aligned),'independent_pearson':correlations(disrupted),
                                 'same_output_triplet_rate':float(np.all(aligned==disrupted,axis=2).mean())})
                    mixed.append(stream)
                training[f'{role}_{arm}'] = np.stack(mixed)
                correlation_rows[role][arm] = rows
        verified = {}
        sources = [Path(__file__),Path(common.__file__),Path(factor.__file__),Path(pair.flow.__file__),ROOT/'protocol.md',
            PRIOR/'lock.json',PRIOR/'report.json',PRIOR/'domains.npz',PRIOR/'permutation.npy',factor.low/'inputs.npz']
        for seed in SEEDS:
            for arm in NEW:
                source = state_archive(seed,arm)
                receipt = READ(source.with_suffix('.json'))
                state = torch.load(source,map_location='cpu',weights_only=True)
                assert receipt['checkpoint_sha256']==SHA(source) and receipt['lock_sha256']==SHA(PRIOR/'lock.json')
                assert state['seed']==seed and state['device']=='cpu'
                assert pair.old_high.same_trace(receipt['trace'],state['trace'])
                paid,rng = pair.trace_check(state['trace'],seed,f[f'fit_{name(arm)}_perm'],256)
                assert state['total']==paid==68_835_999_744 and len(state['trace'])==212 and torch.equal(rng,state['rng'])
                pair.old_high.verify_optimizer(state,pair.NATIVE_ENDPOINT(256))
                sources.extend((source,source.with_suffix('.json')))
                verified[f'{seed}-{name(arm)}'] = {'sha256':SHA(source),'initial':state['initial'],'flop':paid}
                for panel,keys in old['panels'].items():
                    _,count = common.read_generated(PRIOR,old,shared_back,panel,seed,name(arm)+'_perm',keys)
                    assert count==12
                    file = PRIOR/panel/f'{seed}-{name(arm)}_perm.npz'
                    sources.extend((file,file.with_suffix('.json')))
            assert verified[f'{seed}-raw']['initial']==verified[f'{seed}-spatial']['initial']
    out.mkdir(exist_ok=False)
    np.save(out/'maps.npy',orders,allow_pickle=False)
    np.savez_compressed(out/'domains.npz',**training)
    SAVE(out/'geometry.json',{'geometry':summary,'per_image_input':correlation_rows,'verified_histogram_inverse_pairs':200,
        'maps_sha256':SHA(out/'maps.npy')})
    SAVE(out/'lock.json',{'sources':{str(f):SHA(f) for f in sources},'fit':old['fit'],'reference':old['reference'],
        'labels':old['labels'],'panels':old['panels'],'model_assets':old['model_assets'],'verified':verified,
        'maps_sha256':SHA(out/'maps.npy'),'domains_sha256':SHA(out/'domains.npz'),'geometry_sha256':SHA(out/'geometry.json'),
        'formal_or_sealed_read':False})
    print('verified synchronized archives and frozen independent maps',summary['independent'],flush=True)


def geometry_summary_shared(order):
    return {'pairwise_source_pixel_matches':[1024]*3,'pixels':1024,
            'neighbors':[common.neighbors(order)]*3,'same_destination_pixel_channel_edges':2048,
            'same_source_at_within_pixel_edges':2048}


def locked(out):
    lock = READ(out/'lock.json')
    assert not lock['formal_or_sealed_read'] and all(SHA(Path(f))==h for f,h in lock['sources'].items())
    for name in ('maps','domains','geometry'):
        suffix = {'maps':'npy','domains':'npz','geometry':'json'}[name]
        assert SHA(out/f'{name}.{suffix}')==lock[name+'_sha256']
    orders = np.load(out/'maps.npy',allow_pickle=False)
    np.testing.assert_array_equal(orders,maps())
    return lock,orders,np.argsort(orders,axis=1)


def train(out):
    lock,_,_ = locked(out)
    assert psutil.virtual_memory().available>=2**31
    (out/'train').mkdir()
    with np.load(out/'domains.npz',allow_pickle=False) as f:
        data = {a:f[f'fit_{a}'] for a in NEW}
    for seed in SEEDS:
        for arm in NEW if seed==SEEDS[0] else NEW[::-1]:
            source = READ(state_archive(seed,arm).with_suffix('.json'))
            capture = {}
            _,initial,trace,work,seconds,_,_ = pair.flow.train(data[arm],256,256,torch.device('cpu'),2**36,seed=seed,
                capture=capture,schedule=map(np.array,pair.base.batches(seed,80)),step_noise=lambda i:pair.old_high.noise_seed(seed,i))
            assert work==68_835_999_744 and len(trace)==212 and initial==source['initial']
            actual,rng = pair.trace_check(trace,seed,data[arm],256)
            assert actual==work and torch.equal(capture['rng'],rng)
            notes = lambda t:[{k:x[k] for k in pair.old_high.WORK_KEYS} for x in t]
            assert pair.old_high.same_trace(notes(trace),notes(source['trace']))
            pair.old_high.verify_optimizer(capture,pair.NATIVE_ENDPOINT(256))
            f = out/'train'/f'{seed}-{arm}.pt'
            torch.save(capture,f)
            SAVE(f.with_suffix('.json'),{'seed':seed,'arm':arm,'initial':initial,'steps':len(trace),'trace':trace,
                'work':work,'seconds':seconds,'checkpoint_sha256':SHA(f),'maps_sha256':lock['maps_sha256']})
            print('trained',seed,arm,len(trace),work,flush=True)


def sample(out):
    lock,orders,backwards = locked(out)
    for panel,keys in lock['panels'].items():
        (out/panel).mkdir()
        for seed in SEEDS:
            for arm in NEW:
                f = out/'train'/f'{seed}-{arm}.pt'
                record = READ(f.with_suffix('.json'))
                assert SHA(f)==record['checkpoint_sha256'] and record['maps_sha256']==lock['maps_sha256']
                state = torch.load(f,map_location='cpu',weights_only=True)
                model = pair.NATIVE_ENDPOINT(256).eval()
                model.load_state_dict(state['model'],strict=True)
                content,rows = {},[]
                for i,key in enumerate(keys):
                    times = {}
                    status,ids,free,grid = generate(model,pair.base.BYTE_WORDS,None,[key],timings=times)[0]
                    result = key|status|{'timing':times}
                    content[f'ids_{i:02d}'],content[f'free_{i:02d}'] = ids,free
                    if status['failure'] is None:
                        rgb = inverse(grid,arm,backwards)
                        recovered = med.scan(gather(factor.forward(rgb,name(arm)),orders))
                        if len(ids)!=3072 or not (np.array_equal(ids,free) and np.array_equal(ids,recovered)):
                            result['failure'] = 'invalid original byte count or inverse round trip'
                        else:
                            content[f'rgb_{i:02d}'] = rgb
                            result['rgb_sha256'] = med.hash_array(rgb)
                    rows.append(result)
                target = out/panel/f'{seed}-{arm}.npz'
                np.savez_compressed(target,**content)
                SAVE(target.with_suffix('.json'),{'seed':seed,'arm':arm,'attempted':12,'steps':16,'rows':rows,
                    'sha256':SHA(target),'checkpoint_sha256':SHA(f),'maps_sha256':lock['maps_sha256']})
                print('sample',panel,seed,arm,sum(x['failure'] is None for x in rows),'/12',flush=True)


def read_new(out,lock,back,panel,seed,arm,keys):
    path = out/panel/f'{seed}-{arm}.npz'
    meta = READ(path.with_suffix('.json'))
    assert meta['sha256']==SHA(path) and meta['maps_sha256']==lock['maps_sha256'] and meta['steps']==16
    assert meta['checkpoint_sha256']==SHA(out/'train'/f'{seed}-{arm}.pt')
    rows = meta['rows']
    assert len(rows)==meta['attempted']==12 and all(all(row[k]==v for k,v in key.items()) for row,key in zip(rows,keys,strict=True))
    images = []
    with np.load(path,allow_pickle=False) as f:
        for i,row in enumerate(rows):
            if row['failure'] is not None:
                continue
            rgb,ids = f[f'rgb_{i:02d}'],f[f'ids_{i:02d}']
            assert row['rgb_sha256']==med.hash_array(rgb) and len(ids)==row['free_bytes']==3072
            np.testing.assert_array_equal(ids,f[f'free_{i:02d}'])
            np.testing.assert_array_equal(inverse(med.offset_inverse(ids.astype(np.uint8),32,32),arm,back),rgb)
            images.append(rgb)
    return np.stack(images) if len(images)==12 else None,len(images)


def contrast(draws):
    t = np.stack([np.stack([draws[s][a] for a in ARMS]) for s in SEEDS])
    effects = {}
    for key,weight in CONTRASTS.items():
        by_seed = np.asarray(weight)@t
        pooled = by_seed.mean(axis=0)
        effects[key] = {'by_seed':{s:pair.base.summarize(float(row[0]),row[1:]) for s,row in zip(SEEDS,by_seed,strict=True)},
                        'mean':pair.base.summarize(float(pooled[0]),pooled[1:])}
    return effects


def decision(panels):
    if not all(p['complete'] for p in panels.values()):
        return 'incomplete'
    a,b = (panels[key]['mmd2']['interaction'] for key in ('main','supplement'))
    aa,bb = ([v['estimate'] for v in p['by_seed'].values()] for p in (a,b))
    lo,hi = a['mean']['conditional_95_basic']
    if min(aa)>=.1 and lo>0 and min(bb)>0:
        return 'independent maps weaken MED advantage'
    if max(aa)<=-.1 and hi<0 and max(bb)<0:
        return 'independent maps increase MED advantage'
    if all(abs(v)<=.25 for v in aa+bb+a['mean']['conditional_95_basic']+b['mean']['conditional_95_basic']):
        return 'near-equivalent under frozen margin'
    return 'unresolved'


def score(out):
    lock,orders,backwards = locked(out)
    old,shared,old_back = common.locked(PRIOR)
    metric = pair.base.metric
    assets = metric.cover.ASSET
    assert all(SHA(assets/k)==v for k,v in lock['model_assets'].items())
    model = metric.ViTForImageClassification.from_pretrained(str(assets),local_files_only=True).eval()
    processor = metric.ViTImageProcessor.from_pretrained(str(assets),local_files_only=True)
    with np.load(factor.low/'inputs.npz',allow_pickle=False) as f:
        reference = f['reference']
    assert list(map(med.hash_array,reference))==lock['reference']
    ref_features = metric.cover.features(reference,model,processor)
    labels = np.asarray(lock['labels'])
    ref_metrics = np.column_stack((factor.gradients(reference),np.asarray([correlations(x) for x in reference])))
    panels = {}
    for panel,keys in lock['panels'].items():
        rng = np.random.default_rng(291203263+(panel=='supplement'))
        g = np.vstack((np.ones(12),metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)))
        r = np.vstack((np.ones(20),metric.frequencies(rng,labels,1999)))
        reference_means = r@ref_metrics/r.sum(axis=1,keepdims=True)
        feature,counts,quality,diagnostics,pearson = {},{},{},{},{}
        for seed in SEEDS:
            quality[seed],diagnostics[seed],pearson[seed] = {},{},{}
            for arm in ARMS:
                if arm in NEW:
                    rgb,n = read_new(out,lock,backwards,panel,seed,arm,keys)
                else:
                    rgb,n = common.read_generated(PRIOR,old,old_back,panel,seed,name(arm)+'_perm',keys)
                counts[f'{seed}-{arm}'] = {'valid':n,'attempted':12}
                if n!=12:
                    continue
                f = metric.cover.features(rgb,model,processor)
                feature[f'{seed}_{arm}'] = f
                quality[seed][arm] = metric.Decomposition(f,ref_features,ref_features).evaluate(g,r,unbiased=True)[:,0]
                physical = np.asarray([correlations(x) for x in rgb])
                means = g@np.column_stack((factor.gradients(rgb),physical))/g.sum(axis=1,keepdims=True)
                diagnostics[seed][arm] = np.abs(means-reference_means)
                mapping = orders if arm in NEW else np.broadcast_to(shared,(3,1024))
                native = [correlations(gather(factor.forward(x,name(arm)),mapping)) for x in rgb]
                pearson[seed][arm] = {'model_domain':native,'rgb':physical.tolist()}
        target = out/f'features-{panel}.npz'
        np.savez_compressed(target,reference=ref_features,labels=labels,**feature)
        whole = all(x['valid']==12 for x in counts.values())
        panels[panel] = {'complete':whole,'counts':counts,'features_sha256':SHA(target),'generated_pearson':pearson,
                         'reference_gradient_and_pearson':reference_means[0].tolist()}
        if whole:
            labels_metric = ('horizontal','vertical','red-green','red-blue','green-blue')
            panels[panel].update({'mmd2':contrast(quality),'points':{s:{k:float(v[0]) for k,v in c.items()} for s,c in quality.items()},
                'rgb_diagnostics':{key:contrast({s:{a:x[:,j] for a,x in v.items()} for s,v in diagnostics.items()})
                                   for j,key in enumerate(labels_metric)}})
        print('score',panel,whole,flush=True)
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'panels':panels,'decision':decision(panels),
                           'formal_or_sealed_read':False})


def mosaic(out):
    lock,orders,_ = locked(out)
    common_map = np.broadcast_to(orders[0],orders.shape)
    source = med.MOSAIC/'objects/input-256.npy'
    history = READ(med.MOSAIC/'report.json')
    manifest = READ(med.MOSAIC/'manifest.json')
    assert history['original_object_sha256']==SHA(source) and not history['formal_data_read'] and not manifest['formal_data_read']
    assert [[lock['fit'][i] for i in band] for band in manifest['layout']]==manifest['fit_hashes']
    rgb = np.load(source,allow_pickle=False)
    assert rgb.shape==(256,256,3) and rgb.dtype==np.uint8
    folder = out/'codec'
    folder.mkdir()
    coords = med.frame_regions(256,256,'tile')
    cells = {}
    for arm in ('raw','spatial'):
        side,model,_ = common.old_wire(arm)
        hasher = sha256(side.read_bytes()).digest()
        cells[arm] = {}
        for layout,order in (('shared',common_map),('independent',orders)):
            transformed,rows = [],[]
            path = folder/f'mosaic-256-{arm}-{layout}.mca'
            with path.open('xb') as f:
                f.write(wire.HEADER.pack(b'MCA1',256,256,1,('raw','spatial').index(arm),0,hasher))
                for y,x,h,w in coords:
                    patch = rgb[y:y+h,x:x+w]
                    assert med.hash_array(patch)==manifest['fit_hashes'][y//32][x//32]
                    grid = factor.forward(patch,arm)
                    shuffled = gather(grid,order)
                    np.testing.assert_array_equal(common.marginal(shuffled),common.marginal(grid))
                    stream = med.scan(shuffled)
                    payload,bits = wire.ac.arithmetic_encode(stream,model)
                    f.write(wire.RECORD.pack(len(payload),bits,zlib.crc32(patch.tobytes()))+payload)
                    counter = np.bincount(stream,minlength=256)
                    ideal = -np.dot(counter,np.log2(model.freq.astype(np.float64)/wire.TOTAL))
                    rows.append({'payload_bytes':len(payload),'arithmetic_bits':bits,'ideal_bits':float(ideal),
                                 'counts_sha256':sha256(counter.astype('<u4').tobytes()).hexdigest()})
                    transformed.append(stream)
            readback = BytesIO(path.read_bytes())
            expected = (b'MCA1',256,256,1,('raw','spatial').index(arm),0,hasher)
            assert wire.HEADER.unpack(wire.read_exact(readback,wire.HEADER.size))==expected
            back = np.argsort(order,axis=1)
            reconstructed = np.empty_like(rgb)
            for index,(y,x,h,w) in enumerate(coords):
                count,bits,crc = wire.RECORD.unpack(wire.read_exact(readback,wire.RECORD.size))
                payload = wire.read_exact(readback,count)
                values,ids = wire.ac.arithmetic_decode(payload,model,pair.base.BYTE_WORDS,3072)
                patch = inverse(med.offset_inverse(np.frombuffer(values,dtype=np.uint8),h,w),arm,back)
                assert zlib.crc32(patch.tobytes())==crc and wire.ac.arithmetic_encode(ids,model)==(payload,bits)
                np.testing.assert_array_equal(ids,transformed[index])
                reconstructed[y:y+h,x:x+w] = patch
            assert not readback.read(1)
            np.testing.assert_array_equal(reconstructed,rgb)
            cells[arm][layout] = {'archive':str(path),'sha256':SHA(path),'bytes':path.stat().st_size,
                'probability_side_bytes':side.stat().st_size,'rows':rows}
        a,b = (cells[arm][k]['rows'] for k in ('shared','independent'))
        assert all(x['counts_sha256']==y['counts_sha256'] and x['ideal_bits']==y['ideal_bits'] for x,y in zip(a,b,strict=True))
        print('256 blocks',arm,len(coords),flush=True)
    SAVE(out/'codec.json',{'source_sha256':SHA(source),'source_rgb_sha256':med.hash_array(rgb),'cells':cells,
        'maps_blob_bytes':(out/'maps.npy').stat().st_size,'common_map_blob_bytes':(PRIOR/'permutation.npy').stat().st_size,
        'side_retrained':False,'formal_or_sealed_read':False})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','train','sample','score','mosaic'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {'prepare':prepare,'train':train,'sample':sample,'score':score,'mosaic':mosaic}[args.phase](args.out)
