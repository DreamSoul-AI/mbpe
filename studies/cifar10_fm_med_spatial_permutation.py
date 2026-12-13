"""Test whether destroying spatial locality alters the MED generation advantage."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import zlib

import numpy as np
import psutil
import torch

import cifar10_fm_med_color_space as factor
from cifar10_fm_sample_shards import generate


ROOT = Path('tmp/2026-12-10-cifar-med-spatial-permutation')
PRIOR = factor.ROOT/'run-r02'
SEED = 291210519
SIDE = 32
ARMS = ('raw','spatial','raw_perm','spatial_perm')
NEW = ARMS[2:]
READ, SAVE, SHA = factor.READ, factor.SAVE, factor.SHA
med, wire, pair = factor.med, factor.wire, factor.pair
SEEDS = factor.SEEDS
CONTRASTS = {'natural_med_minus_raw':(-1,1,0,0),'permuted_med_minus_raw':(0,0,-1,1),
             'interaction':(1,-1,-1,1),'permutation_raw':(-1,0,1,0),'permutation_med':(0,-1,0,1)}


def domain_name(arm):
    return arm.removesuffix('_perm')


def spatial_order():
    return np.random.Generator(np.random.PCG64(SEED)).permutation(SIDE*SIDE).astype('<u2')


def gather(grid, order):
    return grid.reshape(-1,3)[order].reshape(SIDE,SIDE,3)


def restore(grid, arm, inverse_order):
    original_order = gather(grid,inverse_order) if arm in NEW else grid
    return factor.inverse(original_order,domain_name(arm))


def triplets(grid):
    values = grid.reshape(-1,3).astype(np.int64)
    return np.sort(values[:,0]*65536+values[:,1]*256+values[:,2])


def marginal(grid):
    return np.stack([np.bincount(grid[...,j].ravel(),minlength=256) for j in range(3)])


def frequencies(grid):
    f = np.abs(np.fft.fftfreq(SIDE)) >= .25
    power = np.abs(np.fft.fft2(grid.astype(np.float64),axes=(0,1)))**2
    power[0,0] = 0
    total = power.sum()
    if total==0:
        return [0.,0.]
    return [float(power[:,f].sum()/total),float(power[f,:].sum()/total)]


def neighbors(order):
    grid = order.astype(np.int64).reshape(SIDE,SIDE)
    axes = {}
    for name,a,b in (('horizontal',grid[:,:-1],grid[:,1:]),('vertical',grid[:-1],grid[1:])):
        dx,dy = b%SIDE-a%SIDE,b//SIDE-a//SIDE
        d = np.abs(dx)+np.abs(dy)
        axes[name] = {'pairs':d.size,'old_4_neighbor':int((d==1).sum()),'mean_manhattan':float(d.mean()),
                      'same_positive_direction':int(((dx==1)&(dy==0)).sum() if name=='horizontal' else ((dx==0)&(dy==1)).sum())}
    scan = med.scan(np.repeat(grid[...,None],3,axis=-1))
    a,b = scan[:-1],scan[1:]
    first = a!=b
    n = np.abs(a[first]%SIDE-b[first]%SIDE)+np.abs(a[first]//SIDE-b[first]//SIDE)
    axes['scan'] = {'same_pixel_channel_edges':int((~first).sum()),'cross_pixel_edges':int(first.sum()),
                    'cross_pixel_4_neighbor':int((n==1).sum()),'cross_pixel_mean_manhattan':float(n.mean())}
    return axes


def old_cell(panel,seed,arm):
    if arm=='raw':
        return factor.old_path(panel,seed,'raw'),True
    return PRIOR/panel/f'{seed}-spatial.npz',False


def source_state(seed,arm):
    return (factor.low if arm=='raw' else PRIOR)/'train'/f'{seed}-{arm}.pt'


def prepare(out):
    old = factor.locked(PRIOR)
    prior_result = READ(PRIOR/'report.json')
    prior_codec = READ(PRIOR/'codec.json')
    assert prior_result['lock_sha256']==SHA(PRIOR/'lock.json') and all(v['complete'] for v in prior_result['panels'].values())
    assert not (prior_result['formal_or_sealed_read'] or prior_codec['formal_or_sealed_read'])
    proto,panels,assets = factor.roles()
    images,natural = factor.domain_data(proto)
    assert panels==old['panels'] and assets==old['feature_assets']
    order = spatial_order()
    inverse = np.argsort(order)
    assert np.array_equal(order[inverse],np.arange(SIDE*SIDE)) and np.array_equal(inverse[order],np.arange(SIDE*SIDE))
    observed = {'natural':neighbors(np.arange(SIDE*SIDE)),'permuted':neighbors(order)}
    assert all(observed['permuted'][k]['old_4_neighbor']/observed['permuted'][k]['pairs']<=.05 for k in ('horizontal','vertical'))
    spectrum, domains = {},{}
    for role, people in images.items():
        spectrum[role] = {}
        for name in ('raw','spatial'):
            codes = natural[role,name]
            shuffled,spec = [],[]
            for rgb, row in zip(people,codes,strict=True):
                grid = med.offset_inverse(row,32,32)
                perm = gather(grid,order)
                np.testing.assert_array_equal(triplets(grid),triplets(perm))
                np.testing.assert_array_equal(marginal(grid),marginal(perm))
                np.testing.assert_array_equal(restore(perm,name+'_perm',inverse),rgb)
                stream = med.scan(perm)
                assert stream.shape==(3072,) and stream.dtype==np.uint8
                shuffled.append(stream)
                spec.append({'natural':frequencies(grid),'permuted':frequencies(perm)})
            domains[f'{role}_{name}'] = codes
            domains[f'{role}_{name}_perm'] = np.stack(shuffled)
            spectrum[role][name] = spec
    verified = {}
    sources = [Path(__file__),Path(factor.__file__),Path(pair.flow.__file__),ROOT/'protocol.md',PRIOR/'codec.json',
               PRIOR/'report.json',PRIOR/'lock.json',factor.low/'inputs.npz']
    for s in SEEDS:
        for arm in ('raw','spatial'):
            path = source_state(s,arm)
            record = READ(path.with_suffix('.json'))
            assert SHA(path)==record['checkpoint_sha256']
            weights = torch.load(path,map_location='cpu',weights_only=True)
            assert weights['seed']==s and weights['device']=='cpu'
            total,rng = pair.trace_check(weights['trace'],s,domains[f'fit_{arm}'],256)
            assert total==68_835_999_744==weights['total'] and len(weights['trace'])==212 and torch.equal(rng,weights['rng'])
            assert pair.old_high.same_trace(weights['trace'],record['trace'])
            pair.old_high.verify_optimizer(weights,pair.NATIVE_ENDPOINT(256))
            verified[f'{s}-{arm}'] = {'checkpoint_sha256':SHA(path),'initial':weights['initial'],'total':total}
            sources.extend((path,path.with_suffix('.json')))
            for panel,keys in panels.items():
                item,archived = old_cell(panel,s,arm)
                _,valid,stats = factor.load_pixels(item,panel,s,arm,keys,archived=archived)
                if 'checkpoint_sha256' in stats:
                    assert stats['checkpoint_sha256']==SHA(path)
                assert valid==12
                sources.extend((item,item.with_suffix('.json')))
        assert verified[f'{s}-raw']['initial']==verified[f'{s}-spatial']['initial']
    out.mkdir(exist_ok=False)
    np.save(out/'permutation.npy',order,allow_pickle=False)
    np.savez_compressed(out/'domains.npz',**domains)
    SAVE(out/'geometry.json',{'geometry':observed,'per_image_domain_high_frequency':spectrum,
        'histogram_and_pixel_triplet_pairs':2*sum(map(len,images.values())),'zero_loss_rgb8_pairs':2*sum(map(len,images.values())),
        'permutation_sha256':SHA(out/'permutation.npy')})
    SAVE(out/'lock.json',{'sources':{str(f):SHA(f) for f in sources},'permutation_sha256':SHA(out/'permutation.npy'),
        'domains_sha256':SHA(out/'domains.npz'),'geometry_sha256':SHA(out/'geometry.json'),'model_assets':assets,
        'panels':panels,'fit':proto['fit'],'reference':proto['reference'],'labels':proto['labels'],'verified_anchors':verified,
        'formal_or_sealed_read':False})
    print('four old states, two panels and coordinate control verified',observed,flush=True)


def locked(out):
    lock = READ(out/'lock.json')
    assert not lock['formal_or_sealed_read'] and all(SHA(Path(k))==v for k,v in lock['sources'].items())
    assert all(SHA(out/k)==lock[name] for k,name in (('domains.npz','domains_sha256'),('permutation.npy','permutation_sha256'),
                                                     ('geometry.json','geometry_sha256')))
    order = np.load(out/'permutation.npy',allow_pickle=False)
    np.testing.assert_array_equal(order,spatial_order())
    return lock,order,np.argsort(order)


def train(out):
    lock,_,_ = locked(out)
    assert psutil.virtual_memory().available>=2**31
    (out/'train').mkdir()
    with np.load(out/'domains.npz',allow_pickle=False) as f:
        data = {arm:f[f'fit_{arm}'] for arm in NEW}
    for seed in SEEDS:
        old = READ(source_state(seed,'raw').with_suffix('.json'))
        expected = [{k:t[k] for k in pair.old_high.WORK_KEYS} for t in old['trace']]
        for arm in NEW if seed==SEEDS[0] else NEW[::-1]:
            captured = {}
            _,initial,trace,work,seconds,_,_ = pair.flow.train(data[arm],256,256,torch.device('cpu'),2**36,seed=seed,
                capture=captured,schedule=map(np.array,pair.base.batches(seed,80)),step_noise=lambda i:pair.old_high.noise_seed(seed,i))
            assert work==68_835_999_744 and len(trace)==212 and initial==lock['verified_anchors'][f'{seed}-raw']['initial']
            checked,rng = pair.trace_check(trace,seed,data[arm],256)
            assert checked==work and torch.equal(captured['rng'],rng)
            assert pair.old_high.same_trace([{k:t[k] for k in pair.old_high.WORK_KEYS} for t in trace],expected)
            pair.old_high.verify_optimizer(captured,pair.NATIVE_ENDPOINT(256))
            file = out/'train'/f'{seed}-{arm}.pt'
            torch.save(captured,file)
            SAVE(file.with_suffix('.json'),{'arm':arm,'seed':seed,'trace':trace,'initial':initial,'steps':len(trace),'work':work,
                    'seconds':seconds,'checkpoint_sha256':SHA(file),'lock_sha256':SHA(out/'lock.json')})
            print('trained',seed,arm,len(trace),work,flush=True)


def sample(out):
    lock,order,back = locked(out)
    for panel,keys in lock['panels'].items():
        (out/panel).mkdir()
        for seed in SEEDS:
            for arm in NEW:
                checkpoint = out/'train'/f'{seed}-{arm}.pt'
                receipt = READ(checkpoint.with_suffix('.json'))
                assert receipt['checkpoint_sha256']==SHA(checkpoint) and receipt['lock_sha256']==SHA(out/'lock.json')
                state = torch.load(checkpoint,map_location='cpu',weights_only=True)
                model = pair.NATIVE_ENDPOINT(256).eval()
                model.load_state_dict(state['model'],strict=True)
                rows,arrays = [],{}
                for i,key in enumerate(keys):
                    times = {}
                    status,ids,free,grid = generate(model,pair.base.BYTE_WORDS,None,[key],timings=times)[0]
                    row = key | status | {'timing':times}
                    arrays[f'ids_{i:02d}'],arrays[f'free_{i:02d}'] = ids,free
                    if row['failure'] is None:
                        rgb = restore(grid,arm,back)
                        recovered = med.scan(gather(factor.forward(rgb,domain_name(arm)),order))
                        if len(ids)!=3072 or not np.array_equal(ids,free) or not np.array_equal(recovered,ids):
                            row['failure'] = 'permutation or MED RGB8 round-trip failed'
                        else:
                            arrays[f'rgb_{i:02d}'] = rgb
                            row['rgb_sha256'] = med.hash_array(rgb)
                    rows.append(row)
                file = out/panel/f'{seed}-{arm}.npz'
                np.savez_compressed(file,**arrays)
                SAVE(file.with_suffix('.json'),{'seed':seed,'arm':arm,'attempted':12,'steps':16,'rows':rows,'sha256':SHA(file),
                                               'checkpoint_sha256':SHA(checkpoint),'permutation_sha256':lock['permutation_sha256']})
                print('sample',panel,seed,arm,sum(r['failure'] is None for r in rows),'/12',flush=True)


def read_generated(out,lock,back,panel,seed,arm,keys):
    if arm not in NEW:
        path,archived = old_cell(panel,seed,arm)
        images,valid,_ = factor.load_pixels(path,panel,seed,arm,keys,archived=archived)
        return images,valid
    file = out/panel/f'{seed}-{arm}.npz'
    meta = READ(file.with_suffix('.json'))
    rows = meta['rows']
    assert meta['sha256']==SHA(file) and meta['permutation_sha256']==lock['permutation_sha256']
    assert meta['checkpoint_sha256']==SHA(out/'train'/f'{seed}-{arm}.pt') and meta['steps']==16
    assert len(rows)==meta['attempted']==12 and all(all(r[k]==v for k,v in d.items()) for r,d in zip(rows,keys,strict=True))
    images = []
    with np.load(file,allow_pickle=False) as z:
        for i,row in enumerate(rows):
            if row['failure'] is not None:
                continue
            rgb,ids = z[f'rgb_{i:02d}'],z[f'ids_{i:02d}']
            assert row['rgb_sha256']==med.hash_array(rgb) and len(ids)==row['free_bytes']==3072
            np.testing.assert_array_equal(z[f'free_{i:02d}'],ids)
            np.testing.assert_array_equal(restore(med.offset_inverse(ids.astype(np.uint8),32,32),arm,back),rgb)
            images.append(rgb)
    return np.stack(images) if len(images)==12 else None,len(images)


def contrasts(draws):
    values = np.stack([np.stack([draws[s][a] for a in ARMS]) for s in SEEDS])
    result = {}
    for name,coefficient in CONTRASTS.items():
        signed = np.asarray(coefficient)@values
        seed_values = {s:pair.base.summarize(float(row[0]),row[1:]) for s,row in zip(SEEDS,signed,strict=True)}
        mean = signed.mean(axis=0)
        result[name] = {'by_seed':seed_values,'mean':pair.base.summarize(float(mean[0]),mean[1:])}
    return result


def direction(panels):
    if not all(p['complete'] for p in panels.values()):
        return 'incomplete'
    a,b = (panels[name]['mmd2']['interaction'] for name in ('main','supplement'))
    av,bv = ([v['estimate'] for v in c['by_seed'].values()] for c in (a,b))
    lo,hi = a['mean']['conditional_95_basic']
    if min(av)>=.1 and lo>0 and min(bv)>0:
        return 'MED relative advantage weakens after permutation'
    if max(av)<=-.1 and hi<0 and max(bv)<0:
        return 'MED relative advantage grows after permutation'
    intervals = a['mean']['conditional_95_basic']+b['mean']['conditional_95_basic']
    if all(abs(v)<=.25 for v in av+bv+intervals):
        return 'relative advantage nearly retained at the registered margin'
    return 'unresolved'


def score(out):
    lock,order,back = locked(out)
    metric = pair.base.metric
    assets = metric.cover.ASSET
    assert all(SHA(assets/k)==h for k,h in lock['model_assets'].items())
    model = metric.ViTForImageClassification.from_pretrained(str(assets),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(assets),local_files_only=True)
    with np.load(factor.low/'inputs.npz',allow_pickle=False) as z:
        ref = z['reference']
    assert list(map(med.hash_array,ref))==lock['reference']
    ref_features = metric.cover.features(ref,model,proc)
    ref_axis = factor.gradients(ref)
    labels = np.asarray(lock['labels'])
    panels = {}
    for name,keys in lock['panels'].items():
        rng = np.random.default_rng(291203263+(name=='supplement'))
        gw = np.vstack((np.ones(12),metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)))
        rw = np.vstack((np.ones(20),metric.frequencies(rng,labels,1999)))
        target = (rw@ref_axis)/rw.sum(axis=1,keepdims=True)
        counts,values,edge,feature,domain_spectra = {},{},{},{},{}
        for seed in SEEDS:
            values[seed],edge[seed],domain_spectra[seed] = {},{},{}
            for arm in ARMS:
                rgb,valid = read_generated(out,lock,back,name,seed,arm,keys)
                counts[f'{seed}-{arm}'] = {'attempted':12,'valid':valid}
                if valid!=12:
                    continue
                vectors = metric.cover.features(rgb,model,proc)
                feature[f'{seed}_{arm}'] = vectors
                values[seed][arm] = metric.Decomposition(vectors,ref_features,ref_features).evaluate(gw,rw,unbiased=True)[:,0]
                edge[seed][arm] = np.abs(gw@factor.gradients(rgb)/gw.sum(axis=1,keepdims=True)-target)
                source = [factor.forward(x,domain_name(arm)) for x in rgb]
                domain_spectra[seed][arm] = [frequencies(gather(x,order) if arm in NEW else x) for x in source]
        path = out/f'features-{name}.npz'
        np.savez_compressed(path,reference=ref_features,labels=labels,**feature)
        complete = all(row['valid']==12 for row in counts.values())
        panels[name] = {'complete':complete,'counts':counts,'features_sha256':SHA(path),'generated_native_spectra':domain_spectra}
        if complete:
            panels[name].update({'mmd2':contrasts(values),'points':{s:{k:float(v[0]) for k,v in row.items()} for s,row in values.items()},
                'edge_gap':{axis:contrasts({s:{k:v[:,i] for k,v in row.items()} for s,row in edge.items()})
                            for i,axis in enumerate(('horizontal','vertical'))}})
        print('scored',name,complete,flush=True)
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'formal_or_sealed_read':False,'panels':panels,
                           'decision':direction(panels)})


@lru_cache(maxsize=2)
def old_wire(name):
    if name=='raw':
        side = factor.CODEC/'raw.side'
        table,_ = med.open_side(side.read_bytes(),med.ARMS.index('raw'))
        report = READ(factor.CODEC/'report.json')['outputs']['raw']
    else:
        side = PRIOR/'codec/spatial.side'
        payload = zlib.decompress(side.read_bytes()[wire.SIDE.size:])
        table = med.Static512(np.frombuffer(payload,dtype='<u2'))
        report = {role:arm['spatial']['rows'] for role,arm in READ(PRIOR/'codec.json')['entries'].items()}
    return side,table,report


def archived_code(name,role,index):
    side,table,report = old_wire(name)
    if name=='raw':
        archive = factor.CODEC/'objects'/f'{role}-{index:02d}-frame-raw.shared'
        digest = report[role][index]['files']['shared']['sha256']
    else:
        archive = PRIOR/'codec'/f'{role}-{index:02d}-spatial.shared'
        digest = report[role][index]['file']['shared']['sha256']
    assert SHA(archive)==digest
    return archive,side,table


def codec(out):
    lock,_,back = locked(out)
    folder = out/'codec'
    folder.mkdir()
    cells = {}
    with np.load(out/'domains.npz',allow_pickle=False) as io:
        for arm in NEW:
            name = domain_name(arm)
            cells[arm] = {}
            for role,hashes in (('fit',lock['fit']),('dev',lock['reference'])):
                rows = []
                for i,(natural,shuffled) in enumerate(zip(io[f'{role}_{name}'],io[f'{role}_{arm}'],strict=True)):
                    reference = med.offset_inverse(io[f'{role}_raw'][i],32,32)
                    image_sha = hashes[i]
                    assert med.hash_array(reference)==image_sha
                    a,side,table = archived_code(name,role,i)
                    np.testing.assert_array_equal(np.bincount(natural,minlength=256),np.bincount(shuffled,minlength=256))
                    natural_payload,natural_bits = wire.ac.arithmetic_encode(natural,table)
                    old = a.read_bytes()
                    assert old[wire.HEADER.size:]==wire.RECORD.pack(len(natural_payload),natural_bits,zlib.crc32(reference.tobytes()))+natural_payload
                    payload,bits = wire.ac.arithmetic_encode(shuffled,table)
                    packet = wire.HEADER.pack(b'MSP1',32,32,0,NEW.index(arm),0,sha256(side.read_bytes()).digest())
                    packet += wire.RECORD.pack(len(payload),bits,zlib.crc32(reference.tobytes()))+payload
                    file = folder/f'{role}-{i:02d}-{arm}.shared'
                    file.write_bytes(packet)
                    stream = BytesIO(file.read_bytes())
                    fields = wire.HEADER.unpack(wire.read_exact(stream,wire.HEADER.size))
                    assert fields==(b'MSP1',32,32,0,NEW.index(arm),0,sha256(side.read_bytes()).digest())
                    size,nbits,crc = wire.RECORD.unpack(wire.read_exact(stream,wire.RECORD.size))
                    src = wire.read_exact(stream,size)
                    values,ids = wire.ac.arithmetic_decode(src,table,pair.base.BYTE_WORDS,3072)
                    restored = restore(med.offset_inverse(np.frombuffer(values,dtype=np.uint8),32,32),arm,back)
                    assert not stream.read(1) and zlib.crc32(restored.tobytes())==crc and wire.ac.arithmetic_encode(ids,table)==(src,nbits)
                    np.testing.assert_array_equal(restored,reference)
                    np.testing.assert_array_equal(ids,shuffled)
                    ideal = -np.dot(np.bincount(natural,minlength=256),np.log2(table.freq.astype(np.float64)/wire.TOTAL))
                    rows.append({'rgb_sha256':image_sha,'sha256':SHA(file),'natural_bytes':len(old),'permuted_bytes':file.stat().st_size,
                        'natural_arithmetic_bits':natural_bits,'permuted_arithmetic_bits':bits,'common_ideal_bits':float(ideal),
                        'shared_probability_side_bytes':side.stat().st_size})
                totals = {key:sum(r[key] for r in rows) for key in ('natural_bytes','permuted_bytes','common_ideal_bits',
                                                                   'natural_arithmetic_bits','permuted_arithmetic_bits')}
                cells[arm][role] = {'rows':rows,'totals':totals}
            print('coded',arm,flush=True)
    SAVE(out/'codec.json',{'cells':cells,'explicit_map_npy_bytes':(out/'permutation.npy').stat().st_size,
        'side_retrained':False,'formal_or_sealed_read':False})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','train','sample','score','codec'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {'prepare':prepare,'train':train,'sample':sample,'score':score,'codec':codec}[args.phase](args.out)
