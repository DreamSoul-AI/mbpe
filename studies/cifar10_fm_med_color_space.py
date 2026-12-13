"""Factor the reversible MED generator into color and two-dimensional prediction."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil
import torch

import cifar10_fm_med_bpe_budget as pair
from cifar10_fm_sample_shards import generate


ROOT = Path('tmp/2026-12-10-cifar-med-color-space')
PANEL = Path('tmp/2026-12-10-cifar-med-bpe-budget40/run-r01')
base, med, low = pair.base, pair.med, pair.LOW
wire = med.wire
CODEC = med.ROOT/'run-r01'
READ, SAVE, SHA = pair.read, pair.save, pair.sha
ARMS = ('raw','color','spatial','med')
NEW = ('color','spatial')
SEEDS = pair.SEEDS
# Values always refer to decoded full RGB8. Negative contrasts favor the first factor.
EFFECTS = {'color':(-.5,.5,-.5,.5),'spatial':(-.5,-.5,.5,.5),'interaction':(1,-1,-1,1),
           'spatial-color':(0,-1,1,0),'color-raw':(-1,1,0,0),'spatial-raw':(-1,0,1,0),
           'med-color':(0,-1,0,1),'med-spatial':(0,0,-1,1),'med-raw':(-1,0,0,1)}


def forward(image, arm):
    grid = image
    if arm in ('color','med'):
        r,g,b = image.transpose(2,0,1)
        grid = np.stack((g,r-g,b-g),axis=2)
    if arm in ('spatial','med'):
        values = grid.copy()
        values[0,1:] = grid[0,1:]-grid[0,:-1]
        values[1:,1:] = grid[1:,1:].astype(np.int16)-med.med(grid[1:,:-1],grid[:-1,1:],grid[:-1,:-1])
        return values
    return grid


def inverse(values, arm):
    grid = values
    if arm in ('spatial','med'):
        h,w,_ = values.shape
        grid = np.empty_like(values)
        grid[:,0] = values[:,0]
        grid[0] = np.cumsum(values[0],axis=0,dtype=np.uint8)
        for diagonal in range(2,h+w-1):
            y = np.arange(max(1,diagonal-w+1),min(h-1,diagonal-1)+1)
            x = diagonal-y
            predictor = med.med(grid[y,x-1],grid[y-1,x],grid[y-1,x-1])
            grid[y,x] = (values[y,x].astype(np.int16)+predictor)&255
    if arm in ('color','med'):
        g,dr,db = grid.transpose(2,0,1)
        return np.stack((g+dr,g,g+db),axis=2)
    return grid


def roles():
    protocol = base.locked(low)
    a = READ(PANEL/'lock.json')
    p = READ(PANEL/'report.json')
    assert SHA(PANEL/'lock.json')==p['lock_sha256'] and not (a['formal_or_sealed_read'] or p['formal_or_sealed_read'])
    assert protocol['fit']==a['fit'] and protocol['reference']==a['ref']
    panel = {name:[{k:r[k] for k in ('identity','flow_seed')} for r in roster] for name,roster in a['panels'].items()}
    assert panel['main']==protocol['identity']
    assert all(len({key[k] for ids in panel.values() for key in ids})==24 for k in ('identity','flow_seed'))
    return protocol,panel,a['feature_assets']


def domain_data(protocol):
    with np.load(low/'inputs.npz',allow_pickle=False) as z:
        images = {name:np.stack([med.offset_inverse(b,32,32) for b in z['raw_fit']]) if name=='fit'
                  else z['reference'] for name in ('fit','dev')}
        recorded = {arm:z[f'{arm}_fit'] for arm in ('raw','med')}
    assert list(map(med.hash_array,images['fit']))==protocol['fit'] and list(map(med.hash_array,images['dev']))==protocol['reference']
    domains = {}
    for role, group in images.items():
        for arm in ARMS:
            outputs = []
            for rgb in group:
                transformed = forward(rgb,arm)
                np.testing.assert_array_equal(inverse(transformed,arm),rgb)
                if arm in recorded:
                    np.testing.assert_array_equal(med.residual(rgb,arm),transformed)
                    np.testing.assert_array_equal(med.restore(transformed,arm),rgb)
                else:
                    np.testing.assert_array_equal(forward(inverse(transformed,arm),arm),transformed)
                outputs.append(med.scan(transformed))
            domains[role,arm] = np.stack(outputs)
            if role=='fit' and arm in recorded:
                np.testing.assert_array_equal(domains[role,arm],recorded[arm])
    return images,domains


def fixtures():
    rng = np.random.default_rng(291210244)
    rgb = rng.integers(0,256,(32,32,3),dtype=np.uint8)
    address = med.offset_inverse(np.arange(rgb.size,dtype=np.int64),32,32)
    assert np.all(address[1:] > address[:-1]) and np.all(address[:,1:] > address[:,:-1])
    for arm in ARMS:
        transformed = forward(rgb,arm)
        np.testing.assert_array_equal(inverse(transformed,arm),rgb)
    a = forward(rgb,'spatial')
    np.testing.assert_array_equal(a[:,0],rgb[:,0])
    np.testing.assert_array_equal(a[0,1:],rgb[0,1:]-rgb[0,:-1])
    np.testing.assert_array_equal(forward(forward(rgb,'color'),'spatial'),forward(rgb,'med'))
    np.testing.assert_array_equal(inverse(inverse(forward(rgb,'med'),'spatial'),'color'),rgb)
    # These operations do not commute, so verifying the reverse order is meaningful.
    assert not np.array_equal(forward(a,'color'),forward(rgb,'med'))
    for width in (1,7):
        for height in (1,9):
            image = rgb[:height,:width]
            for arm in ARMS:
                np.testing.assert_array_equal(inverse(forward(image,arm),arm),image)


def old_path(panel, seed, arm):
    return (low/'samples'/f'{seed}-{arm}.npz' if panel=='main'
            else PANEL/'supplement'/f'36-{seed}-{arm}.npz')


def load_pixels(path, panel, seed, arm, keys, *, archived):
    report = READ(path.with_suffix('.json'))
    digest = report.get('samples_sha256', report.get('sha256'))
    assert SHA(path)==digest and report['seed']==seed and report['arm']==arm and report['steps']==16
    rows = report['rows']
    assert len(rows)==report['attempted']==12
    assert all(all(r[k]==v for k,v in d.items()) for r,d in zip(rows,keys,strict=True))
    if any(r['failure'] is not None for r in rows):
        return None,sum(r['failure'] is None for r in rows),report
    stem = arm if archived and panel=='supplement' else 'rgb'
    pictures = []
    with np.load(path,allow_pickle=False) as z:
        for i,row in enumerate(rows):
            ids, rgb = z[f'ids_{i:02d}'],z[f'{stem}_{i:02d}']
            assert len(ids)==row['free_bytes']==3072 and np.array_equal(ids,z[f'free_{i:02d}'])
            assert rgb.dtype==np.uint8 and rgb.shape==(32,32,3) and med.hash_array(rgb)==row['rgb_sha256']
            restored = inverse(med.offset_inverse(ids.astype(np.uint8),32,32),arm)
            np.testing.assert_array_equal(restored,rgb)
            np.testing.assert_array_equal(med.scan(forward(rgb,arm)),ids)
            pictures.append(rgb)
    return np.stack(pictures),12,report


def prepare(out):
    proto, panels, assets = roles()
    _,dom = domain_data(proto)
    fixtures()
    old_report = READ(low/'report.json')
    assert old_report['training_sha256']==SHA(low/'training.json') and old_report['protocol_sha256']==SHA(low/'protocol.json')
    sources = [Path(__file__),ROOT/'protocol.md',Path(pair.flow.__file__),Path(med.__file__),low/'protocol.json',low/'report.json',
               low/'training.json',low/'inputs.npz',PANEL/'lock.json',PANEL/'report.json',CODEC/'report.json']
    anchors = {}
    for seed in SEEDS:
        for arm in ('raw','med'):
            path = low/'train'/f'{seed}-{arm}.pt'
            receipt = READ(path.with_suffix('.json'))
            state = torch.load(path,map_location='cpu',weights_only=True)
            assert receipt['checkpoint_sha256']==SHA(path)==READ(low/'training.json')['cases'][str(seed)][arm]['checkpoint_sha256']
            assert state['seed']==seed and state['device']=='cpu'
            assert pair.old_high.same_trace(receipt['trace'],state['trace'])
            work,rng = pair.trace_check(state['trace'],seed,dom['fit',arm],256)
            assert work==receipt['total_flop']==state['total']==68_835_999_744
            assert len(state['trace'])==212 and torch.equal(state['rng'],rng)
            pair.old_high.verify_optimizer(state,pair.flow.pilot.Endpoint(256))
            anchors[f'{seed}-{arm}'] = {'checkpoint_sha256':SHA(path),'initial':state['initial'],'work':work,'steps':len(state['trace'])}
            sources.extend((path,path.with_suffix('.json')))
            for panel,keys in panels.items():
                file = old_path(panel,seed,arm)
                _,valid,from_disk = load_pixels(file,panel,seed,arm,keys,archived=True)
                if panel=='supplement':
                    assert from_disk['checkpoint_sha256']==anchors[f'{seed}-{arm}']['checkpoint_sha256']
                assert valid==12
                sources.extend((file,file.with_suffix('.json')))
        assert anchors[f'{seed}-raw']['initial']==anchors[f'{seed}-med']['initial']
    out.mkdir(exist_ok=False)
    save = {f'{r}_{a}':v for (r,a),v in dom.items()}
    np.savez_compressed(out/'domains.npz',**save)
    SAVE(out/'lock.json',{'sources':{str(f):SHA(f) for f in sources},'panels':panels,'feature_assets':assets,
        'fit':proto['fit'],'reference':proto['reference'],'labels':proto['labels'],'source_cells':anchors,
        'domains_sha256':SHA(out/'domains.npz'),'common_work':68_835_999_744,'formal_or_sealed_read':False})
    print('Four archived states and two panels verified. Four domains ready.',flush=True)


def locked(out):
    lock = READ(out/'lock.json')
    assert not lock['formal_or_sealed_read'] and all(SHA(Path(f))==h for f,h in lock['sources'].items())
    assert SHA(out/'domains.npz')==lock['domains_sha256']
    return lock


def train(out):
    lock = locked(out)
    assert psutil.virtual_memory().available >= 2**31
    (out/'train').mkdir()
    with np.load(out/'domains.npz',allow_pickle=False) as z:
        data = {arm:z[f'fit_{arm}'] for arm in NEW}
    for seed in SEEDS:
        archived = READ(low/'train'/f'{seed}-raw.json')
        for arm in NEW if seed==SEEDS[0] else NEW[::-1]:
            captured = {}
            _,init,trace,total,seconds,_,_ = pair.flow.train(data[arm],256,256,torch.device('cpu'),2**36,seed=seed,
                capture=captured,schedule=map(np.array,base.batches(seed,80)),step_noise=lambda i:pair.old_high.noise_seed(seed,i))
            assert total==lock['common_work'] and len(trace)==212 and init==archived['initial']
            work,rng = pair.trace_check(trace,seed,data[arm],256)
            assert work==total and torch.equal(rng,captured['rng'])
            measured = [{key:step[key] for key in pair.old_high.WORK_KEYS} for step in trace]
            expected = [{key:step[key] for key in pair.old_high.WORK_KEYS} for step in archived['trace']]
            assert pair.old_high.same_trace(measured,expected)
            pair.old_high.verify_optimizer(captured,pair.flow.pilot.Endpoint(256))
            path = out/'train'/f'{seed}-{arm}.pt'
            torch.save(captured,path)
            SAVE(path.with_suffix('.json'),{'seed':seed,'arm':arm,'trace':trace,'initial':init,'steps':len(trace),'work':total,
                'seconds':seconds,'checkpoint_sha256':SHA(path),'lock_sha256':SHA(out/'lock.json')})
            print('trained',seed,arm,len(trace),total,round(seconds,3),flush=True)


def sample(out):
    lock = locked(out)
    for name,keys in lock['panels'].items():
        (out/name).mkdir()
        for seed in SEEDS:
            for arm in NEW:
                source = out/'train'/f'{seed}-{arm}.pt'
                receipt = READ(source.with_suffix('.json'))
                assert SHA(source)==receipt['checkpoint_sha256'] and receipt['lock_sha256']==SHA(out/'lock.json')
                state = torch.load(source,map_location='cpu',weights_only=True)
                model = pair.NATIVE_ENDPOINT(256).eval()
                model.load_state_dict(state['model'],strict=True)
                rows, arrays = [],{}
                for i,key in enumerate(keys):
                    timing = {}
                    status,ids,free,grid = generate(model,base.BYTE_WORDS,None,[key],timings=timing)[0]
                    row = key | status | {'timing':timing}
                    arrays[f'ids_{i:02d}'],arrays[f'free_{i:02d}'] = ids,free
                    if row['failure'] is None:
                        rgb = inverse(grid,arm)
                        if (len(ids)!=3072 or not np.array_equal(ids,free)
                                or not np.array_equal(med.scan(forward(rgb,arm)),ids)):
                            row['failure'] = 'invalid length or RGB8 readback'
                        else:
                            arrays[f'rgb_{i:02d}'] = rgb
                            row['rgb_sha256'] = med.hash_array(rgb)
                    rows.append(row)
                path = out/name/f'{seed}-{arm}.npz'
                np.savez_compressed(path,**arrays)
                SAVE(path.with_suffix('.json'),{'seed':seed,'arm':arm,'attempted':12,'steps':16,'rows':rows,
                    'sha256':SHA(path),'checkpoint_sha256':SHA(source)})
                print('sampled',name,seed,arm,sum(r['failure'] is None for r in rows),'/12',flush=True)


def contrasts(cells, margin):
    values = np.stack([np.stack([cells[s][a] for a in ARMS]) for s in SEEDS])
    result = {}
    for name,weights in EFFECTS.items():
        paired = np.asarray(weights)@values
        average = paired.mean(axis=0)
        aggregate = base.summarize(float(average[0]),average[1:])
        lo,hi = aggregate['conditional_95_basic']
        direction = ('lower' if hi<0 and all(s<=-margin for s in paired[:,0]) else
                     'higher' if lo>0 and all(s>=margin for s in paired[:,0]) else 'unresolved')
        result[name] = {'by_seed':{s:base.summarize(float(v[0]),v[1:]) for s,v in zip(SEEDS,paired,strict=True)},
                        'mean':aggregate,'decision':direction}
    return result


def gradients(rgb):
    values = rgb.astype(np.float64)/255
    return np.stack([np.abs(np.diff(values,axis=axis)).mean(axis=(1,2,3)) for axis in (2,1)],axis=1)


def evaluate(out):
    lock = locked(out)
    proto,_,_ = roles()
    images,_ = domain_data(proto)
    metric = base.metric
    model_path = metric.cover.ASSET
    assert all(SHA(model_path/f)==h for f,h in lock['feature_assets'].items())
    net = metric.ViTForImageClassification.from_pretrained(str(model_path),local_files_only=True).eval()
    proc = metric.ViTImageProcessor.from_pretrained(str(model_path),local_files_only=True)
    ref_rgb = images['dev']
    ref = metric.cover.features(ref_rgb,net,proc)
    ref_gradient = gradients(ref_rgb)
    labels = np.asarray(lock['labels'])
    results = {}
    for panel,keys in lock['panels'].items():
        rng = np.random.default_rng(291203263+(panel=='supplement'))
        g = metric.frequencies(rng,np.zeros(12,dtype=np.uint8),1999)
        r = metric.frequencies(rng,labels,1999)
        g = np.vstack((np.ones(len(keys)),g))
        r = np.vstack((np.ones(len(labels)),r))
        ref_means = r@ref_gradient/r.sum(1,keepdims=True)
        counts, values, edge, feature_cells, gradients_mean = {},{},{},{},{}
        for seed in SEEDS:
            values[seed],edge[seed],gradients_mean[seed] = {},{},{}
            for arm in ARMS:
                file = old_path(panel,seed,arm) if arm not in NEW else out/panel/f'{seed}-{arm}.npz'
                pixels,valid,receipt = load_pixels(file,panel,seed,arm,keys,archived=arm not in NEW)
                counts[f'{seed}-{arm}'] = {'valid':valid,'attempted':receipt['attempted']}
                if valid!=12:
                    continue
                f = metric.cover.features(pixels,net,proc)
                feature_cells[f'{seed}_{arm}'] = f
                values[seed][arm] = metric.Decomposition(f,ref,ref).evaluate(g,r,unbiased=True)[:,0]
                gen_means = g@gradients(pixels)/g.sum(1,keepdims=True)
                edge[seed][arm] = np.abs(gen_means-ref_means)
                gradients_mean[seed][arm] = gen_means[0].tolist()
        files = out/f'features-{panel}.npz'
        np.savez_compressed(files,reference=ref,labels=labels,**feature_cells)
        complete = all(c['valid']==12 for c in counts.values())
        results[panel] = {'counts':counts,'complete':complete,'features_sha256':SHA(files)}
        if complete:
            axes = {label:contrasts({s:{a:edge[s][a][:,j] for a in ARMS} for s in SEEDS},0)
                    for j,label in enumerate(('horizontal','vertical'))}
            results[panel].update({'mmd2':contrasts(values,.1),'edge_gap':axes,'reference_mean_gradient':ref_means[0].tolist(),
                    'generated_mean_gradient':gradients_mean,'scores':{s:{a:float(v[0]) for a,v in row.items()} for s,row in values.items()}})
        print('evaluated',panel,complete,flush=True)
    if all(v['complete'] for v in results.values()):
        main,rep = (results[n]['mmd2']['spatial-color'] for n in ('main','supplement'))
        consistent_direction = main['decision']!='unresolved' and all(
            np.sign(v['estimate'])==np.sign(main['mean']['estimate']) for v in rep['by_seed'].values())
    else:
        consistent_direction = False
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'panels':results,'dominance_replicates':bool(consistent_direction),
                           'formal_or_sealed_read':False})


def new_file(folder, role, i, arm, raw, rgb, table, side):
    payload,bits = wire.ac.arithmetic_encode(raw,table)
    record = wire.RECORD.pack(len(payload),bits,zlib.crc32(rgb.tobytes()))+payload
    root = folder/f'{role}-{i:02d}-{arm}'
    counts = {}
    for mode,embedded in (('shared',b''),('standalone',side)):
        path = root.with_suffix('.'+mode)
        path.write_bytes(wire.HEADER.pack(b'MDF1',32,32,0,ARMS.index(arm),len(embedded),sha256(side).digest())+embedded+record)
        stream = BytesIO(path.read_bytes())
        magic,h,w,order,kind,extra,digest = wire.HEADER.unpack(wire.read_exact(stream,wire.HEADER.size))
        selected = wire.read_exact(stream,extra) if extra else side
        assert (magic,h,w,order,kind,digest)==(b'MDF1',32,32,0,ARMS.index(arm),sha256(selected).digest())
        tag,cell,freq_len,dict_len = wire.SIDE.unpack_from(selected)
        assert (tag,cell,dict_len)==(b'MDFS',ARMS.index(arm),0) and len(selected)==wire.SIDE.size+freq_len
        decoded = med.Static512(np.frombuffer(zlib.decompress(selected[wire.SIDE.size:]),dtype='<u2'))
        size,data_bits,crc = wire.RECORD.unpack(wire.read_exact(stream,wire.RECORD.size))
        blob = wire.read_exact(stream,size)
        assert size==(data_bits+7)//8 and not stream.read(1)
        values,ids = wire.ac.arithmetic_decode(blob,decoded,base.BYTE_WORDS,3072)
        restored = inverse(med.offset_inverse(np.frombuffer(values,dtype=np.uint8),32,32),arm)
        assert zlib.crc32(restored.tobytes())==crc and wire.ac.arithmetic_encode(ids,decoded)==(blob,data_bits)
        np.testing.assert_array_equal(restored,rgb)
        np.testing.assert_array_equal(ids,raw)
        counts[mode] = {'bytes':path.stat().st_size,'sha256':SHA(path)}
    return {'file':counts,'payload_bytes':len(payload),'side_bytes':len(side),'rgb_sha256':med.hash_array(rgb)}


def codec(out):
    locked(out)
    images,domains = domain_data(base.locked(low))
    archived = READ(CODEC/'report.json')
    assert not archived['formal_data_read']
    folder = out/'codec'
    folder.mkdir()
    out_cells,scales = {},{}
    for arm in ARMS:
        if arm in NEW:
            frequency = med.Static512.fit(np.bincount(domains['fit',arm].ravel(),minlength=256))
            compressed = zlib.compress(frequency.freq.tobytes(),9)
            side = wire.SIDE.pack(b'MDFS',ARMS.index(arm),len(compressed),0)+compressed
            (folder/f'{arm}.side').write_bytes(side)
        else:
            side = (CODEC/f'{arm}.side').read_bytes()
            assert sha256(side).hexdigest()==archived['occurrences'][arm]['side_sha256']
        for role in images:
            rows = []
            for i,(raw,rgb) in enumerate(zip(domains[role,arm],images[role],strict=True)):
                if arm in NEW:
                    rows.append(new_file(folder,role,i,arm,raw,rgb,frequency,side))
                    continue
                info = archived['outputs'][arm][role][i]
                assert info['image_sha256']==med.hash_array(rgb) and info['side_bytes']==len(side)
                for mode,old in info['files'].items():
                    path = CODEC/'objects'/f'{role}-{i:02d}-frame-{arm}.{mode}'
                    assert SHA(path)==old['sha256'] and path.stat().st_size==old['bytes']
                    with path.open('rb') as f:
                        restored,lens = med.read_frame(f,side if mode=='shared' else None,check_finish=True)
                    np.testing.assert_array_equal(restored,rgb)
                    assert lens==[3072]
                rows.append({'file':info['files'],'payload_bytes':info['records'][0]['payload_bytes'],
                             'side_bytes':len(side),'rgb_sha256':med.hash_array(rgb)})
            totals = {mode:sum(r['file'][mode]['bytes'] for r in rows) for mode in ('shared','standalone')}
            payload_bytes = sum(r['payload_bytes'] for r in rows)
            assert totals['shared']-payload_bytes==len(rows)*(wire.HEADER.size+wire.RECORD.size)
            entry = {'rows':rows,'payload_bytes':payload_bytes,'bytes':totals,'side_bytes':len(side),
                     'shared_once_side':totals['shared']+len(side),'shared_bpp_raw':8*totals['shared']/(3072*len(rows))}
            out_cells.setdefault(role,{})[arm] = entry
        print('coded',arm,flush=True)
    for role,arms in out_cells.items():
        delta = np.asarray([arms[a]['shared_bpp_raw'] for a in ARMS])
        scales[role] = {effect:float(np.dot(delta,weights)) for effect,weights in EFFECTS.items()}
    SAVE(out/'codec.json',{'entries':out_cells,'shared_actual_rate_effects_bpb':scales,'formal_or_sealed_read':False})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','train','sample','evaluate','codec'))
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    {'prepare':prepare,'train':train,'sample':sample,'evaluate':evaluate,'codec':codec}[args.phase](args.out)
