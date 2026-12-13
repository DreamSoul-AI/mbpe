"""Fixed Hilbert block order, keeping the original 12 bytes inside each block."""
import argparse
from itertools import islice
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_bpe_fit_exposure as vocab
import cifar10_fm_bit44 as bit
import cifar10_fm_med_bpe_budget as prior
from cifar10_fm_cost_ledger import batches, read, sha
from cifar10_fm_length_template import save
from rust_bpe_bytes import decode_rows


ROOT = Path('tmp/2026-12-12-cifar-hilbert-flow')
OLD = prior.ROOT / 'run-r01'
SEEDS = (291203, 291204)
ARMS = ('row_raw', 'row_bpe', 'hilbert_raw', 'hilbert_bpe')
ORDERS = ('row','hilbert')
TARGET = 2**36
flow = prior.flow


def order(name):
    if name == 'row':
        return np.arange(256)
    if name != 'hilbert':
        raise ValueError(name)
    # Same d2xy convention as batch31_mnist.hilbert_order, applied to blocks.
    d = np.arange(256)
    x = np.zeros_like(d)
    y = np.zeros_like(d)
    for side in (1,2,4,8):
        rx = (d//2) & 1
        ry = (d ^ rx) & 1
        mirror = (ry == 0) & (rx == 1)
        x, y = np.where(mirror,side-1-x,x), np.where(mirror,side-1-y,y)
        x, y = np.where(ry,x,y)+side*rx, np.where(ry,y,x)+side*ry
        d = d//4
    path = y*16+x
    np.testing.assert_array_equal(np.sort(path),np.arange(256))
    assert path[0]==0 and np.all(abs(np.diff(y))+abs(np.diff(x))==1)
    return path


def scan(rgb, name):
    blocks = rgb.reshape(-1,16,2,16,2,3).transpose(0,1,3,2,4,5).reshape(-1,256,12)
    return blocks[:,order(name)].reshape(-1,3072)


def inverse(rows, name):
    blocks = rows.reshape(-1,256,12)[:,np.argsort(order(name))]
    return blocks.reshape(-1,16,16,2,2,3).transpose(0,1,3,2,4,5).reshape(-1,32,32,3)


def geometry(ids, widths, name):
    index = np.arange(1024).reshape(32,32)
    block = (index//64)*16 + index%32//2
    owner = [np.repeat(np.arange(len(row)),widths[row]) for row in ids]
    pos = inverse(np.stack(owner),name).reshape(len(ids),1024,3)
    axis = {}
    for kind,(a,b) in [('x',(index[:,:-1],index[:,1:])),('y',(index[:-1],index[1:]))]:
        a,b = a.ravel(),b.ravel()
        across = block.ravel()[a]!=block.ravel()[b]
        l,r = pos[:,a],pos[:,b]
        # The three byte slots of any pixel occupy an inclusive token interval.
        near = np.maximum(0,np.maximum(l[:,:,0]-r[:,:,2],r[:,:,0]-l[:,:,2]))
        same = np.abs(l-r)
        assert len(a)==992 and across.sum()==480
        for group,mask in [('all',np.ones(len(a),bool)),('cross',across),('inside',~across)]:
            s = same[:,mask]
            m = near[:,mask]
            axis[kind+'_'+group] = dict(edges=int(mask.sum()),
                merged=(m==0).sum(1).tolist(), direct=(m<=2).sum(1).tolist(),
                common=(m<=4).sum(1).tolist(), aligned=(s<=2).sum((1,2)).tolist(),
                triple=(s.max(2)<=2).sum(1).tolist(), distances=m.sum(1).tolist())
    return axis


def geometry_control(name):
    grid = np.arange(3072).reshape(1,32,32,3)
    rows = scan(grid,name)
    np.testing.assert_array_equal(inverse(rows,name),grid)
    pix = (rows.reshape(256,4,3)[:,:,0]//3)
    np.testing.assert_array_equal(pix-pix[:,:1],np.tile([0,1,32,33],(256,1)))
    p = order(name)
    def jumps(a,b,width):
        return np.abs(a//width-b//width)+np.abs(a%width-b%width)
    return dict(path=p.tolist(),block_jumps=jumps(p[1:],p[:-1],16).tolist(),
                pixel_jumps=jumps(pix[1:,0],pix[:-1,3],32).tolist())


def write_streams(data, key, ids):
    data[key+'_ids'] = np.concatenate(ids).astype(np.uint16)
    data[key+'_lengths'] = np.array(list(map(len,ids)))


def streams(out,key):
    with np.load(out/'streams.npz') as z:
        return np.split(z[key+'_ids'].astype(np.int64),np.cumsum(z[key+'_lengths'])[:-1])


def bills(ids, seed, classes):
    def amounts(first, n):
        pairs = list(islice(batches(seed,n),n//2))
        paid = sum(2*max(len(ids[first+a]),len(ids[first+b])) for a,b in pairs)
        return dict(pairs=pairs,paid=paid,valid=sum(map(len,ids[first:first+n])),
                    head=6*24*classes*paid,total=6*(936+1728+24*classes)*paid)
    plan = flow.CompleteBudget(TARGET)
    for a,b in batches(seed,80):
        work = 12*max(len(ids[a]),len(ids[b]))*(936+1728+24*classes)
        if not plan.fits_closer(work):
            break
        plan.commit(work)
    plan.check()
    return dict(steps=plan.steps,work=plan.total,next_work=work,fit=amounts(0,80),dev=amounts(80,20))


def prepare(out):
    fit,dev,labels,roles = bit.truth()
    authority = read(OLD/'inputs-lock.json')
    assert not authority['formal_read'] and roles['fit']==authority['fit'] and roles['seen_diagnostic']==authority['ref']
    assert all(sha(Path(p))==h for p,h in authority['sources'].items())
    rgb = np.concatenate([fit,dev])
    path = {name:geometry_control(name) for name in ORDERS}
    rows = {name:scan(rgb,name) for name in ORDERS}
    books, costs, words, graphs, data = {},{},{},{},{}
    _,_,old_rows,_ = prior.packed.packed_streams()
    for name in ORDERS:
        np.testing.assert_array_equal(inverse(rows[name],name),rgb)
        table = out/(name+'.json')
        cost = vocab.fit_table(rows[name][:80],table)
        book = vocab.table(table)
        assert len(book[1])==1280 and len(book[3])==1024
        if name=='row':
            assert book[1]==prior.med.baseline.table(prior.WORDS)[1]
            assert book[3]==read(prior.WORDS)['model']['merges']
        words[name] = [v.hex() for v in book[1]]
        books[name] = cost | dict(sha256=sha(table),size=table.stat().st_size)
        raw = list(rows[name].astype(np.int64))
        write_streams(data,name+'_raw',raw)
        graphs[name+'_raw'] = geometry(raw,np.ones(256,int),name)
        for scan_name in ORDERS:
            key = scan_name+'_bpe' if scan_name==name else scan_name+'_using_'+name
            mark = perf_counter()
            ids = vocab.encode(book,rows[scan_name])
            elapsed = perf_counter()-mark
            restored = decode_rows(book[0],[book[2][v] for v in ids],3072,256)
            np.testing.assert_array_equal(restored,rows[scan_name])
            np.testing.assert_array_equal(inverse(restored,scan_name),rgb)
            if key=='row_bpe':
                for arm,now in [('raw',raw),('bpe',ids)]:
                    for before,after in zip(list(old_rows['fit',arm])+list(old_rows['dev',arm]),now,strict=True):
                        np.testing.assert_array_equal(before,after)
            write_streams(data,key,ids)
            books[name][scan_name] = dict(encode_check_s=elapsed,decode_check_s=perf_counter()-mark-elapsed)
            graphs[key] = geometry(ids,np.array(list(map(len,book[1]))),scan_name)
    np.savez_compressed(out/'streams.npz',**data)
    for seed in SEEDS:
        costs[str(seed)] = {k:bills(streams(out,k),seed,256 if k.endswith('raw') else 1280) for k in graphs}
    ix = np.random.default_rng(291210380).choice(80,size=12)
    roster = {}
    for arm in ARMS:
        lengths = data[arm+'_lengths']
        roster[arm] = [v | {'bpe_length':int(lengths[j]),'fit_index':int(j)}
                       for v,j in zip(authority['identities'],ix,strict=True)]
    assert all(a['bpe_length']==b['bpe_length'] for a,b in zip(roster['row_bpe'],authority['identities'],strict=True))
    save(out/'geometry.json',graphs)
    save(out/'lock.json',dict(paths=path,words=words,books=books,cost=costs,fit=authority['fit'],dev=authority['ref'],
        labels=labels.tolist(),roster=roster,protocol=sha(ROOT/'protocol.md'),old=sha(OLD/'inputs-lock.json'),
        streams=sha(out/'streams.npz'),geometry=sha(out/'geometry.json'),formal_read=False))
    for key,g in graphs.items():
        print(key, {axis:sum(g[axis+'_all']['direct'][80:]) for axis in ('x','y')},
              costs[str(SEEDS[0])][key]['dev']['paid'],costs[str(SEEDS[0])][key]['steps'])


def locked(out):
    meta = read(out/'lock.json')
    assert not meta['formal_read'] and meta['protocol']==sha(ROOT/'protocol.md')
    assert meta['old']==sha(OLD/'inputs-lock.json') and meta['streams']==sha(out/'streams.npz')
    assert meta['geometry']==sha(out/'geometry.json')
    for k,book in meta['books'].items():
        assert sha(out/(k+'.json'))==book['sha256']
    return meta


def old_paths(seed,kind):
    archive = read(OLD/'inputs-lock.json')
    if kind=='raw':
        binding = archive['known'][f'36-{seed}-raw']
        pt, sample = Path(binding['path']), Path(binding['sample'])
        assert sha(pt)==binding['checkpoint_sha256'] and sha(sample)==binding['sample_sha256']
    else:
        pt = OLD/'train'/f'36-{seed}-bpe.pt'
        sample = OLD/'samples'/f'36-{seed}-bpe.npz'
        assert read(pt.with_suffix('.json'))['fit_lock_sha256']==sha(OLD/'inputs-lock.json')
    notes, panel = read(pt.with_suffix('.json')),read(sample.with_suffix('.json'))
    assert notes['checkpoint_sha256']==sha(pt)
    if kind=='bpe':
        assert panel['checkpoint_sha256']==sha(pt) and panel['sha256']==sha(sample)
    else:
        assert panel['samples_sha256']==sha(sample) and panel['arm']=='raw'
    assert panel['seed']==seed and len(panel['rows'])==panel['attempted']==12 and panel['steps']==16
    return pt, sample, panel


def train(out,seed):
    meta = locked(out)
    assert seed in SEEDS
    if seed==SEEDS[1]:
        assert read(out/f'{SEEDS[0]}-panel.json')['successes']==48
    for arm in ARMS:
        name,kind = arm.split('_')
        plan = meta['cost'][str(seed)][arm]
        rows = streams(out,arm)[:80]
        classes = 256 if kind=='raw' else 1280
        torch.manual_seed(seed)
        model = prior.NATIVE_ENDPOINT(256) if kind=='raw' else prior.init(seed)
        initial = flow.overlay(model)
        assert initial==read(OLD/'inputs-lock.json')['known'][f'36-{seed}-raw']['initial']
        if name=='row':
            path, sample, panel = old_paths(seed,kind)
            for i,(entry,key) in enumerate(zip(panel['rows'],meta['roster'][arm],strict=True)):
                assert entry['failure'] is None
                assert entry['identity']==key['identity'] and entry['flow_seed']==key['flow_seed']
                if kind=='bpe':
                    assert entry['bpe_length']==key['bpe_length'] and entry['constraint_seed']==key['constraint_seed']
            seconds = None
        else:
            path = out/f'{seed}-{arm}.pt'
            captured = {}
            with patch.object(flow.pilot,'Endpoint',return_value=model) as factory:
                _,_,_,_,seconds,_,_ = flow.train(rows,classes,classes,torch.device('cpu'),TARGET,seed=seed,
                    capture=captured,schedule=map(np.array,batches(seed,80)),
                    step_noise=lambda i:prior.old_high.noise_seed(seed,i))
                factory.assert_called_once_with(classes)
            with path.open('xb') as fp:
                torch.save(captured,fp)
        state = torch.load(path,map_location='cpu',weights_only=True)
        assert state['seed']==seed and state['device']=='cpu' and state['initial']==initial
        trace = state['trace']
        assert len(trace)==plan['steps'] and all(np.isfinite(row['loss']) for row in trace)
        assert {int(row['step']) for row in state['optimizer']['state'].values()}=={len(trace)}
        work,rng = prior.trace_check(trace,seed,rows,classes)
        assert work==plan['work']==state['total'] and torch.equal(rng,state['rng'])
        assert abs(work-TARGET)<TARGET*.05
        paid = sum(2*max(row['active_lengths']) for row in trace)
        valid = sum(sum(row['active_lengths']) for row in trace)
        head = sum(row['conv_train_flop']['head'] for row in trace)
        assert work==paid*6*(936+1728+24*classes) and head==paid*6*24*classes
        save(out/f'{seed}-{arm}.json',dict(path=str(path),sha256=sha(path),initial=initial,
            trace=trace,work=work,head=head,steps=len(trace),classes=classes,seed=seed,
            reused=name=='row',paid=paid,valid=valid,seconds=seconds,lock=sha(out/'lock.json')))
        print(arm,len(trace),paid,valid,head,work,seconds,flush=True)


def setup():
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    available = psutil.virtual_memory().available
    print('host available',available,flush=True)
    if available < 4*1024**3:
        raise RuntimeError('Host below pilot admission')
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('phase')
    args = parser.parse_args()
    return args.out,args.phase


if __name__=='__main__':
    folder,phase = setup()
    if phase=='prepare':
        prepare(folder)
    elif phase in ('train291203','train291204'):
        train(folder,int(phase[5:]))
    else:
        raise ValueError(phase)
