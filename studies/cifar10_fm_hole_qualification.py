"""Two-image qualification only. Never compare unconditional draws as reconstructions."""
from hashlib import sha256
from inspect import signature
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

import cifar10_bpe_fit_exposure as fit
import cifar10_fm_med_bpe_budget as budget
import cifar10_fm_sample_shards as native
from cifar10_fm_common_vae import archive, guard
from cifar10_fm_hilbert import read, save, scan, setup, sha
from rust_bpe_bytes import decode_rows, pack_text


CPU = budget.ROOT/'run-r01'
PHOTOS = Path('tmp/2026-12-13-cifar-common-vae/run-r01/png')
INDICES = (0,2)
PILOT = native.pilot
TIME = 15/16
HOLE = np.zeros((32,32),dtype=bool)
HOLE[12:20,12:20] = True


def row(x):
    return scan(x,'row')[0]


MASK = row(np.repeat(HOLE[:,:,None],3,axis=2))
CUTS = np.r_[0,np.flatnonzero(MASK[1:]!=MASK[:-1])+1,3072]
SPANS = list(zip(CUTS[:-1],CUTS[1:],strict=True))


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def encode(book,x,arm):
    if arm=='raw':
        return x.astype(np.int64)
    tokenizer,words,order,_ = book
    physical = tokenizer.encode(pack_text(x[None],256)[0],add_special_tokens=False).ids
    ids = np.argsort(order)[physical]
    np.testing.assert_array_equal(decode_rows(tokenizer,[order[ids]],len(x),256)[0],x)
    assert b''.join(words[i] for i in ids)==x.tobytes()
    return ids


def locked():
    receipt = read(CPU/'inputs-lock.json')
    earlier = read(budget.LOW/'protocol.json')
    assert not receipt['formal_read'] and not earlier['formal_data_read']
    assert receipt['fit']==earlier['fit'] and receipt['ref']==earlier['reference']
    assert len(receipt['fit'])==80 and len(receipt['ref'])==20 and len(set(receipt['fit']+receipt['ref']))==100
    assert sha(budget.WORDS)==receipt['sources'][str(budget.WORDS)]
    assert sha(budget.LOW/'protocol.json')==receipt['sources'][str(budget.LOW/'protocol.json')]
    book = fit.table(budget.WORDS)
    assert len(book[1])==1280 and book[1][:256]==[bytes([i]) for i in range(256)]
    assert MASK.sum()==192 and [int(t-s) for s,t in SPANS if MASK[s]]==[48]*4
    for i in range(2):
        assert all(receipt['identities'][i][k]==v for k,v in earlier['identity'][i].items())
    return receipt,book


def photo(receipt,index):
    assert index in INDICES
    with Image.open(PHOTOS/f'reference_0-{index:02d}.png') as f:
        assert f.mode=='RGB'
        rgb = np.asarray(f).copy()
    assert rgb.shape==(32,32,3) and digest(rgb)==receipt['ref'][index]
    np.testing.assert_array_equal(PILOT.pixels(row(rgb)),rgb)
    return rgb


def restore_anchor(visible):
    # Only the 2880 visible bytes are supplied. Weights below are positive integers summing to 9.
    a = np.zeros(3072,np.uint8)
    a[~MASK] = visible
    rgb = PILOT.pixels(a).astype(np.int32)
    for j in range(1,9):
        rgb[12:20,11+j] = ((9-j)*rgb[12:20,11]+j*rgb[12:20,20]+4)//9
    assert rgb.min()>=0 and rgb.max()<=255
    return rgb.astype(np.uint8)


def fragments(book,arm,visible,public):
    # The function cannot receive clean hole bytes, their tokenization or their length.
    if visible.shape!=(2880,) or public.shape!=(192,) or visible.dtype!=np.uint8 or public.dtype!=np.uint8:
        raise ValueError('Expected visible bytes and public placeholder separately')
    x = np.empty(3072,np.uint8)
    x[~MASK],x[MASK] = visible,public
    seq = [encode(book,x[i:j],arm) for i,j in SPANS]
    slots = np.asarray(list(map(len,seq)),np.int64)
    index = np.concatenate(seq)
    np.testing.assert_array_equal(PILOT.pixel_rows(book[1],index),x)
    return index,slots


def serialize(state,active,time,visible,parts,public,context):
    # Metadata excludes image hashes, class labels, experiment branch names and filenames.
    blob = bytearray()
    for data in [json.dumps(context,sort_keys=True,separators=(',',':')).encode(),
                 state.astype('<i8').tobytes(),active.astype('u1').tobytes(),time.astype('<f4').tobytes(),
                 MASK.tobytes(),visible.tobytes(),CUTS.astype('<i8').tobytes(),
                 parts.astype('<i8').tobytes(),public.tobytes()]:
        blob.extend(len(data).to_bytes(4,'little'))
        blob.extend(data)
    return bytes(blob)


def leak_probe(book,arm,x):
    # Negative control only. Full-image segmentation precedes masking.
    ids = encode(book,x,arm)
    w = np.array(list(map(len,book[1])))[ids]
    boundaries = np.r_[0,w.cumsum()]
    masked = np.diff(np.r_[0,MASK.cumsum()][boundaries])
    hit = masked>0
    state = np.where(hit,0,ids)
    active = np.ones(len(ids),bool)
    # Even the sent tensors alone exclude clean hole labels.
    payload = state.astype('<i8').tobytes()+active.tobytes()
    info = dict(n=len(ids),hidden=int(hit.sum()),mixed=int(((masked<w)&hit).sum()),
                known_erased=int(w[hit].sum()-192),state_sha=sha256(payload).hexdigest(),
                hit_sha=digest(hit),widths_sha=digest(w))
    return info,dict(masked_state=state,hit=hit,widths=w)


def feasible(words):
    # For each byte amount, collect all exact token counts. Then take the sum over four independent gaps.
    widths = sorted(set(map(len,words)))
    counts = [{0}]+[set() for _ in range(48)]
    for n in range(1,49):
        counts[n] = {k+1 for width in widths if width<=n for k in counts[n-width]}
    totals = {0}
    for _ in range(4):
        totals = {a+b for a in totals for b in counts[48]}
    assert 192 in totals and 0 not in totals
    return dict(widths=widths,one_gap=sorted(counts[48]),all_gaps=sorted(totals))


def load_arm(arm,receipt):
    earlier = receipt['known']['36-291203-raw']
    raw = arm=='raw'
    path = Path(earlier['path']) if raw else CPU/'train/36-291203-bpe.pt'
    weights = torch.load(path,map_location='cpu',weights_only=True)
    meta = read(path.with_suffix('.json'))
    assert sha(path)==meta['checkpoint_sha256']
    assert weights['seed']==meta['seed']==291203 and weights['device']=='cpu'
    assert weights['initial']==meta['initial']==earlier['initial']
    target = earlier if raw else receipt['stops']['291203']['36']
    assert weights['total']==target['work'] and len(weights['trace'])==target['steps']
    assert abs(weights['total']-2**36)<.05*2**36
    if raw:
        assert sha(path)==earlier['checkpoint_sha256']
    else:
        assert meta['fit_lock_sha256']==sha(CPU/'inputs-lock.json')
    model = PILOT.Endpoint(256 if raw else 1280)
    model.load_state_dict(weights['model'],strict=True)
    return model.eval(),dict(checkpoint=str(path),weight_sha=sha(path),seed=291203,train_work=weights['total'],
                             steps=len(weights['trace']),classes=model.head.out_channels)


def counts(model,n):
    result = {k:v//3 for k,v in budget.flow.cost(model,n).items()}
    assert sum(result.values())==2*n*(936+1728+24*model.head.out_channels)
    return result


def check_controls(out):
    guard()
    locked_data,book = locked()
    results,arrays = {},dict(mask=MASK,cuts=CUTS)
    for arm in ('raw','bpe'):
        model,meta = load_arm(arm,locked_data)
        support = feasible(book[1][:meta['classes']])
        records = []
        for i,index in enumerate(INDICES):
            guard()
            image = photo(locked_data,index)
            name = f'{arm}_{i}'
            visible = row(image)[~MASK].copy()
            noise = np.random.default_rng(38613000+i).integers(256,size=192,dtype=np.uint8)
            key = locked_data['identities'][i]
            context = dict(noise=38613000+i,checkpoint=meta['weight_sha'],time=TIME,
                           table=sha(budget.WORDS) if arm=='bpe' else None,arm=arm)
            anchor = restore_anchor(visible)
            np.testing.assert_array_equal(anchor[~HOLE],image[~HOLE])
            if arm=='raw':
                arrays[f'visible_{i}'] = visible
                arrays[f'noise_{i}'] = noise
                arrays[f'anchor_{i}'] = anchor
            else:
                np.testing.assert_array_equal(visible,arrays[f'visible_{i}'])
                np.testing.assert_array_equal(anchor,arrays[f'anchor_{i}'])
            hashes,outputs,negative = {},{},{}
            for variant in ('original','zero','white','visible_flip'):
                modified = image.copy()
                if variant in ('zero','white'):
                    modified[HOLE] = 0 if variant=='zero' else 255
                if variant=='visible_flip':
                    modified[11,12,0] ^= 1
                x = row(modified)
                known = x[~MASK].copy()
                ids,parts = fragments(book,arm,known,noise)
                state = torch.from_numpy(ids[None])
                t = torch.tensor([TIME])
                active = torch.ones_like(state,dtype=torch.bool)
                data = serialize(state.numpy(),active.numpy(),t.numpy(),known,parts,noise,context)
                hashes[variant] = sha256(data).hexdigest()
                with (out/f'{name}-{variant}.bin').open('xb') as f:
                    f.write(data)
                scores = model(state,t,active)
                assert scores.shape==(1,meta['classes'],len(ids)) and torch.isfinite(scores).all()
                outputs[variant] = digest(scores.numpy())
                if variant=='original':
                    arrays[name+'_ids'] = ids
                    arrays[name+'_parts'] = parts
                    arrays[name+'_time'] = t.numpy()
                    arrays[name+'_active'] = active.numpy()
                if variant!='visible_flip':
                    np.testing.assert_array_equal(restore_anchor(known),anchor)
                    info,case = leak_probe(book,arm,x)
                    negative[variant] = info
                    arrays.update({name+'_'+variant+'_'+k:v for k,v in case.items()})
            assert hashes['original']==hashes['zero']==hashes['white']!=hashes['visible_flip']
            assert outputs['original']==outputs['zero']==outputs['white']!=outputs['visible_flip']
            parts = arrays[name+'_parts']
            observed = int(sum(parts[::2]))
            n = 3072 if arm=='raw' else key['bpe_length']
            remaining = n-observed
            leak = len({x['state_sha'] for x in negative.values()})>1
            assert not (arm=='raw' and leak)
            records.append(dict(index=index,identity=key,photo_sha=digest(image),input_sha=hashes,logits_sha=outputs,
                visible_slots=observed,placeholder_slots=int(sum(parts[1::2])),total_probe_slots=int(sum(parts)),
                probe_conv_each=counts(model,int(sum(parts))),probe_repeats=4,
                native_slots=n,remaining=remaining,feasible=remaining in support['all_gaps'],
                negative=negative,clean_first_changed=leak,anchor_known_exact=True))
            print(arm,index,observed,remaining,leak,[(k,v['n'],v['known_erased']) for k,v in negative.items()])
        results[arm] = dict(meta=meta,rows=records,support=support)
    assert all(v['rows'][i]['photo_sha']==locked_data['ref'][index]
               for v in results.values() for i,index in enumerate(INDICES))
    archive(out/'controls.npz',arrays)
    save(out/'controls.json',dict(arms=results,protocol=sha(out.parent/'protocol.md'),lock=sha(CPU/'inputs-lock.json'),
         source=sha(Path(__file__)),arrays=sha(out/'controls.npz'),entry=str(signature(native.generate)),
         vocabulary=sha(budget.WORDS),torch=torch.__version__,numpy=np.__version__))


def replay(out):
    guard()
    source,book = locked()
    ready = read(out/'controls.json')
    assert ready['source']==sha(Path(__file__)) and ready['arrays']==sha(out/'controls.npz')
    assert ready['lock']==sha(CPU/'inputs-lock.json') and ready['protocol']==sha(out.parent/'protocol.md')
    groups,arrays = {},{}
    for arm in ('raw','bpe'):
        model,binding = load_arm(arm,source)
        assert binding==ready['arms'][arm]['meta']
        raw = arm=='raw'
        words = book[1][:binding['classes']]
        path = Path(source['known']['36-291203-raw']['sample']) if raw else CPU/'samples/36-291203-bpe.npz'
        record = read(path.with_suffix('.json'))
        assert sha(path)==record['samples_sha256' if raw else 'sha256']
        if not raw:
            assert record['checkpoint_sha256']==binding['weight_sha']
        reach = None if raw else PILOT.reachability(np.array(list(map(len,words))),max(
            x['bpe_length'] for x in source['identities'][:2]))
        rows = []
        with np.load(path) as expected:
            for i,index in enumerate(INDICES):
                guard()
                key = source['identities'][i]
                record_i = record['rows'][i]
                assert record_i['failure'] is None and record_i['identity']==key['identity']
                assert record_i['flow_seed']==key['flow_seed']
                if not raw:
                    assert all(record_i[k]==v for k,v in key.items())
                n = 3072 if raw else key['bpe_length']
                start = []
                paid = []
                def record_input(_,args):
                    state,time,active = args
                    assert torch.all(active) and state.shape==active.shape==(1,n)
                    assert float(time.item())==len(start)/16
                    start.append(state[0].numpy().copy())
                def charge(layer,args,y):
                    assert args[0].shape[2]==n and y.shape==(1,layer.out_channels,n)
                    paid.append(int(y.shape[0]*y.shape[2]*2*layer.weight.numel()))
                hooks = [model.register_forward_pre_hook(record_input)]
                hooks.extend(layer.register_forward_hook(charge) for layer in (model.input,model.body,model.head))
                extra,timing = {},{}
                endpoint = None if raw else budget.bpe_endpoint(words,book,reach,key,extra)
                tick = perf_counter()
                try:
                    result = native.generate(model,words,None,[key],timings=timing,endpoint=endpoint,device='cpu')[0]
                finally:
                    for hook in hooks:
                        hook.remove()
                elapsed = perf_counter()-tick
                status,ids,free,rgb = result
                assert status['failure'] is None and rgb.shape==(32,32,3) and rgb.dtype==np.uint8
                assert len(start)==16 and len(paid)==48
                np.testing.assert_array_equal(np.array(paid).reshape(16,3),np.tile(list(counts(model,n).values()),(16,1)))
                rng = torch.Generator().manual_seed(key['flow_seed'])
                initial = torch.randint(len(words),(n,),generator=rng).numpy()
                np.testing.assert_array_equal(initial,start[0])
                tag = f'{arm}_{i}'
                arrays[tag+'_states'] = np.stack(start)
                arrays[tag+'_active'] = np.ones((16,n),dtype=bool)
                arrays[tag+'_t'] = np.arange(16,dtype=np.float32)/16
                arrays[tag+'_conv'] = np.array(paid).reshape(16,3)
                np.testing.assert_array_equal(free,expected[f'free_{i:02d}'])
                results = [('raw' if raw else 'exact',ids,rgb)]
                if not raw:
                    results.append(('reach',extra['reach_ids'],extra['reach_rgb']))
                # No source image has been passed to the native generator. Read only for known-pixel checks.
                visible = photo(source,index)[~HOLE]
                outputs = {}
                for variant,tokens,image in results:
                    name = {'raw':'rgb','exact':'bpe','reach':'reach_rgb'}[variant]
                    idkey = 'reach_ids' if variant=='reach' else 'ids'
                    np.testing.assert_array_equal(tokens,expected[f'{idkey}_{i:02d}'])
                    np.testing.assert_array_equal(image,expected[f'{name}_{i:02d}'],strict=True)
                    np.testing.assert_array_equal(row(image),PILOT.pixel_rows(words,tokens))
                    mismatch = visible!=image[~HOLE]
                    assert mismatch.shape==(960,3)
                    outputs[variant] = dict(sha=digest(image),tokens=len(tokens),known_bytes_changed=int(mismatch.sum()),
                        known_pixels_changed=int(mismatch.any(axis=1).sum()),qualified=not bool(mismatch.any()))
                    arrays[tag+'_'+variant+'_ids'] = tokens
                    arrays[tag+'_'+variant+'_rgb'] = image
                    arrays[tag+'_'+variant+'_known_mismatch'] = mismatch
                    png = out/f'unconditional-{tag}-{variant}.png'
                    with png.open('xb') as f:
                        Image.fromarray(image).save(f,format='PNG')
                    with Image.open(png) as im:
                        np.testing.assert_array_equal(np.asarray(im),image,strict=True)
                rows.append(dict(index=index,request=key,source_sha=sha(path),all_active=True,
                     initial_sha=digest(initial),nfe=len(start),last_refresh_probability=1/(16-15),total_flop=sum(paid),
                     per_layer=np.asarray(paid).reshape(16,3).sum(0).tolist(),status=status,readback=outputs,
                     stages=timing,total_seconds=elapsed,extra_reach_seconds=extra.get('reach_seconds',0)))
                print(arm,index,n,sum(paid),outputs,flush=True)
        groups[arm] = rows
    archive(out/'native.npz',arrays)
    assert all(not data['qualified'] for arm in groups.values() for case in arm for data in case['readback'].values())
    save(out/'eligibility.json',dict(replay=groups,checks=sha(out/'controls.json'),tensors=sha(out/'native.npz'),
        production_sha=sha(Path(native.__file__)),pilot_sha=sha(Path(PILOT.__file__)),
        conditional_entry=False,known_bytes=2880,known_pixels=960,failed_cases=4,qualified_cases=0,
        withheld_scores=True,stop='No conditional sampler, no immutable observations, no per-run gap budget'))


if __name__=='__main__':
    folder,phase = setup()
    with torch.inference_mode():
        if phase=='controls':
            check_controls(folder)
        elif phase=='native':
            replay(folder)
        else:
            raise ValueError(phase)
