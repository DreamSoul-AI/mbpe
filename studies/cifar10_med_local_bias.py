"""Frozen, decoder-causal integer bias controls for the natural 256-class MED arm."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from itertools import islice
from pathlib import Path
from struct import Struct
from time import perf_counter, process_time
import zlib

import numpy as np
import psutil
import torch

import cifar10_fm_lifting as old
import cifar10_med_residual_codec as med
import cifar10_mosaic_entropy as wire
from cifar10_bpe80_prefix_cost import account
from cifar10_med_spatial_context import pixel_order


ROOT = Path('tmp/2026-12-11-cifar-med-local-bias')
PREVIOUS = old.ROOT/'run-r03'
ARMS = ('med','global','local')
WIDTH = 3072
SHAPE = (32,32,3)
WORDS = tuple(bytes([v]) for v in range(256))
CLOCK = tuple((3*p+c, c, p%32!=0, p>=32) for p in pixel_order(32,32) for c in range(3))
COLUMNS = np.stack(np.unravel_index([at for at,*_ in CLOCK],SHAPE),axis=1)
SIDE = Struct('<4sBBBBI')
FRAME = Struct('<4sBBBBII32sI')
SEED = 291211823
DRAW = 1999


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return sha256(value).hexdigest()


def colors(image):
    if image.shape!=SHAPE or image.dtype!=np.uint8:
        raise ValueError('Expected 32×32 RGB8')
    red,green,blue = image.transpose(2,0,1)
    return np.stack((green,red-green,blue-green),axis=2)


def rgb8(grid):
    g,dr,db = grid.transpose(2,0,1)
    return np.stack((g+dr,g,g+db),axis=2)


def sign(x):
    return (x>0).astype(np.int16)-(x<0).astype(np.int16)


def direction(left,up,corner):
    dx,dy = left-corner,up-corner
    strong = np.maximum(np.abs(dx),np.abs(dy))>=16
    return 2*((sign(dx)+1)*3+sign(dy)+1)+strong


def flatten(grid):
    return grid[tuple(COLUMNS.T)]


def rows(image):
    plane = colors(image).astype(np.int16)
    local = np.zeros(SHAPE,dtype=np.int16)
    shared = np.zeros_like(local)
    local[0,1:] = shared[0,1:] = 1
    idx = direction(plane[1:,:-1],plane[:-1,1:],plane[:-1,:-1])
    shared[1:,1:] = 2+(idx%2)
    local[1:,1:] = idx+2
    channel = np.arange(3,dtype=np.int16)
    return flatten(med.residual(image,'med')),flatten(channel*4+shared),flatten(channel*20+local)


def round_bias(sums,counts):
    prior = np.maximum(counts,1)
    magnitude = (2*np.abs(sums)+prior)//(2*prior)
    return np.clip(np.sign(sums)*magnitude,-4,4).astype(np.int8)


def fit_bias(samples):
    count = np.zeros((3,20),dtype=np.int64)
    sums = np.zeros_like(count)
    for resid,_,ctx in samples:
        vals = np.clip(((resid.astype(np.int16)+128)&255)-128,-16,16)
        np.add.at(count.ravel(),ctx,1)
        np.add.at(sums.ravel(),ctx,vals)
    inside = slice(2,None)
    global_bias = round_bias(sums[:,inside].sum(1),count[:,inside].sum(1))
    adjusted = round_bias(sums[:,inside]+32*global_bias[:,None],count[:,inside]+32)
    local = np.where(count[:,inside]>=32,adjusted,global_bias[:,None]).astype(np.int8)
    return {'med':np.empty(0,dtype=np.int8),'global':global_bias,'local':local.ravel()},count,sums


def offsets(arm,bias):
    table = np.zeros((3,20),dtype=np.int8)
    if arm=='global':
        table[:,2:] = bias[:,None]
    if arm=='local':
        table[:,2:] = bias.reshape(3,18)
    return table.ravel()


def shift(resid,full,arm,bias):
    return (resid.astype(np.int16)-offsets(arm,bias)[full]).astype(np.uint8)


def restore(ids,arm,bias):
    if ids.shape!=(WIDTH,) or ids.dtype!=np.uint8:
        raise ValueError('Expected exactly 3072 uint8 residual symbols')
    plane = np.empty(SHAPE,dtype=np.uint8)
    residual = np.empty(SHAPE,dtype=np.uint8)
    residual[tuple(COLUMNS.T)] = ids
    if arm=='med':
        return med.restore(residual,'med')
    plane[:,0] = residual[:,0]
    plane[0] = np.cumsum(residual[0],axis=0,dtype=np.uint8)
    bias_rows = offsets(arm,bias).reshape(3,20)
    for diagonal in range(2,63):
        y = np.arange(max(1,diagonal-31),min(31,diagonal-1)+1)
        x = diagonal-y
        l,u,p = (value.astype(np.int16) for value in (plane[y,x-1],plane[y-1,x],plane[y-1,x-1]))
        idx = direction(l,u,p)+2
        pred = med.med(l,u,p)
        plane[y,x] = (residual[y,x].astype(np.int16)+pred+bias_rows[np.arange(3),idx])&255
    return rgb8(plane)


class ImageCDF:
    """Provide a CDF only after committing all preceding reconstructed bytes."""
    vocab = 256

    def __init__(self,freq,arm,bias,full):
        self.cdf = self
        self.rows = np.pad(np.cumsum(freq,axis=1,dtype=np.int64),((0,0),(1,0)))
        self.bias = offsets(arm,bias).tolist()
        self.output = bytearray(WIDTH)
        self.cursor = 0
        self.pending = None
        self.full = full
        self.contexts = []

    def __getitem__(self,previous):
        if self.pending is not None:
            at,base = self.pending
            self.output[at] = (previous+base)&255
        elif previous!=256:
            raise ValueError('Missing BOS')
        if self.cursor>=WIDTH:
            raise ValueError('Context extends past final pixel')
        at,c,has_left,has_up = CLOCK[self.cursor]
        self.cursor += 1
        base,small,detail = 0,0,0
        if has_left:
            left = self.output[at-3]
            base,small,detail = left,1,1
            if has_up:
                up,corner = self.output[at-96],self.output[at-99]
                dx,dy = left-corner,up-corner
                sx,sy = (dx>0)-(dx<0),(dy>0)-(dy<0)
                strong = int(max(abs(dx),abs(dy))>=16)
                detail = 2+2*((sx+1)*3+sy+1)+strong
                small = 2+strong
                base = max(min(left,up),min(max(left,up),left+up-corner))
        self.pending = at,base+self.bias[20*c+detail]
        row = c*20+detail if self.full else c*4+small
        self.contexts.append(row)
        return self.rows[row]

    def finish(self,last):
        if self.cursor!=WIDTH:
            raise ValueError('Incomplete RGB8')
        at,base = self.pending
        self.output[at] = (int(last)+base)&255
        return rgb8(np.frombuffer(self.output,dtype=np.uint8).reshape(SHAPE))


def counts(samples,arm,bias,full=False):
    n = np.zeros((60 if full else 12,256),dtype=np.int64)
    for resid,small,big in samples:
        np.add.at(n,(big if full else small,shift(resid,big,arm,bias)),1)
    return n


def frequency(n):
    return np.stack([wire.StaticModel.fit(row).freq for row in n])


def side_data(arm,freq,bias,full):
    raw = freq.astype('<u2').tobytes()
    model = zlib.compress(raw,9)
    return SIDE.pack(b'MLB1',ARMS.index(arm),int(full),len(freq),len(bias),len(model))+bias.tobytes()+model


def read_side(packet):
    if len(packet)<SIDE.size:
        raise ValueError('Short sidecar')
    magic,tag,full,rows,n_bias,n_freq = SIDE.unpack_from(packet)
    if (magic!=b'MLB1' or tag>=len(ARMS) or full not in (0,1) or rows!=(60 if full else 12)
            or n_bias!=(0,3,54)[tag] or len(packet)!=SIDE.size+n_bias+n_freq):
        raise ValueError('Bad MED bias sidecar')
    bias = np.frombuffer(packet[SIDE.size:SIDE.size+n_bias],dtype=np.int8)
    freq = np.frombuffer(zlib.decompress(packet[SIDE.size+n_bias:]),dtype='<u2').reshape(rows,256)
    if np.any(freq==0) or np.any(freq.sum(axis=1)!=wire.TOTAL) or np.any(np.abs(bias)>4):
        raise ValueError('Bad range model')
    return ARMS[tag],freq,bias,bool(full)


def decode_frame(path,external=None):
    packet = path.read_bytes()
    if len(packet)<FRAME.size:
        raise ValueError('Short image frame')
    magic,tag,full,h,w,n,side_len,binding,crc = FRAME.unpack_from(packet)
    side = packet[FRAME.size:FRAME.size+side_len] if side_len else external
    coded = packet[FRAME.size+side_len:]
    if ((magic,h,w)!=(b'MBF1',32,32) or not side or sha256(side).digest()!=binding
            or len(coded)!=(n+7)//8 or not n or ((-n)%8 and coded[-1] & ((1<<((-n)%8))-1))):
        raise ValueError('Bad frame or padding')
    arm,freq,bias,full_side = read_side(side)
    if ARMS[tag]!=arm or full!=full_side:
        raise ValueError('Frame sidecar differs')
    decoder = ImageCDF(freq,arm,bias,full_side)
    _,ids = wire.ac.arithmetic_decode(coded,decoder,WORDS,WIDTH)
    reconstruction = decoder.finish(ids[-1])
    if zlib.crc32(reconstruction.tobytes())!=crc:
        raise ValueError('RGB8 checksum mismatch')
    return reconstruction,np.asarray(ids,dtype=np.uint8),np.asarray(decoder.contexts)


def run_image(directory,index,arm,image,sample,side,*,persist_standalone=True):
    resid,small,big = sample
    bound_arm,freq,bias,full = read_side(side)
    assert arm==bound_arm
    tick = perf_counter()
    ids = shift(resid,big,arm,bias)
    cdf = ImageCDF(freq,arm,bias,full)
    payload,bits = wire.ac.arithmetic_encode(ids,cdf)
    clock_s = perf_counter()-tick
    context = big if full else small
    np.testing.assert_array_equal(context,cdf.contexts)
    np.testing.assert_array_equal(cdf.finish(ids[-1]),image)
    p = freq[context,ids]
    nll = np.log2(wire.TOTAL/p)
    prefix = directory/f'{index:02d}-{arm}'
    records = {}
    for name,embedded in (('shared',b''),('standalone',side)):
        if not persist_standalone and embedded:
            continue
        path = prefix.with_suffix('.'+name)
        with path.open('xb') as fd:
            fd.write(FRAME.pack(b'MBF1',ARMS.index(arm),int(full),32,32,bits,len(embedded),
                                sha256(side).digest(),zlib.crc32(image.tobytes())))
            fd.write(embedded)
            fd.write(payload)
        rgb,decoded,labels = decode_frame(path,None if embedded else side)
        np.testing.assert_array_equal(decoded,ids)
        np.testing.assert_array_equal(rgb,image)
        np.testing.assert_array_equal(labels,context)
        records[name] = {'bytes':path.stat().st_size,'sha256':old.sha(path)}
    return {'nll_bits':float(nll.sum()),'nll_bpb':float(nll.mean()),'payload_bytes':len(payload),
        'arithmetic_bits':bits,'coder_seconds':clock_s,'files':records,'source_bytes':len(ids),
        'rgb_sha256':old.lifting.hash_array(image),'token_sha256':digest(ids.tobytes()),
        'full_counts':np.bincount(big,minlength=60).tolist(),
        'changed_symbols':int(np.count_nonzero(ids!=resid))}


def fits(out):
    available = old.memory()
    source = old.lifting.SOURCE/'inputs.npz'
    authority = old.read(old.lifting.SOURCE/'protocol.json')
    assert not authority['formal_data_read'] and len(set(authority['fit']+authority['reference']))==100
    with np.load(source,allow_pickle=False) as z:
        fit = np.stack([old.lifting.decode_layout(token,'raw') for token in z['raw_fit']])
    assert list(map(old.lifting.hash_array,fit))==authority['fit']
    out.mkdir(exist_ok=False)
    (out/'side').mkdir()
    (out/'fit').mkdir()
    cached = [rows(image) for image in fit]
    bias,support,sums = fit_bias(cached)
    dense = frequency(counts(cached,'med',bias['med'],full=True))
    meta = {}
    for arm in ARMS:
        model = frequency(counts(cached,arm,bias[arm]))
        shifts = offsets(arm,bias[arm])
        rotated = np.stack([np.roll(row,int(-shift_body)) for row,shift_body in zip(dense,shifts,strict=True)])
        meta[arm] = {}
        for name,distribution in (('pooled',model),('exact_direction',rotated)):
            path = out/'side'/f'{arm}-{name}.side'
            stream = side_data(arm,distribution,bias[arm],name=='exact_direction')
            path.write_bytes(stream)
            actual_arm,freq,params,_ = read_side(path.read_bytes())
            assert actual_arm==arm
            np.testing.assert_array_equal(freq,distribution)
            np.testing.assert_array_equal(params,bias[arm])
            meta[arm][name] = {'sha256':old.sha(path),'bytes':len(stream),
                'bias_bytes':len(bias[arm]),'freq_bytes':len(stream)-SIDE.size-len(bias[arm])}
    fixed = [Path(__file__),ROOT/'protocol.md',Path(med.__file__),Path(wire.ac.__file__),old.lifting.SOURCE/'protocol.json']
    old.save(out/'fit-lock.json',{'source':str(source),'source_prior_sha256':authority['sources'][str(source)],
        'fit':authority['fit'],'input_receipt':str(old.lifting.SOURCE/'protocol.json'),
        'files':{str(p):old.sha(p) for p in fixed},'support':support.tolist(),'sum_clipped':sums.tolist(),
        'bias':{k:v.tolist() for k,v in bias.items()},'side':meta,
        'dev_pixels_read':False,'formal_or_sealed_read':False,'frozen_utc':now(),'available_before':available})
    print('fit frozen', [int(np.count_nonzero(v)) for v in bias.values()],flush=True)


def controls(out,bias):
    rng = np.random.default_rng(SEED)
    allowed = [np.zeros(WIDTH,dtype=np.uint8),np.full(WIDTH,255,dtype=np.uint8),
               np.tile(np.arange(256,dtype=np.uint8),12)]
    allowed.extend(rng.integers(256,size=(12,WIDTH),dtype=np.uint8))
    previous = old.read(PREVIOUS/'lock.json')
    path = PREVIOUS/'samples/med.npz'
    notes = old.read(path.with_suffix('.json'))
    assert notes['sha256']==old.sha(path) and notes['successes']==12 and not previous['formal_or_sealed_read']
    receipt, panels, timings = {},{}, {a:[] for a in ARMS}
    with np.load(path,allow_pickle=False) as orig:
        samples = np.stack([orig[f'rgb_{i:02d}'] for i in range(12)])
        original_tokens = np.stack([orig[f'ids_{i:02d}'] for i in range(12)])
    for arm in ARMS:
        for tokens in allowed:
            image = restore(tokens,arm,bias[arm])
            residual,_,full = rows(image)
            np.testing.assert_array_equal(shift(residual,full,arm,bias[arm]),tokens)
        panels[arm] = np.stack([shift(resid,full,arm,bias[arm])
            for resid,_,full in map(rows,samples)])
        if arm=='med':
            np.testing.assert_array_equal(panels[arm],original_tokens)
    # Re-use actual native inverse code for all requests and balance warm order for each round.
    for repetition in range(3):
        for i,image in enumerate(samples):
            for next_arm in range(len(ARMS)):
                arm = ARMS[(next_arm+i+repetition)%len(ARMS)]
                start = perf_counter()
                restored = restore(panels[arm][i],arm,bias[arm])
                timings[arm].append(perf_counter()-start)
                np.testing.assert_array_equal(restored,image)
    for arm in ARMS:
        receipt[arm] = {'uniform_and_pattern_admissible_codes':len(allowed),'same_saved_med_rgb8':12,
                        'inverse_wall_seconds':timings[arm]}
    np.savez_compressed(out/'endpoint-control.npz',rgb8=samples,**panels)
    return receipt


def cv(fit):
    result = []
    for fold in range(4):
        train = [x for i,x in enumerate(fit) if i%4!=fold]
        held = [x for i,x in enumerate(fit) if i%4==fold]
        fit_params,_,_ = fit_bias(train)
        arm_result = {}
        for arm in ARMS:
            model = frequency(counts(train,arm,fit_params[arm]))
            arm_result[arm] = [float(np.log2(wire.TOTAL/model[small,shift(r,big,arm,fit_params[arm])]).mean())
                               for r,small,big in held]
        result.append({'held_fit_indices':list(range(fold,80,4)),'bpb':arm_result})
    return result


def aggregate(cases,side_bytes):
    return {arm:{'nll_bpb':float(np.mean([row['nll_bpb'] for row in cases[arm]])),
        'payload_bytes':sum(row['payload_bytes'] for row in cases[arm]),
        'shared_frame_bytes':sum(row['files']['shared']['bytes'] for row in cases[arm]),
        'actual_standalone_bytes':sum(row['files'].get('standalone',{}).get('bytes',0) for row in cases[arm]),
        'shared_plus_one_side_bytes':side_bytes[arm]+sum(row['files']['shared']['bytes'] for row in cases[arm])}
        for arm in ARMS}


def paired(draws,x):
    boot = x[draws].mean(axis=1)
    a,b = np.quantile(boot,[.025,.975])
    p = x.mean()
    return {'estimate':float(p),'basic_95':[float(2*p-b),float(2*p-a)]}


def evaluate(out):
    old.memory()
    lock = old.read(out/'fit-lock.json')
    assert not lock['formal_or_sealed_read'] and not lock['dev_pixels_read']
    for file,d in lock['files'].items():
        assert old.sha(Path(file))==d
    assert old.sha(Path(lock['source']))==lock['source_prior_sha256']
    clock = perf_counter()
    source_lock = old.read(Path(lock['input_receipt']))
    assert lock['fit']==source_lock['fit']
    with np.load(lock['source'],allow_pickle=False) as source:
        fit = np.stack([old.lifting.decode_layout(row,'raw') for row in source['raw_fit']])
        dev = source['reference']
    assert list(map(old.lifting.hash_array,dev))==source_lock['reference'] and len(dev)==20
    (out/'dev').mkdir()
    (out/'rotation').mkdir()
    sides = {}
    for arm in ARMS:
        for kind in ('pooled','exact_direction'):
            path = out/'side'/f'{arm}-{kind}.side'
            assert old.sha(path)==lock['side'][arm][kind]['sha256']
            sides[arm,kind] = path.read_bytes()
    all_rows = {}
    gathered = {}
    for name,images,kind in (('fit',fit,'pooled'),('dev',dev,'pooled'),('rotation',dev,'exact_direction')):
        if name=='rotation':
            saved = all_rows['dev']
        else:
            saved = [rows(image) for image in images]
            all_rows[name] = saved
        gathered[name] = {arm:[] for arm in ARMS}
        for i,(image,tokens) in enumerate(zip(images,saved,strict=True)):
            for arm in ARMS:
                item = run_image(out/name,i,arm,image,tokens,sides[arm,kind],persist_standalone=True)
                gathered[name][arm].append(item)
        if name=='rotation':
            for i in range(len(images)):
                np.testing.assert_allclose([gathered[name][a][i]['nll_bits'] for a in ARMS],
                    gathered[name]['med'][i]['nll_bits'],atol=1e-10,rtol=0)
        old.save(out/f'{name}-rows.json',gathered[name])
        print(name,'RGB8 files verified',len(images)*len(ARMS)*2,flush=True)

    checked = [out/'dev'/'00-local.shared',out/'bad-frame']
    blob = checked[0].read_bytes()
    for corrupt in (blob[:-1],blob+b'\0'):
        checked[1].write_bytes(corrupt)
        try:
            decode_frame(checked[1],sides['local','pooled'])
        except ValueError:
            pass
        else:
            raise AssertionError('Bad image framing went undetected')
    bias = {a:np.asarray(lock['bias'][a],dtype=np.int8) for a in ARMS}
    endpoints = controls(out,bias)
    folds = cv(all_rows['fit'])
    budget = {}
    for arm in ARMS:
        tick,cpu = perf_counter(),process_time()
        tokens = [shift(r,f,arm,bias[arm]) for r,_,f in all_rows['fit']]
        results = account(tokens,0)
        budget[arm] = results | {'probe_wall_s':perf_counter()-tick,'probe_cpu_s':process_time()-cpu}
        assert results['equal_flop']==275019300864 and results['equal_updates']==847
        assert results['probe']=={'head_shape':[2,256,3072],'registered_flop':324698112}
    totals = {k:aggregate(v,{a:len(sides[a,'exact_direction' if k=='rotation' else 'pooled']) for a in ARMS})
              for k,v in gathered.items()}
    rng = np.random.default_rng(SEED)
    draws = rng.integers(20,size=(DRAW,20))
    effects = {other:paired(draws,np.asarray([r['nll_bpb']-s['nll_bpb'] for r,s in
                zip(gathered['dev'][other],gathered['dev']['local'],strict=True)]))
                for other in ('med','global')}
    n = np.array(lock['support']).ravel()
    counts_dev = np.sum([r['full_counts'] for r in gathered['dev']['local']],axis=0)
    interior = (np.arange(60)%20)>=2
    endpoints_ratio = float(np.median(np.asarray(endpoints['local']['inverse_wall_seconds'])/
                                      np.asarray(endpoints['med']['inverse_wall_seconds'])))
    gates = {'nll':all(v['estimate']>=.05 and v['basic_95'][0]>0 for v in effects.values()),
            'physical':all(totals['dev']['local']['shared_plus_one_side_bytes']<=.99*totals['dev'][a]['shared_plus_one_side_bytes']
                           for a in ('med','global')),'exact_and_256':True,'endpoint_wall':endpoints_ratio<=1.10}
    old.save(out/'report.json',{'decision':'run_fm' if all(gates.values()) else 'hold','fit_lock_sha256':old.sha(out/'fit-lock.json'),
        'formal_or_sealed_read':False,'dev_identities':source_lock['reference'],'gates':gates,'totals':totals,
        'effects_improvement_bpb':effects,'budget':budget,'endpoints':endpoints,'four_fit_folds':folds,
        'endpoint_paired_median_wall_ratio':endpoints_ratio,'dev_fallback_symbols':int(counts_dev[interior&(n<32)].sum()),
        'dev_unseen_fit_context_symbols':int(counts_dev[interior&(n==0)].sum()),
        'dev_boundary_symbols':int(counts_dev[~interior].sum()),'dev_context_bins_sorted':counts_dev.tolist(),
        'seconds':perf_counter()-clock})
    print('gates',gates,'nll',effects,flush=True)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('fit','eval'))
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {'fit':fits,'eval':evaluate}[args.phase](args.out)
