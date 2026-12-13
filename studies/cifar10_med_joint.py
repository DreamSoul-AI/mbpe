"""Fixed 2x2 scan, common spatial contexts, real shared and standalone frames."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import cifar10_joint_pixel_codec as codec
import cifar10_fm_med_bytes as byte
from cifar10_bpe80_prefix_cost import bill, probe
from cifar10_fm_compute import CompleteBudget
from cifar10_fm_hilbert import setup, read, save, sha
from cifar10_med_local_bias import paired

ROOT = Path('tmp/2026-12-12-cifar-joint-predict')
SOURCE = byte.ROOT/'run-r01'
ARMS = codec.ARMS
STRATA = ('column','row','weak','strong')


def digest(buf):
    return sha256(buf).hexdigest()


def inputs(dev=False):
    meta = byte.locked(SOURCE)
    assert len(set(meta['fit']+meta['reference']))==100
    with np.load(SOURCE/'inputs.npz',allow_pickle=False) as pack:
        images = (pack['reference'] if dev else
                  np.stack([codec.med.offset_inverse(v,32,32) for v in pack['raw_fit']]))
    assert [digest(x.tobytes()) for x in images]==meta['reference' if dev else 'fit']
    return images


def write_sides(out,images):
    (out/'side').mkdir()
    start = perf_counter()
    w = codec.coefficients(images)
    fit_time = perf_counter()-start
    sides = {}
    for arm in ARMS:
        start = perf_counter()
        freq = codec.table(images,arm,w)
        data = codec.side(arm,freq,w)
        path = out/'side'/(arm+'.side')
        with path.open('xb') as f:
            f.write(data)
        kind,actual,params = codec.unpack(path.read_bytes())
        assert kind==arm
        np.testing.assert_array_equal(freq,actual)
        if arm=='joint':
            np.testing.assert_array_equal(w,params)
        sides[arm] = dict(bytes=len(data),sha256=sha(path),coefficient_bytes=params.nbytes,
            frequency_bytes=len(data)-codec.SIDE.size-params.nbytes,table_s=perf_counter()-start)
    return dict(sides=sides,weights=w.tolist(),fit_s=fit_time)


def fit(out):
    images = inputs()
    model = write_sides(out,images)
    binding = [Path(__file__),Path(codec.__file__),Path(codec.med.__file__),Path(codec.wire.ac.__file__),
               Path(codec.wire.__file__),Path(byte.__file__),ROOT/'protocol.md',SOURCE/'inputs.npz',
               SOURCE/'protocol.json',Path('studies/cifar10_med_local_bias.py')]
    save(out/'fit-lock.json',model | dict(sources={str(f):sha(f) for f in binding},
         fit=read(SOURCE/'protocol.json')['fit'],dev_pixels_read=False,formal_read=False,
         numpy=np.__version__,torch=torch.__version__))
    print(model,flush=True)


def locked(out):
    lock = read(out/'fit-lock.json')
    assert not lock['dev_pixels_read'] and not lock['formal_read']
    assert all(sha(Path(f))==h for f,h in lock['sources'].items())
    assert all(sha(out/'side'/f'{arm}.side')==meta['sha256'] for arm,meta in lock['sides'].items())
    return lock


def image_case(folder,index,image,blob,standalone):
    model = codec.unpack(blob)
    arm,freq,w = model
    tick = perf_counter()
    ids = codec.encode(image,arm,w)
    t1 = perf_counter()
    encoder = codec.Reader(*model)
    payload,bits = codec.wire.ac.arithmetic_encode(ids,encoder)
    t2 = perf_counter()
    np.testing.assert_array_equal(encoder.finish(ids[-1]),image)
    ctx = codec.contexts(image)
    np.testing.assert_array_equal(encoder.history,ctx)
    entropy = np.log2(codec.wire.TOTAL/freq[ctx,ids].astype(np.float64))
    error = np.abs((ids.astype(np.int32)+128)%256-128)
    bins = {}
    for i,name in enumerate(STRATA):
        mask = (ctx%4==i)
        bins[name] = dict(n=int(mask.sum()),bits=float(entropy[mask].sum()),abs_sum=int(error[mask].sum()),
                          zeros=int((ids[mask]==0).sum()))
    files = {}
    for embedded in ([False,True] if standalone else [False]):
        label = 'standalone' if embedded else 'shared'
        data = codec.frame(arm,blob,payload,bits,image,embedded)
        path = folder/f'{index:02d}-{arm}.{label}'
        with path.open('xb') as fp:
            fp.write(data)
        packet = path.read_bytes()
        start = perf_counter()
        recovered,actual,history = codec.decode(packet,None if embedded else blob)
        elapsed = perf_counter()-start
        np.testing.assert_array_equal(actual,ids)
        np.testing.assert_array_equal(history,ctx)
        np.testing.assert_array_equal(recovered,image)
        files[label] = dict(size=len(packet),sha256=sha(path),decode_s=elapsed)
    return dict(index=int(index),rgb_sha256=digest(image.tobytes()),tokens_sha256=digest(ids.tobytes()),
                nll_bits=float(entropy.sum()),bpb=float(entropy.mean()),bits=bits,bytes=len(payload),
                pad_bits=len(payload)*8-bits,files=files,strata=bins,transform_s=t1-tick,coder_s=t2-t1,
                channel_bits=[float(entropy[ctx//4==c].sum()) for c in range(3)]),ids


def panel(out,tag,images,indices,standalone):
    folder = out/tag
    folder.mkdir()
    totals,panels,streams = {},{},{}
    for arm in ARMS:
        blob = (out/'side'/f'{arm}.side').read_bytes()
        rows,tokens = zip(*(image_case(folder,i,rgb,blob,standalone)
                            for i,rgb in zip(indices,images,strict=True)),strict=True)
        streams[arm] = np.stack(tokens)
        panels[arm] = rows
        n = len(rows)*3072
        summary = {}
        for name in STRATA:
            sums = {k:sum(r['strata'][name][k] for r in rows) for k in ('n','bits','abs_sum','zeros')}
            summary[name] = sums | dict(bpb=sums['bits']/sums['n'],abs_mean=sums['abs_sum']/sums['n'])
        shared = sum(r['files']['shared']['size'] for r in rows)
        assert shared==sum(r['bytes'] for r in rows)+codec.FRAME.size*len(rows)
        totals[arm] = dict(images=len(rows),bpb=sum(r['nll_bits'] for r in rows)/n,
                arithmetic_bits=sum(r['bits'] for r in rows),payload=sum(r['bytes'] for r in rows),
                shared=shared,one_side=shared+len(blob),side=len(blob),strata=summary,
                paid=n,valid=n,decode_s=sum(r['files']['shared']['decode_s'] for r in rows),
                channel_bpb=(np.sum([r['channel_bits'] for r in rows],0)/(n//3)).tolist())
        if standalone:
            total = sum(r['files']['standalone']['size'] for r in rows)
            assert total==shared+len(blob)*len(rows)
            totals[arm]['standalone'] = total
        print(tag,arm,len(rows),totals[arm]['bpb'],totals[arm]['one_side'],flush=True)
    with (out/f'{tag}-tokens.npz').open('xb') as fp:
        np.savez_compressed(fp,**streams)
    save(out/f'{tag}-rows.json',panels)
    return panels,totals


def check_failures(out):
    sides = [(out/'side'/f'{a}.side').read_bytes() for a in ARMS]
    blob = sides[-1]
    packet = (out/'fit/00-joint.shared').read_bytes()
    rng = np.random.default_rng(291212252)
    vectors = [np.full(3072,t,np.uint8) for t in (0,1,127,128,255)]
    vectors += [np.arange(3072).astype(np.uint8),rng.integers(0,256,size=3072,dtype=np.uint8)]
    cases = {}
    for b in sides:
        model = codec.unpack(b)
        for v in vectors:
            decoded = codec.restore(v,model)
            np.testing.assert_array_equal(codec.encode(decoded,model[0],model[2]),v)
        cases[model[0]] = len(vectors)
    for bad,side in [(packet[:-1],blob),(packet+b'x',blob),(packet,sides[1]),(packet,blob[:-1]),
                     (packet[:48]+bytes([packet[48]^1])+packet[49:],blob)]:
        try:
            codec.decode(bad,side)
        except ValueError:
            continue
        raise AssertionError('Invalid frame accepted')
    for bad in [vectors[0][:-1],np.zeros(3073,np.uint8),vectors[1].astype(np.int32)]:
        try:
            codec.restore(bad,model)
        except ValueError:
            continue
        raise AssertionError('Invalid residual stream accepted')
    return dict(arbitrary=cases,rejections=8)


def cost(out):
    summary = {}
    with np.load(out/'fit-tokens.npz') as data:
        for arm in ARMS:
            rows = data[arm]
            torch.manual_seed(291203)
            model = byte.flow.pilot.Endpoint(256)
            parts = bill(model,3072)
            pair = next(byte.batches(291203,len(rows)))
            probe_result = probe(model,rows,pair,256)
            work = sum(parts.values())
            assert work==probe_result['registered_flop']==324698112 and rows.shape==(80,3072)
            plan = CompleteBudget(2**36)
            while plan.fits_closer(work):
                plan.commit(work)
            plan.check()
            assert plan.steps==212 and plan.total==68835999744
            summary[arm] = dict(layers=parts,pair=pair,probe=probe_result,classes=len(np.unique(rows)),
                steps=plan.steps,work=plan.total,paid=6144*plan.steps,valid=6144*plan.steps,
                additional_integer_mac_per_image=20181 if arm=='joint' else 0)
    return summary


def evaluate(out):
    lock = locked(out)
    _,train = panel(out,'fit',inputs(),range(80),False)
    check = check_failures(out)
    billings = cost(out)
    rows,dev = panel(out,'dev',inputs(True),range(20),True)
    for arm in ARMS:
        assert [r['rgb_sha256'] for r in rows[arm]]==read(SOURCE/'protocol.json')['reference']
    x = np.array([r['bpb'] for r in rows['med']])-np.array([r['bpb'] for r in rows['joint']])
    draws = np.random.default_rng(291212251).integers(20,size=(1999,20))
    effect = paired(draws,x)
    ratio = dev['joint']['one_side']/dev['med']['one_side']
    gates = dict(valid=True,geometry=True,nll=effect['estimate']>=.05 and effect['basic_95'][0]>0,
                 physical=ratio<=.99)
    save(out/'report.json',dict(fit=train,dev=dev,checks=check,costs=billings,paired=effect,
         gain_by_image=x.tolist(),one_side_ratio=ratio,gates=gates,run_fm=all(gates.values()),
         fit_lock=sha(out/'fit-lock.json'),formal_read=False))
    print(effect,ratio,gates,flush=True)


if __name__=='__main__':
    folder,phase = setup()
    torch.set_num_interop_threads(1)
    if phase=='fit':
        fit(folder)
    elif phase=='eval':
        evaluate(folder)
    else:
        raise ValueError(phase)
