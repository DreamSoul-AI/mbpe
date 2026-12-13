"""Locate the probability and RGB8 effects of the frozen BPE length condition."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_fm_bpe_length_loss as previous
import cifar10_fm_bpe_slot_tail as tail


ROOT = Path('tmp/2026-12-10-cifar-bpe-length-locality')
MID, END = previous.mid, previous.END
NATIVE = MID.ROOT/'run-r02'
CACHED = previous.ROOT/'run-r01'
PROPOSAL = tail.ROOT/'run-r01'
READ, SAVE, SHA = tail.READ, tail.SAVE, tail.SHA
SIZE = 3072
SCAN = np.arange(SIZE).reshape(16,2,16,2,3).transpose(0,2,1,3,4).ravel()
STRIDE = 100_000


def exact_marginals(grouped, widths, target, suffix):
    """Integrate prefix-start and slot-width jointly for exact byte allocation."""
    count = len(grouped)
    offsets = widths-widths[0]
    extra = target-count*int(widths[0])
    logz = suffix[0,extra]
    prefix = np.full(extra+1,-np.inf)
    prefix[0] = 0.
    conditional = np.zeros_like(grouped)
    kl = np.zeros(count)
    byte_delta = np.zeros(target+1)
    cover_delta = np.zeros_like(byte_delta)
    for i, row in enumerate(grouped):
        following = np.full_like(prefix,-np.inf)
        edges = []
        start = i*int(widths[0])
        for j, (jump, width, mass) in enumerate(zip(offsets,widths,row,strict=True)):
            span = extra+1-int(jump)
            if span<=0 or not np.isfinite(mass):
                continue
            contribution = prefix[:span]+mass
            destination = following[jump:]
            np.logaddexp(destination,contribution,out=destination)
            joint = np.exp(contribution+suffix[i+1,span-1::-1]-logz)
            conditional[i,j] = joint.sum()
            edges.append((int(width),joint))
        positive = conditional[i]>0
        q = conditional[i,positive]
        kl[i] = max(0.,float(q@(np.log(q)-row[positive])))
        for width, joint in edges:
            stop = start+len(joint)
            # Prefix lengths beyond the remaining physical support already have zero mass.
            byte_delta[start:stop] += joint*(kl[i]/width)
            byte_delta[start+width:stop+width] -= joint*(kl[i]/width)
            cover_delta[start:stop] += joint
            cover_delta[start+width:stop+width] -= joint
        prefix = following
    allocated = byte_delta.cumsum()[:-1]
    coverage = cover_delta.cumsum()[:-1]
    np.testing.assert_allclose(prefix[-1],logz,rtol=0,atol=1e-8)
    np.testing.assert_allclose(conditional.sum(1),1,rtol=0,atol=1e-8)
    np.testing.assert_allclose((conditional@widths).sum(),target,rtol=0,atol=1e-6)
    np.testing.assert_allclose(coverage,1,rtol=0,atol=1e-8)
    np.testing.assert_allclose(allocated.sum(),kl.sum(),rtol=0,atol=1e-8)
    assert allocated.min()>-1e-9 and -logz-kl.sum()>-1e-8
    return conditional,kl,allocated,coverage,float(-logz)


def fixtures():
    widths = np.array([1,2,3])
    scores = [np.log([[.6,.3,.1],[.2,.5,.3],[.25,.25,.5]]),
              np.log([[.5,.4,.1]]*3)]
    results = []
    for grouped in scores:
        for target in (3,5,6,9):
            dp = END.suffix(grouped,widths-1,target-3)
            post,kl,alloc,_,nll = exact_marginals(grouped,widths,target,dp)
            paths = [s for s in product(range(3),repeat=3) if widths[list(s)].sum()==target]
            weights = np.array([np.exp(grouped[np.arange(3),s].sum()) for s in map(np.array,paths)])
            normalizer = weights.sum()
            weights /= normalizer
            oracle = np.zeros_like(post)
            for path,mass in zip(paths,weights,strict=True):
                oracle[np.arange(3),path] += mass
            expected = np.zeros(target)
            for path,mass in zip(paths,weights,strict=True):
                start = 0
                for i,g in enumerate(path):
                    width = widths[g]
                    expected[start:start+width] += mass*kl[i]/width
                    start += width
            np.testing.assert_allclose(post,oracle,rtol=0,atol=1e-14)
            np.testing.assert_allclose(alloc,expected,rtol=0,atol=1e-14)
            np.testing.assert_allclose(nll,-np.log(normalizer),rtol=0,atol=1e-14)
            h = np.sum(np.where(post>0,-post*np.log(post.clip(1e-300)),0))
            np.testing.assert_allclose(nll-kl.sum(),h+weights@np.log(weights),rtol=0,atol=1e-14)
            results.append({'target':target,'paths':len(paths),'max_slot_share':float(kl.max()/kl.sum())})
    # One slot alone can change shape, and a symmetric panel must not appear local.
    m = np.array([[0.,-np.inf],[np.log(.1),np.log(.9)],[0.,-np.inf]])
    _,kl,_,_,nll = exact_marginals(m,np.array([1,2]),3,END.suffix(m,np.array([0,1]),0))
    np.testing.assert_allclose(kl,[0,nll,0],rtol=0,atol=1e-14)
    fixed = np.zeros((8,1))
    _,k,b,_,zero = exact_marginals(fixed,np.array([1]),8,END.suffix(fixed,np.array([0]),0))
    assert zero==0 and not k.any() and not b.any()
    try:
        END.suffix(np.full((2,2),np.log(.5)),np.array([0,2]),1)
    except ValueError:
        pass
    else:
        raise AssertionError('Zero-support parity example was accepted')
    for stride in (1,256):
        probe = (np.arange(SIZE)//stride%256).astype(np.uint8).reshape(32,32,3)
        np.testing.assert_array_equal(tail.bridge.MED.scan(probe),probe.ravel()[SCAN])
    return {'enumerated':results,'local_fixture':True,'raw_byte_zero':True,'odd_support_rejected':True,
            'full_coordinates_independently_checked':True}


def to_rgb(values):
    image = np.empty(SIZE,dtype=values.dtype)
    image[SCAN] = values
    return image.reshape(32,32,3)


def blocks(rgb):
    return rgb.reshape(4,8,4,8,3).sum(axis=(1,3,4)).ravel()


def lowpass(values):
    return values.reshape(16,2,16,2,3).mean(axis=(1,3)).repeat(2,0).repeat(2,1)


def texture_order(rgb):
    a = rgb.astype(np.float64)
    return np.argsort(blocks((a-lowpass(a))**2),kind='stable')


def shares(mass):
    mass = np.asarray(mass)
    denom = mass.sum()
    return (mass/denom).tolist() if denom>1e-12 else None


def pixel_difference(left,right,order):
    d = left.astype(np.float64)-right
    b = blocks(abs(d))
    l = lowpass(d)
    sq = (d*d).sum()
    np.testing.assert_allclose(sq,(l*l).sum()+((d-l)**2).sum(),rtol=1e-12,atol=1e-8)
    return {'MAE':float(abs(d).mean()),'exact_equal_byte_fraction':float((d==0).mean()),
            '8x8_MAE_shares':shares(b),'bottom_8_MAE_share':None if not b.sum() else float(b[-4:].sum()/b.sum()),
            'lowpass_square_share':None if not sq else float((l*l).sum()/sq),
            'smooth_to_textured_MAE':None if not b[order[-4:]].sum() else float(b[order[:4]].sum()/b[order[-4:]].sum())}


@torch.inference_mode()
def resume_original(model, saved, index):
    """Resume the archived original midpoint; match the saved masks and final RNG."""
    x = torch.from_numpy(saved[f'midpoint_ids_{index:02}'].copy())[None,:]
    rng = torch.Generator().set_state(torch.from_numpy(saved[f'midpoint_rng_{index:02}'].copy()))
    active = torch.ones_like(x,dtype=torch.bool)
    masks = saved[f'masks_{index:02}']
    for step in range(MID.MIDPOINT,MID.STEPS):
        logits = model(x,torch.full((1,),step/MID.STEPS),active).transpose(1,2)
        refresh = torch.rand(x.shape[1],generator=rng)<1/(MID.STEPS-step)
        np.testing.assert_array_equal(refresh.numpy(),masks[step].ravel())
        scores = logits[0][refresh]
        assert torch.isfinite(scores).all()
        if refresh.any():
            x[0][refresh] = torch.multinomial(scores.softmax(1),1,generator=rng).ravel()
    np.testing.assert_array_equal(rng.get_state().numpy(),saved[f'final_rng_{index:02}'])
    np.testing.assert_array_equal(x[0].numpy(),saved[f'free_ids_{index:02}'])
    assert refresh.all()
    return logits[0].numpy()


def metrics(grouped,widths,post,kl,byte_map,nll,order):
    physical = blocks(to_rgb(byte_map))
    slot_parts = lambda n: shares([a.sum() for a in np.array_split(kl,n)])
    posterior_means = post@widths
    prior_means = np.exp(grouped)@widths
    return {'nll':nll,'marginal_kl':float(kl.sum()),'total_correlation':float(nll-kl.sum()),
            'fraction_marginal':float(kl.sum()/nll) if nll>1e-12 else None,
            'slot_quarters':slot_parts(4),'slot_deciles':slot_parts(10),
            'top_10pct_slots':float(np.sort(kl)[-((len(kl)+9)//10):].sum()/kl.sum()) if kl.sum()>1e-12 else None,
            '8x8_kl_shares':shares(physical),'bottom_8_kl_share':None if kl.sum()<=1e-12 else float(physical[-4:].sum()/kl.sum()),
            'smooth_to_textured_kl':None if physical[order[-4:]].sum()<=1e-12 else float(physical[order[:4]].sum()/physical[order[-4:]].sum()),
            'mean_slot_tv':float(np.abs(post-np.exp(grouped)).sum()/(2*len(post))),
            'prior_mean_bytes':float(prior_means.sum()),'posterior_mean_bytes':float(posterior_means.sum())}


def real_native(saved, index, row, logits, codec, cached):
    widths = np.array(list(map(len,codec[1])))
    logp,grouped,lens,inv = END.prepare(logits,widths,len(logits))
    if sha256(logits.tobytes()).hexdigest()!=row['score_sha256']:
        raise AssertionError('Archive checksum mismatch for native logits')
    extra = SIZE-len(logits)*int(lens[0]); dp = END.suffix(grouped,lens-lens[0],extra)
    q,kl,byte_map,coverage,nll = exact_marginals(grouped,lens,SIZE,dp)
    np.testing.assert_allclose(nll,row['negative_log_mass'],rtol=0,atol=1e-8)
    if cached is not None:
        np.testing.assert_allclose(q,cached,rtol=0,atol=1e-9)
    # Materialize word-class rows briefly on one fixed identity per cell for a separate equality check.
    if index==0:
        r = np.exp(logp-grouped[:,inv])*q[:,inv]
        np.testing.assert_allclose(r.sum(1),1,rtol=0,atol=1e-8)
        np.testing.assert_allclose(.5*abs(r-np.exp(logp)).sum(1),.5*abs(q-np.exp(grouped)).sum(1),rtol=0,atol=1e-9)
    rng = row['constraint_seed']
    exact = END.exact_sample(logp,widths-lens[0],dp,extra,rng)
    alternative = END.exact_sample(logp,widths-lens[0],dp,extra,rng+STRIDE)
    anchor = END.exact_sample(logp,widths-lens[0],dp,extra,rng+2*STRIDE)
    legacy = saved[f'reach_ids_{index:02}']
    reach = MID.shards.pilot.reachability(widths,len(exact))
    np.testing.assert_array_equal(MID.shards.pilot.feasible_sample(logits,widths,reach,rng),legacy)
    images = [tail.rgb_bpe(x,codec[1],codec)[0] for x in (exact,legacy,alternative,anchor)]
    np.testing.assert_array_equal(exact,saved[f'exact_ids_{index:02}'])
    np.testing.assert_array_equal(images[0],saved[f'exact_rgb_{index:02}'])
    np.testing.assert_array_equal(images[1],saved[f'reach_rgb_{index:02}'])
    order = texture_order(images[3]); free = saved[f'free_ids_{index:02}']
    free_n = int(widths[free].sum()); assert free_n==row['free_bytes']
    free_rgb = tail.rgb_bpe(free,codec[1],codec)[0] if free_n==SIZE else None
    result = metrics(grouped,lens,q,kl,byte_map,nll,order)|{
        'free_length':free_n,'free_rgb8_legal':free_rgb is not None,'exact_rgb8_legal':True,'legacy_rgb8_legal':True,
        'exact_vs_legacy_token_fraction':float((exact!=legacy).mean()),'exact_vs_free_token_fraction':float((exact!=free).mean()),
        'exact_vs_legacy':pixel_difference(images[0],images[1],order),
        'exact_vs_exact':pixel_difference(images[0],images[2],order),
        'exact_vs_free':None if free_rgb is None else pixel_difference(images[0],free_rgb,order)}
    return result, {'p_width':np.exp(grouped),'q_width':q,'slot_kl':kl,'byte_kl':byte_map,'coverage':coverage,'widths':lens,
        'exact_ids':exact,'legacy_ids':legacy,'alt_ids':alternative,'texture_ids':anchor,'texture_order':order,
        'rgb':np.stack(images)}


def real_bridge(saved,index,row,codec):
    name = f'{index:02}-'
    grouped, lens = (saved[name+k] for k in ('grouped_log_probabilities','width_values'))
    extra = SIZE-len(grouped)*int(lens[0]); dp = END.suffix(grouped,lens-lens[0],extra)
    q,kl,byte_map,coverage,nll = exact_marginals(grouped,lens,SIZE,dp)
    np.testing.assert_allclose(nll,row['negative_log_mass'],rtol=0,atol=1e-8)
    images, streams = [], []
    widths = np.array(list(map(len,codec[1])))
    for j in range(4):
        ids = saved[f'{name}{j}-exact-ids']
        rgb,_ = tail.rgb_bpe(ids,codec[1],codec)
        np.testing.assert_array_equal(rgb,saved[f'{name}{j}-exact-rgb8'])
        free = saved[f'{name}{j}-free-ids']
        assert int(widths[free].sum())==row['draws'][j]['free_length']
        np.testing.assert_array_equal(tail.expand(free,codec[1]),saved[f'{name}{j}-free-bytes'])
        images.append(rgb); streams.append(ids)
    order = texture_order(images[2]); free = row['draws'][0]['free_length']
    result = metrics(grouped,lens,q,kl,byte_map,nll,order)|{
        'old_bridge_failure':row['old_bridge_failure'],'old_bridge_gate_passes':[x['passes_old_bridge_gate'] for x in row['draws']],
        'free_lengths':[x['free_length'] for x in row['draws']],'free_length':free,'free_rgb8_legal':free==SIZE,
        'exact_rgb8_legal':True,'original_valid_exact_draws':len(images),
        'exact_vs_exact':pixel_difference(images[0],images[1],order)}
    return result, {'p_width':np.exp(grouped),'q_width':q,'slot_kl':kl,'byte_kl':byte_map,'coverage':coverage,'widths':lens,
        'exact_ids':streams[0],'alt_ids':streams[1],'texture_ids':streams[2],'texture_order':order,'rgb':np.stack(images)}


def run(out):
    start = perf_counter()
    lock = READ(NATIVE/'lock.json')
    authority = READ(MID.SOURCE/'lock.json')
    assert lock['source_lock_sha256']==SHA(MID.SOURCE/'lock.json') and not lock['formal_or_sealed_read']
    assert lock['panels']==authority['panels'] and lock['fit']==authority['fit'] and len(lock['fit'])==80
    assert lock['vocabulary_sha256']==SHA(MID.PAIR.WORDS) and lock['native_sampler_sha256']==SHA(Path(MID.shards.__file__))
    codec = MID.PAIR.med.baseline.table(MID.PAIR.WORDS)
    models,bindings = MID.load_models(authority)
    assert lock['checkpoints']==bindings
    checks = fixtures()
    proposal = READ(PROPOSAL/'report.json')
    assert proposal['lock_sha256']==SHA(PROPOSAL/'lock.json') and not proposal['formal_or_sealed_read']
    old = {(r['panel'],r['seed'],r['archived_index']):r for r in proposal['rows']}
    cached = READ(CACHED/'endpoint-replay.json')
    out.mkdir(exist_ok=False)
    SAVE(out/'lock.json',{'protocol_sha256':SHA(ROOT/'protocol.md'),'script_sha256':SHA(Path(__file__)),
         'native_lock_sha256':SHA(NATIVE/'lock.json'),'proposal_report_sha256':SHA(PROPOSAL/'report.json'),
         'full_logits_receipt_sha256':SHA(CACHED/'endpoint-replay.json'),'formal_or_sealed_read':False,
         'reference_images_read':False,'image_quality_scored':False,'checkpoints':bindings,
         'real_midpoint_legal_attempts':48,'real_endpoints':96,'fixtures':checks})
    rows, hashes, failed = [], {}, []
    for panel,keys in lock['panels'].items():
        for seed in MID.SEEDS:
            for kind in ('L','H','cut12'):
                payload, cell_rows = {}, []
                if kind=='cut12':
                    file = PROPOSAL/f'{panel}-{seed}-length-readback.npz'
                    assert SHA(file)==proposal['output_digests'][file.name]
                    archive = None
                else:
                    file = NATIVE/f'{panel}-{seed}-{kind*2}.npz'
                    archive = READ(file.with_suffix('.json'))
                    assert SHA(file)==archive['sha256'] and archive['attempted']==archive['valid']==len(keys)
                with np.load(file,allow_pickle=False) as saved:
                    for i,key in enumerate(keys):
                        binding = key|{'panel':panel,'seed':seed,'stage':kind,'index':i}
                        try:
                            if kind=='cut12':
                                row = old[panel,seed,i]
                                assert all(row[k]==v for k,v in key.items())
                                report, data = real_bridge(saved,i,row,codec)
                            else:
                                row = archive['rows'][i]
                                assert all(row[k]==v for k,v in key.items())
                                expected = None
                                if panel=='main' and i==0:
                                    tag = f'{seed}-{kind}'
                                    source = CACHED/f'endpoint-{tag}.npz'
                                    assert SHA(source)==cached[tag]['artifact_sha256'] and cached[tag]['identity']==key
                                    with np.load(source,allow_pickle=False) as store:
                                        logits = store['logits']; expected = store['posterior']
                                else:
                                    logits = resume_original(models[seed,kind],saved,i)
                                report, data = real_native(saved,i,row,logits,codec,expected)
                                report['logits_sha256'] = row['score_sha256']
                                report['logits_source'] = 'frozen archive' if expected is not None else 'verified original suffix replay'
                            cell_rows.append(binding|report|{'failure':None})
                            payload.update({f'{i:02}-{k}':v for k,v in data.items()})
                        except (AssertionError,ValueError,KeyError,IndexError) as error:
                            failure = binding|{'failure':type(error).__name__+': '+str(error)}
                            failed.append(failure); cell_rows.append(failure)
                            print('FAILED',failure,flush=True)
                name = f'{panel}-{seed}-{kind}'
                np.savez_compressed(out/f'{name}.npz',**payload)
                hashes[name] = SHA(out/f'{name}.npz')
                SAVE(out/f'{name}.json',{'input_sha256':SHA(file),'rows':cell_rows,'payload_sha256':hashes[name]})
                rows.extend(cell_rows)
                print(name,sum(r['failure'] is None for r in cell_rows),'/',len(cell_rows),flush=True)
    assert len(rows)==144
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'rows':rows,'failures':failed,'payload_sha256':hashes,
                            'elapsed_s':perf_counter()-start})
    if failed:
        raise RuntimeError('Readback failures retained in report')


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
