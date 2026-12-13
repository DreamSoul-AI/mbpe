"""Freeze sample identities and test resumable output from archived discrete flows."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_bpe_discrete_fm as pilot
from cifar10_fm_cost_ledger import DENSE, FROZEN, HIGH, read, sha


COUNT = 1000
TRAINING_SEED = 291203
SHORT = tuple(range(4))


def manifest():
    frozen = read(FROZEN)
    assert frozen['seed']==TRAINING_SEED and frozen['steps']==16
    lengths = np.random.default_rng(np.random.SeedSequence([TRAINING_SEED,1000,3])).choice(
        frozen['fit_bpe_lengths'],size=COUNT)
    model_files = {}
    for power, folder in ((36,DENSE),(38,HIGH)):
        protocol = read(folder/'protocol.json')
        assert protocol['seed']==TRAINING_SEED and protocol['training_flop_target']==2**power
        assert protocol['identity']['fit']==frozen['roles']['fit'] and protocol['words_hex']==frozen['words_hex']
        for arm in ('raw','bpe'):
            path = folder/f'{arm}.pt'
            model_files[f'{arm}-{power}'] = {'path':str(path),'sha256':sha(path),'protocol_sha256':sha(folder/'protocol.json')}
    return {'training_seed':TRAINING_SEED,'formal_count':COUNT,'generated_in_this_run':list(SHORT),
        'sample_identity_domain':'independent-of-old-engineering-20','tensor_batch':1,'steps':16,
        'fit_prior_sha256':sha(FROZEN),'models':model_files,
        'samples':[{'identity':i,'flow_seed':TRAINING_SEED*10000+2*i,'constraint_seed':TRAINING_SEED*10000+2*i+1,
                    'bpe_length':int(n)} for i,n in enumerate(lengths)]}


def _all_finite_scores(scores, block_rows):
    if block_rows is None or len(scores) <= block_rows:
        return bool(torch.isfinite(scores).all())
    finite = torch.ones((), dtype=torch.bool, device=scores.device)
    for start in range(0, len(scores), block_rows):
        finite.logical_and_(torch.isfinite(scores[start:start + block_rows]).all())
    return bool(finite)


def _softmax_into_gathered_rows(scores, block_rows):
    # The caller owns this fresh boolean-index gather. A view of model
    # logits would mutate the readout, including any later endpoint consumer.
    for start in range(0, len(scores), block_rows):
        block = scores[start:start + block_rows]
        block.copy_(block.softmax(1))


@torch.inference_mode()
def generate(model, words, reach, identities, *, timings=None, endpoint=None, raw_endpoint=None,
             release_refresh_scores=False, finite_scan_block_rows=None,
             early_softmax_block_rows=None, release_early_logits=False, device='cpu'):
    if reach is not None and endpoint is not None:
        raise ValueError('Choose one endpoint constraint')
    if raw_endpoint is not None and (reach is not None or endpoint is not None):
        raise ValueError('Byte-only handoff cannot be combined with a length constraint')
    if finite_scan_block_rows is not None and (type(finite_scan_block_rows) is not int or finite_scan_block_rows < 1):
        raise ValueError('Finite scan block rows must be a positive integer')
    if early_softmax_block_rows is not None and (type(early_softmax_block_rows) is not int or early_softmax_block_rows < 1):
        raise ValueError('Early softmax block rows must be a positive integer')
    device = torch.device(device)
    cuda = device.type == 'cuda'
    if cuda:
        torch.cuda.synchronize(device)
        flow_start = torch.cuda.Event(enable_timing=True)
        flow_end = torch.cuda.Event(enable_timing=True)
        flow_start.record()
    started = perf_counter()
    widths = np.array([len(word) for word in words])
    classes = len(words)
    lengths = [item['bpe_length'] if (reach is not None or endpoint is not None) else pilot.SIZE
               for item in identities]
    canvas = max(lengths)
    rngs = [torch.Generator(device=device).manual_seed(item['flow_seed']) for item in identities]
    x = torch.zeros((len(lengths),canvas),dtype=torch.long,device=device)
    for i,(rng,n) in enumerate(zip(rngs,lengths)):
        x[i,:n] = torch.randint(classes,(n,),generator=rng,device=device)
    active = torch.arange(canvas,device=device)[None,:] < torch.as_tensor(lengths,device=device)[:,None]
    bad = {}
    for step in range(pilot.STEPS):
        early = step < pilot.STEPS - 1
        time = torch.full((len(lengths),),step/pilot.STEPS,device=device)
        logits = model(x,time,active).transpose(1,2)
        for i,(rng,n) in enumerate(zip(rngs,lengths)):
            if i in bad:
                continue
            refresh = torch.rand(n,generator=rng,device=device)<1/(pilot.STEPS-step)
            scores = logits[i,:n][refresh]
            if not _all_finite_scores(scores, finite_scan_block_rows):
                bad[i] = 'nonfinite_logits'
            elif len(scores):
                if early and early_softmax_block_rows is not None:
                    _softmax_into_gathered_rows(scores, early_softmax_block_rows)
                    picked = torch.multinomial(scores,1,generator=rng).ravel()
                    x[i,:n][refresh] = picked
                    del picked
                elif release_refresh_scores:
                    probabilities = scores.softmax(1)
                    scores = None
                    picked = torch.multinomial(probabilities,1,generator=rng).ravel()
                    del probabilities
                    x[i,:n][refresh] = picked
                    del picked
                else:
                    x[i,:n][refresh] = torch.multinomial(scores.softmax(1),1,generator=rng).ravel()
            if early and (early_softmax_block_rows is not None or release_early_logits):
                del scores
        if early and release_early_logits:
            del logits
    rows = []
    if cuda:
        flow_end.record()
        torch.cuda.synchronize(device)
    if timings is not None:
        timings['flow_s'] = perf_counter()-started
        timings['constraint_s'] = timings['decode_s'] = 0.
        if cuda:
            timings['transfer_s'] = 0.
            timings['flow_cuda_stream_ms'] = flow_start.elapsed_time(flow_end)
    for i,(item,n) in enumerate(zip(identities,lengths)):
        transfer_start = perf_counter()
        free = x[i,:n].cpu().numpy().copy()
        scores = logits[i,:n].cpu().numpy() if (reach is not None or endpoint is not None) and i not in bad else None
        if cuda and timings is not None:
            timings['transfer_s'] += perf_counter()-transfer_start
        ids = free
        failure = bad.get(i)
        if endpoint is not None and failure is None:
            rows.append(endpoint(scores, free, item, timings))
            continue
        if raw_endpoint is not None and failure is None:
            rows.append(raw_endpoint(free, item, timings))
            continue
        rgb = np.empty((0,),dtype=np.uint8)
        if failure is None and reach is not None:
            started = perf_counter()
            try:
                ids = pilot.feasible_sample(scores,widths,reach,item['constraint_seed'])
            except ValueError:
                failure = 'byte_constraint'
            if timings is not None:
                timings['constraint_s'] += perf_counter()-started
        if failure is None:
            started = perf_counter()
            try:
                raw = pilot.pixel_rows(words,ids)
                rgb = pilot.pixels(raw)
                np.testing.assert_array_equal(pilot.baseline.roles.vq.scan(rgb.transpose(2,0,1)[None])[0],raw)
            except (ValueError,AssertionError):
                rgb = np.empty((0,),dtype=np.uint8)
                failure = 'pixel_decode'
            if timings is not None:
                timings['decode_s'] += perf_counter()-started
        rows.append(({'failure':failure,'free_bytes':None if i in bad else int(widths[free].sum())},ids,free,rgb))
    return rows


def store_atomic(path, expected, result):
    status, ids, free, rgb = result
    arrays = {'ids':ids,'free':free,'rgb':rgb}
    meta = {**expected,**status,'payload_sha256':{name:hashlib.sha256(value.tobytes()).hexdigest()
                                                for name,value in arrays.items()}}
    with NamedTemporaryFile(dir=path.parent,suffix='.partial',delete=False) as handle:
        temporary = Path(handle.name)
        np.savez_compressed(handle,meta=json.dumps(meta,sort_keys=True),**arrays)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary,path)
    finally:
        temporary.unlink()


def load(path, expected, *, require_digest=True):
    with np.load(path,allow_pickle=False) as data:
        meta = json.loads(data['meta'].item())
        if any(meta.get(key)!=value for key,value in expected.items()):
            raise ValueError('Sample identity or frozen binding mismatch')
        shape=(32,32,3) if meta['failure'] is None else (0,)
        if data['rgb'].shape!=shape or data['rgb'].dtype!=np.uint8:
            raise ValueError('Unexpected endpoint shape or missing failure')
        arrays = tuple(data[name] for name in ('ids','free','rgb'))
        if require_digest and 'payload_sha256' not in meta:
            raise ValueError('Missing sample payload checksums')
        if 'payload_sha256' in meta and any(hashlib.sha256(value.tobytes()).hexdigest()!=meta['payload_sha256'].get(name)
                                            for name,value in zip(('ids','free','rgb'),arrays)):
            raise ValueError('Corrupt sample payload')
        return meta, *arrays


def receipt(directory, requested, bindings, *, complete):
    if len(requested)!=len(set(requested)) or not set(requested)<=bindings.keys():
        raise ValueError('Duplicate or unknown sample request')
    missing, records = [],[]
    for i in requested:
        path = directory/f'{i}.npz'
        if not path.is_file():
            missing.append(i)
            continue
        meta, *_ = load(path,bindings[i])
        records.append({**meta,'sha256':sha(path)})
    if (complete and missing) or set(path.stem for path in directory.glob('*.npz'))-set(map(str,bindings)):
        raise ValueError('Incomplete or unexpected shard')
    return {'requested':list(requested),'missing':missing,'samples':records,
        'failures':dict(Counter(r['failure'] for r in records if r['failure'] is not None))}


def produce(directory, ids, bindings, model, words, reach, *, inject=None):
    note = receipt(directory,ids,bindings,complete=False)
    for i in note['missing']:
        result = generate(model,words,reach,[bindings[i]])[0]
        if i==inject:
            status, used, free, _ = result
            result = ({**status,'failure':'injected_test'},used,free,np.empty((0,),dtype=np.uint8))
        store_atomic(directory/f'{i}.npz',bindings[i],result)
    return receipt(directory,ids,bindings,complete=True)


def arm_context(locked, digest, name):
    dictionary = [bytes.fromhex(word) for word in read(FROZEN)['words_hex']]
    info = locked['models'][name]
    arm = name.split('-')[0]
    model = pilot.Endpoint(len(dictionary))
    if arm=='raw':
        model.head = nn.Conv1d(pilot.WIDTH,256,1)
    path = Path(info['path'])
    if sha(path)!=info['sha256']:
        raise ValueError('Checkpoint no longer matches manifest')
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    model.eval()
    words = dictionary if arm=='bpe' else dictionary[:256]
    reach = pilot.reachability(np.array([len(word) for word in words]),max(x['bpe_length'] for x in locked['samples'])) if arm=='bpe' else None
    bindings = {i:{**locked['samples'][i],'arm_budget':name,'manifest_sha256':digest} for i in SHORT}
    return bindings,model,words,reach


def resume(out, arm, identities):
    path = out/'manifest.json'
    locked = read(path)
    if locked!=manifest():
        raise ValueError('Expected a matching frozen manifest')
    directory = out/arm/'worker'
    directory.mkdir(parents=True,exist_ok=True)
    packed = produce(directory,identities,*arm_context(locked,sha(path),arm))
    print(json.dumps(packed),flush=True)


def run(out):
    write = pilot.baseline.roles.source.write_result
    locked = manifest()
    write(out/'manifest.json',locked)
    digest = sha(out/'manifest.json')
    report = {}
    for name in locked['models']:
        tick = perf_counter()
        bindings,model,words,reach = arm_context(locked,digest,name)
        setup = perf_counter()-tick
        base = out/name
        for label in ('singles','resume'):
            (base/label).mkdir(parents=True)
        tick = perf_counter()
        for i in SHORT:
            produce(base/'singles',[i],bindings,model,words,reach)
        seconds = perf_counter()-tick
        first = produce(base/'resume',[2,0],bindings,model,words,reach,inject=2)
        checkpoint = {row['identity']:row['sha256'] for row in first['samples']}
        interrupted = receipt(base/'resume',SHORT,bindings,complete=False)
        assert interrupted['missing']==[1,3]
        try:
            receipt(base/'resume',SHORT,bindings,complete=True)
        except ValueError:
            pass
        else:
            raise AssertionError('Interrupted run incorrectly marked complete')
        final = produce(base/'resume',[3,1,2,0],bindings,model,words,reach)
        assert all(checkpoint.get(row['identity'],row['sha256'])==row['sha256'] for row in final['samples'])
        assert final['failures']=={'injected_test':1}
        tensor_batch_diff = []
        for start in (0,2):
            paired = generate(model,words,reach,[bindings[start],bindings[start+1]])
            for i,(status,ids,free,rgb) in enumerate(paired,start):
                original, canonical, proposal, expected = load(base/'singles'/f'{i}.npz',bindings[i])
                tensor_batch_diff.append({'identity':i,'status_equal':original['failure']==status['failure'],
                    'tokens_equal':bool(np.array_equal(ids,canonical)), 'free_equal':bool(np.array_equal(free,proposal)),
                    'rgb_differing_values':int((rgb!=expected).sum()) if rgb.shape==expected.shape else None})
                current, actual, actual_free, actual_rgb = load(base/'resume'/f'{i}.npz',bindings[i])
                np.testing.assert_array_equal(actual,canonical)
                np.testing.assert_array_equal(actual_free,proposal)
                if i!=2:
                    assert current['failure']==original['failure']
                    np.testing.assert_array_equal(actual_rgb,expected)
        for ids,complete,expected in (([0,0],False,bindings),(SHORT,True,{**bindings,0:{**bindings[0],'flow_seed':-1}}),
                                     ([4],False,bindings)):
            try:
                receipt(base/'resume',ids,expected,complete=complete)
            except ValueError:
                continue
            raise AssertionError('Invalid shard accepted')
        single = receipt(base/'singles',SHORT,bindings,complete=True)
        report[name] = {'canonical':single,'interrupted':interrupted,'resumed':final,'actual_b2':tensor_batch_diff,
            'cpu_canonical_s':seconds,'setup_s':setup,'projected_1000_cpu_s':setup+seconds*COUNT/len(SHORT),
            'free_wrong_bytes':sum(row['free_bytes']!=pilot.SIZE for row in single['samples'] if row['free_bytes'] is not None)}
        print(name, report[name]['actual_b2'],seconds,flush=True)
    write(out/'report.json',report)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--cpu',type=int,required=True)
    parser.add_argument('--arm',choices=('raw-36','bpe-36','raw-38','bpe-38'))
    parser.add_argument('--ids',nargs='+',type=int)
    args = parser.parse_args()
    if bool(args.arm)!=bool(args.ids):
        parser.error('--arm and --ids must be provided together')
    psutil.Process().cpu_affinity([args.cpu])
    pilot.baseline.roles.source.history.configure_cpu()
    if args.arm:
        resume(args.run,args.arm,args.ids)
    else:
        run(args.run)
