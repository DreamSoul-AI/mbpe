"""Train and score an actual CIFAR-10 midpoint at fixed exclusive cost."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

VISIBLE_DEVICE = os.environ.get('CUDA_VISIBLE_DEVICES')
import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_bpe_fit80_flow as fit80
import cifar10_discrete_fm_budget as flow
from cifar10_bpe80_seed40 import planned_trace, trace_matches, validate_slots
from cifar10_fm_blind_decision import frequencies, kernel, sampled_effect
from cifar10_fm_cost_ledger import stop
from cifar10_fm_five_budget_quality import ASSET, FROZEN, ROOT, SEED, features, mmd, one_time, read, rgb8, sha
from cifar10_fm_five_exclusive40 import OUT as HIGH, ancestor as latent_ancestor, equal_states, validate_state
from cifar10_fm_length_template import save
from cifar10_fm_reference_coverage import OUT as COVER, array_hash
from cifar10_fm_reference_growth import bpe_paths
from cifar10_fm_sample_shards import generate

OUT=ROOT/'2026-12-08-cifar-exclusive39'
RAW_ARCH=ROOT/'2026-12-02-cifar-fm-40/verified'
BPE_ARCH=ROOT/'2026-12-02-cifar-bpe-fit80-flow38/verified'
VQ_ARCH=ROOT/'2026-12-02-cifar-vq-flow-40/verified'
ARMS=('raw','bpe','vq')
POWER=39
TARGET=2**POWER
GPU_UUID='GPU-40be417d-2769-60b4-8709-697c7b825272'
EARLY={'raw':847,'bpe':243,'vq':62398}
STOPS={'raw':1693,'bpe':487,'vq':70511}
PATHS={'raw':RAW_ARCH/'raw-38.pt','bpe':BPE_ARCH/'bpe80-38.pt','vq':VQ_ARCH/'state-38.pt'}


def ancestor(arm,plan):
    if arm=='vq':
        high=read(HIGH/'run-r01/preflight.json')
        state,trace,rows=latent_ancestor('vq',high)
        validate_state(state,EARLY[arm])
        return state,rows,trace
    packet=torch.load(PATHS[arm],map_location='cpu',weights_only=True)
    assert packet['power']==38 and packet['binding']==plan['bindings'][arm]
    state=packet['state']
    assert state['device']=='cuda:0' and state['seed']==SEED and len(state['trace'])==EARLY[arm]
    validate_slots(state,EARLY[arm])
    return state,None,None


def cache(out,arm):
    with np.load(out/'fit-streams.npz',allow_pickle=False) as store:
        if arm!='bpe':
            return store[arm]
        length=store['bpe_lengths']
        return np.split(store['bpe'],np.cumsum(length)[:-1])


def preflight(out):
    _,_,words,bpe,fit_binding,_=fit80.prepare(38,SEED)
    raw,_,roles=flow.roles.image_roles(load_diagnostic=False)
    frozen=read(FROZEN)
    assert roles['fit']==fit_binding['fit_sha256']==frozen['roles']['fit'] and len(set(roles['fit']))==80
    for a,row in zip(raw,bpe,strict=True):
        assert b''.join(words[i] for i in row)==a.tobytes()
    early=read(HIGH/'run-r01/preflight.json')
    fixed=one_time(roles)['vq']['exclusive_flop']
    primary=read(COVER/'run-r01/binding.json')
    ids=read(ROOT/'2026-12-04-cifar-dev-budget24/run/manifest.json')['pairs']
    assert [row['identity'] for row in ids]==primary['all_identities']==[r['identity'] for r in early['identities']]
    assert not primary['formal_data'] and len(ids)==12
    found=list(ROOT.glob('**/bpe80-39.pt'))+list(ROOT.glob('**/raw-39.pt'))+list(ROOT.glob('**/state-39.pt'))
    assert not found, f'Potential midpoint must be inspected before replay: {found}'
    bindings={'bpe':{**fit_binding,'device':'cuda:0'},'raw':{
        'arm':'raw','classes':256,'fit_sha256':roles['fit'],'vocabulary_sha256':frozen['vocabulary_sha256'],
        'frozen_protocol_sha256':sha(FROZEN),'device':'cuda:0','training_seed':SEED,'schedule_seed':SEED,
        'batch':2,'precision':'FP32, TF32 off'}}
    blob=out/'fit-streams.npz'
    plan={'roles':roles,'bindings':bindings,'identities':ids,'raw_word_count':256,'fit_images_read':80,
          'reference_pixels_read':0,'vocabulary_sha256':fit_binding['vocabulary_sha256']}
    vq_state,vq_data,vq_trace=ancestor('vq',plan)
    with np.load(VQ_ARCH/'endpoint.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(vq_data,archive['fit_codes'])
    with blob.open('xb') as fp:
        np.savez_compressed(fp,raw=raw,bpe=np.concatenate(bpe),bpe_lengths=list(map(len,bpe)),vq=vq_data)
    clean={'raw':raw,'bpe':bpe,'vq':vq_data}
    targets, receipts, initial={}, {}, {}
    for arm in ARMS:
        lengths=list(map(len,clean[arm]))
        offset=fixed if arm=='vq' else 0
        budget=stop(arm,TARGET,SEED,lengths,offset)
        assert budget['steps']==STOPS[arm]
        schedule=planned_trace(arm,lengths,budget['steps']+1)
        prior=vq_state if arm=='vq' else ancestor(arm,plan)[0]
        rng=validate_slots(prior,EARLY[arm])
        trace_matches(prior['trace'],schedule)
        assert prior['total']==schedule[EARLY[arm]-1]['cumulative']
        i=budget['steps']-1
        assert schedule[i]['cumulative']==budget['generator_flop']
        assert all(abs(schedule[k]['cumulative']+offset-TARGET)>abs(budget['total_flop']-TARGET) for k in (i-1,i+1))
        if arm=='vq':
            assert vq_trace[i]['cumulative_conv_flop']==schedule[i]['cumulative']
        targets[arm]=budget
        initial[arm]=prior['initial']
        receipts[arm]={'ancestor_sha256':sha(PATHS[arm]),'ancestor_steps':EARLY[arm],
                       'ancestor_flop':prior['total'],'rng':rng,'next_batch':schedule[EARLY[arm]]}
    assert initial['raw']==initial['bpe']
    costs=[z['total_flop'] for z in targets.values()]
    assert (max(costs)-min(costs))*20<=TARGET and all(abs(n-TARGET)*20<=TARGET for n in costs)
    files={str(path):sha(path) for path in (*PATHS.values(),FROZEN,COVER/'run-r01/binding.json',
                 COVER/'run-r01/features.npz',OUT/'protocol.md',Path(__file__),blob,ROOT/'2026-12-04-cifar-dev-budget24/run/manifest.json')}
    save(out/'preflight.json',{**plan,'plans':targets,'ancestors':receipts,'files':files,'fit80_roundtrips':80,
                                'actual_saved_midpoints':[], 'formal_data':False})
    print({arm:(z['steps'],z['total_flop']) for arm,z in targets.items()},flush=True)


def train(out,arm,admission):
    plan=read(out/'preflight.json')
    gate=read(admission)
    assert gate['admitted'] and gate['gpu_uuid']==GPU_UUID and gate['preflight_sha256']==sha(out/'preflight.json')
    assert all(sha(Path(path))==d for path,d in plan['files'].items()) and VISIBLE_DEVICE=='0'
    os.environ['CUDA_VISIBLE_DEVICES']=VISIBLE_DEVICE
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    state,_,old_trace=ancestor(arm,plan)
    budget=plan['plans'][arm]
    rows=cache(out,arm)
    vocabulary=128 if arm=='vq' else 1280
    classes=256 if arm=='raw' else vocabulary
    capture={}
    _,initial,trace,work,elapsed,cuda_ms,peak=flow.train(rows,vocabulary,classes,torch.device('cuda:0'),
        TARGET-budget['fixed_flop'],resume=state,capture=capture)
    assert work==budget['generator_flop'] and len(trace)==budget['steps'] and initial==state['initial']
    assert trace[:EARLY[arm]]==state['trace']
    trace_matches(trace,planned_trace(arm,list(map(len,rows)),len(trace)))
    rng=validate_slots(capture,len(trace))
    delta=None
    if arm=='vq':
        delta=max(abs(a['loss']-b['loss']) for a,b in zip(trace,old_trace[:len(trace)],strict=True))
        assert delta<=1e-5
    folder=out/arm
    folder.mkdir()
    path=folder/'state.pt'
    torch.save({'state':capture,'arm':arm,'power':POWER,'binding':plan['bindings'].get(arm),
                'preflight_sha256':sha(out/'preflight.json')},path)
    save(folder/'train.json',{'arm':arm,'steps':len(trace),'ancestor_steps':EARLY[arm],'generator_flop':work,
         'total_flop':work+budget['fixed_flop'],'state_sha256':sha(path),'rng':rng,'loss_delta_old_trace':delta,
         'wall_s':elapsed,'forward_cuda_ms':cuda_ms,'peak_bytes':peak,'gate_sha256':sha(admission)})
    print(arm,len(trace),work,elapsed,flush=True)


@torch.inference_mode()
def sample(out,arm):
    plan=read(out/'preflight.json')
    location=out/arm
    receipt=read(location/'train.json')
    path=location/'state.pt'
    assert receipt['state_sha256']==sha(path) and receipt['steps']==STOPS[arm]
    network=flow.pilot.Endpoint(128 if arm=='vq' else 1280)
    if arm=='raw':
        network.head=torch.nn.Conv1d(flow.pilot.WIDTH,256,1)
    state=torch.load(path,map_location='cpu',weights_only=True)
    network.load_state_dict(state['state']['model'],strict=True)
    network.eval()
    from cifar10_fm_five_exclusive38 import codec_model,decoded
    words, cls = ([bytes([i]) for i in range(256)],256) if arm=='raw' else (None,None)
    if arm=='bpe':
        from cifar10_fm_endpoint24 import vocab_and_lengths
        words,_,digest,_=vocab_and_lengths()
        assert digest==plan['vocabulary_sha256']
        widths=np.asarray(list(map(len,words)))
        reach=flow.pilot.reachability(widths,max(x['bpe_length'] for x in plan['identities']))
    if arm=='vq':
        codec=codec_model('vq')
        assert sha(ROOT/'2026-12-01-cifar-vq-flow/matched-verified/vqvae.pt')==one_time(plan['roles'])['vq']['codec_sha256']
    rows,final=[],[]
    (location/'objects').mkdir()
    for item in plan['identities']:
        row={**item,'steps':16,'failure':None}
        try:
            if arm=='raw':
                status,ids,free,rgb=generate(network,words,None,[item])[0]
                assert status['failure'] is None
                np.testing.assert_array_equal(ids,free)
                packet={'rgb':rgb,'ids':ids}
            elif arm=='bpe':
                packet,facts=bpe_paths(network,words,widths,reach,item)
                packet['rgb']=packet.pop('bpe_rgb')
                row.update(facts)
            else:
                offset=item['flow_seed']-(flow.pilot.SEED+3)
                vq_ids,_,_,failed,_=flow.pilot.sample(network,np.full(1,64),128,np.ones(128,dtype=int),None,
                    offset,torch.device('cpu'),{},canvas=64)
                assert not failed and vq_ids.shape==(1,64) and vq_ids.min()>=0 and vq_ids.max()<128
                packet={'rgb':decoded('vq',vq_ids,codec)[0],'codes':vq_ids[0]}
            assert packet['rgb'].shape==(32,32,3) and packet['rgb'].dtype==np.uint8
            dest=location/'objects'/f"{item['identity']}.npz"
            with dest.open('xb') as fp:
                np.savez_compressed(fp,**packet)
            row.update(path=str(dest),sha256=sha(dest),rgb_sha256=array_hash(packet['rgb']))
            final.append({k:v for k,v in packet.items() if k in ('rgb','exact_rgb','codes') or (arm=='raw' and k=='ids')})
        except (ValueError,RuntimeError,AssertionError) as error:
            row['failure']=f'{type(error).__name__}: {error}'
        rows.append(row)
    path=location/'endpoint.npz'
    if final:
        with path.open('xb') as fp:
            np.savez_compressed(fp,**{k:np.stack([x[k] for x in final]) for k in final[0]})
    save(location/'samples.json',{'rows':rows,'attempted':len(rows),'successes':len(final),
         'endpoint_sha256':sha(path) if final else None,'device':'cpu','batch':1})
    print(arm,len(final),'/',len(rows),'valid RGB8',flush=True)


def gaps(feat,ref,labels):
    rng=np.random.default_rng(291203047)
    rw=frequencies(rng,labels,999)
    gw=frequencies(rng,np.zeros(12,dtype=np.uint8),999)
    result={}
    for arm in ('exact','bpe'):
        for a,b in ((arm,'raw'),('vq',arm)):
            values,draws=[],[]
            for power in (38,39,40):
                x,y=feat[f'{power}_{a}'],feat[f'{power}_{b}']
                values.append(float(mmd(x,ref)-mmd(y,ref)))
                draws.append(sampled_effect(kernel(x,x)-kernel(y,y),kernel(x,ref)-kernel(y,ref),gw,rw))
            estimates={}
            for name,w in (('low_half',[-1,1,0]),('high_half',[0,-1,1]),('curvature',[1,-2,1])):
                point=float(np.asarray(w)@values)
                paired=np.asarray(w)@draws
                estimates[name]={'effect':point,'basic95':(2*point-np.quantile(paired,[.975,.025])).tolist()}
            result[f'{a}_minus_{b}']={'gaps':values,**estimates}
    return result


@torch.inference_mode()
def score(out):
    plan=read(out/'preflight.json')
    with np.load(COVER/'run-r01/features.npz',allow_pickle=False) as stored:
        reference=stored['reference']
        feat={f'{p}_{arm}':stored[f'{p}_{arm}'] for p in (38,40) for arm in (*ARMS,'exact')}
    with np.load(COVER/'run-r01/pixels.npz',allow_pickle=False) as pixels:
        truth,labels=pixels['reference'],pixels['labels']
    assert [array_hash(im) for im in truth]==plan['roles']['seen_diagnostic']
    processor=ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    mdl=ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    np.testing.assert_array_equal(features(truth,mdl,processor),reference)
    counts={}
    for arm in ARMS:
        folder=out/arm
        bundle=read(folder/'samples.json')
        assert len(bundle['rows'])==len(plan['identities'])==12
        assert all(all(a[k]==v for k,v in b.items()) for a,b in zip(bundle['rows'],plan['identities'],strict=True))
        counts[arm]={'attempted':bundle['attempted'],'valid':bundle['successes'],
                     'failures':[row for row in bundle['rows'] if row['failure'] is not None]}
        if counts[arm]['failures']:
            continue
        assert sha(folder/'endpoint.npz')==bundle['endpoint_sha256']
        with np.load(folder/'endpoint.npz',allow_pickle=False) as data:
            im=rgb8(data['rgb'],12)
            assert [array_hash(x) for x in im]==[row['rgb_sha256'] for row in bundle['rows']]
            feat[f'39_{arm}']=features(im,mdl,processor)
            if arm=='bpe':
                feat['39_exact']=features(rgb8(data['exact_rgb'],12),mdl,processor)
    if any(record['valid']!=12 for record in counts.values()):
        save(out/'quality.json',{'counts':counts,'quality':None,'formal_reference_read':False})
        raise ValueError('Refused incomplete denominator')
    result={k:float(mmd(v,reference)) for k,v in feat.items()}
    report=gaps(feat,reference,labels)
    with (out/'features.npz').open('xb') as fp:
        np.savez_compressed(fp,reference=reference,labels=labels,**feat)
    save(out/'quality.json',{'quality':result,'paired':report,'counts':counts,'features_sha256':sha(out/'features.npz'),
          'identities':[i['identity'] for i in plan['identities']],'formal_reference_read':False})
    print('Midpoint comparisons and shared paired intervals complete.',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=('preflight','train','sample','score'))
    ap.add_argument('out',type=Path)
    ap.add_argument('--arm',choices=ARMS)
    ap.add_argument('--admission',type=Path)
    args=ap.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if args.phase=='train':
        train(args.out,args.arm,args.admission)
    elif args.phase=='sample':
        sample(args.out,args.arm)
    else:
        {'preflight':preflight,'score':score}[args.phase](args.out)


if __name__=='__main__':
    main()
