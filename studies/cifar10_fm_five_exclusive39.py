"""Complete the two continuous CIFAR-10 midpoint arms under exclusive cost."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path
import runpy
import struct

VISIBLE_DEVICE=os.environ.get('CUDA_VISIBLE_DEVICES')

import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_continuous_fm as continuous
import cifar10_vae_continuous_fm as vae
from cifar10_fm_blind_decision import frequencies, kernel, sampled_effect
from cifar10_fm_cost_ledger import stop, validate_panel
from cifar10_fm_exclusive39 import OUT as THREE, GPU_UUID
from cifar10_fm_five_budget_quality import ARMS, ASSET, FIT80, FROZEN, ROOT, SEED, features, mmd, one_time, read, rgb8, sha
from cifar10_fm_five_exclusive38 import CODECS, FIVE, cache, codec_model, decoded, norms, vq
from cifar10_fm_five_exclusive40 import OUT as HIGH, ancestor as latent_ancestor, equal_states, validate_state
from cifar10_fm_length_template import save
from cifar10_fm_reference_coverage import OUT as COVER, array_hash

OUT=ROOT/'2026-12-08-cifar-five-exclusive39'
MID=THREE/'run-r01'
TARGET=2**39
STOPS={'pixel':8070,'vae':12878}
EARLY={'pixel':4035,'vae':12105}
PIX=ROOT/'2026-12-02-cifar-cont-flow-40/verified'
VAE=ROOT/'2026-12-02-cifar-vae-flow-40/verified'


def philox(state,steps):
    rng=struct.unpack('<QQ',bytes(state['rng'].tolist()))
    assert rng==(SEED+1,8*steps)
    return {'seed':rng[0],'offset':rng[1]}


def pixel_ancestor(roles):
    proto=read(PIX/'protocol.json')
    assert proto['fit']==roles['fit'] and proto['seed']==SEED and proto['device']=='cuda:0'
    assert proto['grid']=='2x2 RGB scan' and proto['fp32_tf32_off'] and not proto['reference_loaded']
    state=torch.load(PIX/'state-38.pt',map_location='cpu',weights_only=True)
    assert state['budget']==2**38
    validate_state(state,EARLY['pixel'])
    prefix=read(PIX/'prefix.json')
    old_sha=sha(ROOT/'2026-12-01-cifar-cont-flow-38/gpu/flow.pt')
    assert prefix['archived_weight_sha256']==state['binding']['archived_weight_sha256']==old_sha
    assert max(prefix['loss_delta_max'],prefix['weight_delta_max'])<=1e-5
    assert prefix['prefix_steps']==state['steps'] and prefix['prefix_flop']==state['total']
    binding={k:v for k,v in proto.items() if k not in ('budget','replay_from','pid')}
    assert {**binding,'archived_weight_sha256':old_sha,'schedule_seed':SEED}==state['binding']
    trace=read(PIX/'report.json')['trace'][:STOPS['pixel']+1]
    assert trace[state['steps']-1]['cumulative']==state['total']
    state['trace']=trace[:state['steps']]
    return state,trace


def start_state(arm,roles):
    if arm=='pixel':
        return pixel_ancestor(roles)
    state,trace,_=latent_ancestor('vae',read(HIGH/'run-r01/preflight.json'))
    return state,trace[:STOPS['vae']+1]


@torch.inference_mode()
def cpu_codec(fit, archived):
    network=codec_model('vae')
    location,scale=norms()
    _,_,encoded=vae.encode(network,vq.pixels(fit),vae.noise(len(fit),2))
    live=((encoded-location)/scale).flatten(1).numpy()
    np.testing.assert_allclose(live,archived,atol=1e-4,rtol=1e-4)
    assert rgb8(decoded('vae',archived,network),80).size==80*3072
    return float(np.abs(live-archived).max())


def preflight(out):
    roles=read(FROZEN)['roles']
    fit,_,seen=continuous.flow.roles.image_roles(load_diagnostic=False)
    assert seen['fit']==roles['fit'] and len(set(roles['fit']+roles['seen_diagnostic']))==100
    clean=(torch.from_numpy(fit).float()/127.5-1).numpy()
    np.testing.assert_array_equal(continuous.to_byte(torch.from_numpy(clean)).numpy(),fit)
    data={'pixel':clean,'vae':cache('vae')}
    codec=one_time(roles)['vae']
    codec_delta=cpu_codec(fit,data['vae'])
    mid=read(MID/'preflight.json')
    q=read(MID/'quality.json')
    assert q['features_sha256']==sha(MID/'features.npz') and not q['formal_reference_read']
    assert all(a['valid']==a['attempted']==12 for a in q['counts'].values())
    assert q['identities']==[i['identity'] for i in mid['identities']]
    cover=read(COVER/'run-r01/binding.json')
    assert cover['all_identities']==q['identities'] and cover['references']==roles['seen_diagnostic']
    existing=[]
    for folder in (PIX,VAE):
        existing.extend(str(item) for item in folder.glob('*39*.pt'))
    assert not existing, 'Inspect existing 2^39 checkpoint matching the frozen protocol before launching.'
    checks,targets={},{}
    for arm in STOPS:
        state,trace=start_state(arm,roles)
        rng=philox(state,EARLY[arm])
        expected=stop(arm,TARGET,SEED,[],codec['exclusive_flop'] if arm=='vae' else 0)
        assert expected['steps']==STOPS[arm] and expected['generator_flop']==trace[expected['steps']-1]['cumulative']
        pairs=[b.tolist() for b in islice(continuous.flow.groups(80),len(trace))]
        assert pairs==[r['rows'] for r in trace]
        i=expected['steps']-1
        offset=expected['fixed_flop']
        assert all(abs(trace[j]['cumulative']+offset-TARGET)>abs(expected['total_flop']-TARGET) for j in (i-1,i+1))
        unit=trace[0]['cumulative']
        x=torch.from_numpy(data[arm])
        cpu=torch.device('cpu')
        first,direct,resumed={},{},{}
        _,prefix,_=continuous.train(x,cpu,2*unit,capture=first)
        bridge_file=out/f'cpu-bridge-{arm}.pt'
        torch.save({**first,'trace':prefix},bridge_file)
        _,rr,_=continuous.train(x,cpu,4*unit,capture=resumed,resume=torch.load(bridge_file,weights_only=True))
        _,dd,_=continuous.train(x,cpu,4*unit,capture=direct)
        equal_states({**resumed,'trace':rr},{**direct,'trace':dd})
        checks[arm]={'ancestor_steps':state['steps'],'ancestor_flop':state['total'],'rng':rng,'cpu_resume_exact':True,
            'trajectory_next_pair':pairs[EARLY[arm]],'real_tensor_shape':list(data[arm].shape)}
        targets[arm]=expected
    costs={k:v['total_flop'] for k,v in mid['plans'].items()}
    costs.update({k:v['total_flop'] for k,v in targets.items()})
    validate_panel(costs,TARGET)
    path=out/'fit-inputs.npz'
    with path.open('xb') as fp:
        np.savez_compressed(fp,**data)
    assets=[FROZEN,path,Path(__file__),Path(continuous.__file__),OUT/'protocol.md',MID/'preflight.json',MID/'quality.json',
            MID/'features.npz',COVER/'run-r01/features.npz',COVER/'run-r01/pixels.npz',CODECS['vae'],CODECS['vae'].parent/'codec-endpoint.npz']
    for folder in (PIX,VAE):
        assets.extend(folder/name for name in ('state-38.pt','protocol.json','prefix.json','report.json'))
    save(out/'preflight.json',{'roles':roles,'identities':mid['identities'],'targets':targets,'costs':costs,'codec':codec,
         'binding':{str(p):sha(p) for p in assets},'checks':checks,'pixel_fit_roundtrips':80,'latent_fit_decodes':80,
         'vae_codec_cpu_delta':codec_delta,'reusable_midpoints':existing,'formal_data':False})
    print('Both midpoints and exact CPU split resume verified:',targets,flush=True)


def train(out,arm,admission):
    plan=read(out/'preflight.json'); gate=read(admission)
    assert gate['admitted'] and gate['gpu_uuid']==GPU_UUID and gate['preflight_sha256']==sha(out/'preflight.json')
    assert all(sha(Path(p))==h for p,h in plan['binding'].items()) and VISIBLE_DEVICE=='0'
    os.environ['CUDA_VISIBLE_DEVICES']=VISIBLE_DEVICE
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    state,trace=start_state(arm,plan['roles'])
    with np.load(out/'fit-inputs.npz',allow_pickle=False) as z:
        data=torch.from_numpy(z[arm])
    target=plan['targets'][arm]
    cap=target['steps']
    capture={}
    model,actual,stats=continuous.train(data,torch.device('cuda:0'),target['generator_flop'],resume=state,capture=capture)
    validate_state(capture,cap)
    rng=philox(capture,cap)
    assert stats['flop']==target['generator_flop'] and len(actual)==cap and actual[:EARLY[arm]]==state['trace']
    errors=[]
    for a,b in zip(json.loads(json.dumps(actual)),trace[:cap],strict=True):
        errors.append(abs(a.pop('loss')-b['loss']))
        assert a=={k:v for k,v in b.items() if k!='loss'}
    assert np.isfinite(errors).all() and max(errors)<=1e-5
    folder=out/arm
    folder.mkdir()
    torch.save(capture,folder/'state.pt')
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},folder/'flow.pt')
    save(folder/'trace.json',actual)
    save(folder/'train.json',{**stats,'arm':arm,'trace_sha256':sha(folder/'trace.json'),'state_sha256':sha(folder/'state.pt'),
         'ancestor_steps':EARLY[arm],'generator_flop':stats['flop'],'total_flop':target['total_flop'],
         'flow_sha256':sha(folder/'flow.pt'),'loss_delta_max':max(errors),'next_rng':rng,'admission_sha256':sha(admission)})
    print(arm,cap,target['total_flop'],max(errors),flush=True)


@torch.inference_mode()
def sample(out,arm):
    folder=out/arm
    plan=read(out/'preflight.json')
    training=read(folder/'train.json')
    assert training['arm']==arm and training['total_flop']==plan['targets'][arm]['total_flop']
    assert sha(folder/'flow.pt')==training['flow_sha256'] and sha(folder/'state.pt')==training['state_sha256']
    measure=runpy.run_path(str(FIVE/'measure.py'))
    source=read(FIVE/'cpu/frozen.json')
    name,key=('pixels_continuous','scan_bytes') if arm=='pixel' else ('vae_latent','normalized')
    source['packages'][name]['root']=str(folder)
    device=torch.device('cpu')
    package=measure['Package'](name,source)
    package.move(device)
    independent=None if arm=='pixel' else codec_model('vae')
    rows,packets=[],[]
    for item in plan['identities']:
        row={**item,'steps':16,'failure':None}
        try:
            packet,spent=measure['request'](package,item,None,None,device)
            rgb=rgb8(packet['rgb'],1)
            restored=measure['inverse'](packet[key]) if arm=='pixel' else decoded('vae',packet[key],independent)
            np.testing.assert_array_equal(rgb,restored)
            row.update(rgb_sha256=array_hash(rgb[0]),timing=spent)
            packets.append(packet)
        except (AssertionError,ValueError,RuntimeError) as error:
            row['failure']=f'{type(error).__name__}: {error}'
        rows.append(row)
    endpoint=folder/'endpoint.npz'
    if packets:
        with endpoint.open('xb') as fp:
            np.savez_compressed(fp,**{k:np.concatenate([p[k] for p in packets]) for k in ['rgb',key]})
    save(folder/'samples.json',{'rows':rows,'attempted':len(rows),'successes':len(packets),'device':'cpu','batch':1,
                              'endpoint_sha256':sha(endpoint) if packets else None})
    assert len(packets)==len(rows)==12, 'Incomplete endpoints; failures preserved'
    print(arm,'12/12 independently decoded RGB8',flush=True)


def contrasts(feat,ref,labels):
    rng=np.random.default_rng(291203047)
    rw=frequencies(rng,labels,999)
    gw=frequencies(rng,np.zeros(12,dtype=np.uint8),999)
    estimands={}
    for key,values in feat.items():
        estimands[key]=(float(mmd(values,ref)),sampled_effect(kernel(values,values),kernel(values,ref),gw,rw))
    contrasts_by_name={}
    for alt,base in [(a,None) for a in (*ARMS,'exact')]+[(p,b) for p,b in
            [('exact','raw'),('bpe','raw'),('pixel','exact'),('pixel','bpe'),('vae','exact'),('vae','bpe'),
             ('vq','exact'),('vq','bpe'),('exact','bpe')]]:
        points,draws=[],[]
        for power in (38,39,40):
            point,draw=estimands[f'{power}_{alt}']
            if base:
                value,boot=estimands[f'{power}_{base}']
                point,draw=point-value,draw-boot
            points.append(point)
            draws.append(draw)
        row={'values':points}
        for name,weights in [('low_half',[-1,1,0]),('high_half',[0,-1,1]),('curvature',[1,-2,1])]:
            point=float(np.asarray(weights)@points)
            paired=np.asarray(weights)@draws
            row[name]={'effect':point,'basic95':(2*point-np.quantile(paired,[.975,.025])).tolist()}
        contrasts_by_name[alt if base is None else f'{alt}_minus_{base}']=row
    return {k:v[0] for k,v in estimands.items()},contrasts_by_name


@torch.inference_mode()
def score(out):
    plan=read(out/'preflight.json')
    cover=COVER/'run-r01'
    with np.load(cover/'pixels.npz',allow_pickle=False) as pixels:
        truth=rgb8(pixels['reference'],20)
        labels=pixels['labels']
    with np.load(cover/'features.npz',allow_pickle=False) as old, np.load(MID/'features.npz',allow_pickle=False) as mid:
        reference=old['reference']
        np.testing.assert_array_equal(mid['reference'],reference)
        np.testing.assert_array_equal(mid['labels'],labels)
        feat={f'{p}_{arm}':old[f'{p}_{arm}'] for p in (38,40) for arm in (*ARMS,'exact')}
        for arm in ('raw','bpe','exact','vq'):
            for p in (38,40):
                np.testing.assert_array_equal(feat[f'{p}_{arm}'],mid[f'{p}_{arm}'])
            feat[f'39_{arm}']=mid[f'39_{arm}']
    assert [array_hash(im) for im in truth]==plan['roles']['seen_diagnostic']
    assert np.bincount(labels,minlength=10).tolist()==[2]*10
    processor=ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    model=ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    np.testing.assert_array_equal(features(truth,model,processor),reference)
    counts={}
    for arm in STOPS:
        folder=out/arm
        samples=read(folder/'samples.json')
        assert samples['attempted']==samples['successes']==12
        assert sha(folder/'endpoint.npz')==samples['endpoint_sha256']
        for row,item in zip(samples['rows'],plan['identities'],strict=True):
            assert row['failure'] is None and row['steps']==16 and all(row[k]==v for k,v in item.items())
        with np.load(folder/'endpoint.npz',allow_pickle=False) as z:
            images=rgb8(z['rgb'],12)
            assert [array_hash(im) for im in images]==[row['rgb_sha256'] for row in samples['rows']]
            feat[f'39_{arm}']=features(images,model,processor)
        counts[arm]={'attempted':12,'valid':12}
    result,gaps=contrasts(feat,reference,labels)
    with (out/'features.npz').open('xb') as fp:
        np.savez_compressed(fp,reference=reference,labels=labels,**feat)
    save(out/'quality.json',{'quality':result,'paired':gaps,'counts':counts,'features_sha256':sha(out/'features.npz'),
         'new_cells':list(STOPS),'reused_cells':16,'reference_count':20,'training_seed':SEED,
         'identities':[x['identity'] for x in plan['identities']],'formal_reference_read':False})
    print('Five routes and three budgets scored on the frozen development panel.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','train','sample','score'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--arm',choices=STOPS)
    parser.add_argument('--admission',type=Path)
    args=parser.parse_args()
    if args.phase in ('train','sample') and not args.arm:
        parser.error('--arm is required')
    if args.phase=='train' and not args.admission:
        parser.error('--admission is required')
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    if args.phase=='train':
        train(args.out,args.arm,args.admission)
    elif args.phase=='sample':
        sample(args.out,args.arm)
    elif args.phase=='preflight':
        preflight(args.out)
    else:
        score(args.out)


if __name__=='__main__':
    main()
