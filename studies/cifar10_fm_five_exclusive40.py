"""Complete the exclusive FLOP budget comparison from bound CIFAR-10 latent checkpoints."""
import argparse
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import runpy

import numpy as np
import psutil
import torch
from transformers import ViTForImageClassification, ViTImageProcessor

import cifar10_bpe_fit_exposure as bpe_codec
import cifar10_continuous_fm as continuous
from cifar10_fm_blind_decision import frequencies, kernel, sampled_effect
from cifar10_fm_cost_ledger import cost, read, sha, stop, validate_panel
from cifar10_fm_five_budget_quality import (
    ARMS, ASSET, ATTRIBUTION, BENCH, BPE_RUNS, FIT80, FROZEN, QUALITY_NAMES, RAW_HIGH, ROOT, SEED,
    discrete_pixels, features, images, mmd, one_time, rgb8,
)
from cifar10_fm_five_exclusive38 import CODECS, FIVE, OUT as LOW, cache, decoded, vq
from cifar10_fm_length_template import save

OUT = ROOT/'2026-12-08-cifar-five-exclusive40'
TARGET = 2**40
CODEC_ARMS = ('vae','vq')
CAPS = {'vae':(12105,37088),'vq':(62398,112398,162398,195306)}
PIXEL = ROOT/'2026-12-02-cifar-cont-flow-40/verified'
ROLLUP = ROOT/'2026-12-08-cifar-five-budget-quality/run-r02/cost.json'


def archive(arm):
    return ROOT/f'2026-12-02-cifar-{arm}-flow-40/verified'


def layout(arm):
    return ('trace','rows','cumulative') if arm == 'vae' else ('train','fit_indices','cumulative_conv_flop')


def configuration():
    roles = read(FROZEN)['roles']
    frozen_endpoints = read(ATTRIBUTION/'manifest.json')
    high_manifest = read(BENCH/'manifest.json')
    assert high_manifest['pairs'] == frozen_endpoints['identities'] and high_manifest['batch']==1 and high_manifest['steps']==16
    assert not high_manifest['formal_reference_or_output_read']
    low = LOW/'run-r01'
    low_evidence = read(low/'quality.json')
    assert low_evidence['identities']==[item['identity'] for item in high_manifest['pairs']]
    assert low_evidence['features_sha256']==sha(low/'features.npz') and low_evidence['quality'] is not None
    assert len(set(roles['fit'] + roles['seen_diagnostic'])) == 100
    frozen = read(ROLLUP)
    codec = one_time(roles)
    plans = {arm:stop(arm,TARGET,SEED,[],codec[arm]['exclusive_flop']) for arm in CODEC_ARMS}
    assert all(plans[arm]['steps']==CAPS[arm][-1] for arm in CODEC_ARMS)
    costs = {arm:frozen['costs'][arm]['40']['generator_flop'] for arm in ARMS}
    costs.update({arm:plans[arm]['total_flop'] for arm in CODEC_ARMS})
    validate_panel(costs,TARGET)
    pixel = read(PIXEL/'protocol.json')
    assert pixel['fit']==roles['fit'] and pixel['seed']==SEED and pixel['budget']==TARGET and not pixel['reference_loaded']
    assert read(PIXEL/'report.json')['flop']==costs['pixel']
    known = (FROZEN,ATTRIBUTION/'manifest.json',BENCH/'manifest.json',low/'quality.json',low/'features.npz',
             PIXEL/'protocol.json',PIXEL/'flow.pt',ROLLUP,OUT/'protocol.md',Path(__file__),Path(continuous.__file__),
             *CODECS.values(),CODECS['vae'].parent/'codec-endpoint.npz')
    parents = {str(path):sha(path) for path in known}
    for arm in CODEC_ARMS:
        p = archive(arm)
        for name in ('protocol.json','state-38.pt','prefix.json','report.json', 'fit-normalized.npy' if arm=='vae' else 'endpoint.npz'):
            path = p/name
            parents[str(path)] = sha(path)
    return {'roles':roles,'identities':high_manifest['pairs'],'plans':plans,'caps':CAPS,'costs':costs,
            'codec':codec,'parents':parents,'formal_data':False}


def validate_state(state, cursor):
    assert state['steps']==cursor and state['rng'].dtype==torch.uint8 and state['rng'].ndim==1
    p = state['optimizer']['param_groups']
    assert len(p)==1 and p[0]['lr']==.001 and p[0]['weight_decay']==.01
    optim = state['optimizer']['state']
    assert len(optim)==len(state['model']) and set(optim)==set(p[0]['params'])
    for tensor, st in zip(state['model'].values(),optim.values(),strict=True):
        assert int(st['step'])==cursor and tensor.dtype==torch.float32 and torch.isfinite(tensor).all()
        assert st['exp_avg'].shape==st['exp_avg_sq'].shape==tensor.shape
        assert torch.isfinite(st['exp_avg']).all() and torch.isfinite(st['exp_avg_sq']).all()


def ancestor(arm, plan):
    p = archive(arm)
    source = p/'state-38.pt'
    schema, rows, cumulative = layout(arm)
    cursor = CAPS[arm][0]
    prior = read(p/'protocol.json')
    assert prior['fit']==plan['roles']['fit'] and prior['seed']==SEED and prior['device']=='cuda:0'
    assert prior['codec_sha256']==plan['codec'][arm]['codec_sha256'] and not prior['reference_loaded']
    state = torch.load(source,map_location='cpu',weights_only=True)
    validate_state(state,cursor)
    bind = state['binding']
    assert bind['fit']==prior['fit'] and bind['codec_sha256']==prior['codec_sha256']
    assert bind['seed']==bind['schedule_seed']==SEED and bind['device']=='cuda:0'
    assert state['budget']==2**38 and bind['precision']=='FP32, TF32 off'
    report = read(p/'report.json')
    trace = report[schema][:CAPS[arm][-1]+1]
    assert state['total']==trace[cursor-1][cumulative]
    tiled = [pair.tolist() for pair in islice(vq.flow.groups(80),len(trace))]
    assert all(row[rows]==pair for row,pair in zip(trace,tiled,strict=True))
    frozen = cache(arm)
    if arm=='vae':
        assert bind['latent_sha256']==sha(p/'fit-normalized.npy')
        assert bind['scaling_archive_sha256']==sha(CODECS['vae'].parent/'codec-endpoint.npz')
        np.testing.assert_array_equal(frozen,np.load(p/'fit-normalized.npy',allow_pickle=False))
    else:
        assert state['initial']==report['initial_sha256'] and state['device']=='cuda:0'
        with np.load(p/'endpoint.npz',allow_pickle=False) as data:
            np.testing.assert_array_equal(frozen,data['fit_codes'])
    prior_prefix = read(p/'prefix.json')
    assert prior_prefix['prefix_steps']==cursor and prior_prefix['prefix_flop']==state['total']
    assert max(prior_prefix['loss_delta_max'],prior_prefix['weight_delta_max'])<=1e-5
    assert trace[CAPS[arm][-1]-1][cumulative]==plan['plans'][arm]['generator_flop']
    state['trace'] = trace[:cursor]
    return state,trace,frozen


def execute(arm, data, device, generator_budget, state=None):
    result = {}
    if arm=='vae':
        _,trace,stats = continuous.train(torch.from_numpy(data),device,generator_budget,resume=state,capture=result)
    else:
        _,initial,trace,total,wall,forward,peak = vq.flow.train(data,vq.codec.CODES,vq.codec.CODES,device,generator_budget,
            resume=state,capture=result)
        stats = {'flop':total,'train_s':wall,'forward_convolution_ms':forward,'allocated_peak_bytes':peak,
                 'initial_sha256':initial}
    result.update(trace=trace,steps=len(trace))
    return result,stats


def equal_states(a,b):
    for k in ('model','optimizer','rng','trace','steps','total'):
        torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)


def preflight(out):
    plan = configuration()
    checks = {}
    for arm in CODEC_ARMS:
        state, trace, frozen = ancestor(arm,plan)
        unit = sum(sum(v.values()) for v in cost(arm,frozen.shape[1])[1].values())
        old, _ = execute(arm,frozen,torch.device('cpu'),2*unit)
        # Round-trip a real 2-step CPU state, then resume to 4 steps and compare.
        path = out/f'cpu-bridge-{arm}.pt'
        torch.save(old,path)
        resumed,_ = execute(arm,frozen,torch.device('cpu'),4*unit,torch.load(path,weights_only=True))
        direct,_ = execute(arm,frozen,torch.device('cpu'),4*unit)
        equal_states(resumed,direct)
        assert resumed['total']==4*unit
        _,rows,cumulative = layout(arm)
        assert [row[rows] for row in resumed['trace']]==[row[rows] for row in trace[:4]]
        target = CAPS[arm][-1]
        fixed = plan['codec'][arm]['exclusive_flop']
        assert min(abs((target+d)*unit+fixed-TARGET) for d in (-1,1))>abs(target*unit+fixed-TARGET)
        checks[arm] = {'early_step':state['steps'],'early_flop':state['total'],'target_step':target,
            'bytes_rooted':int(frozen.nbytes),'cache_payload_sha256':sha256(frozen.tobytes()).hexdigest(),
            'early_rng_sha256':sha256(state['rng'].numpy().tobytes()).hexdigest(),'per_step_flop':unit,
            'old_trace_target_flop':trace[target-1][cumulative], 'cpu_2plus2_vs_4_exact':True,'cpu_state_sha256':sha(path)}
    checked = old_discrete(out,plan)
    save(out/'preflight.json',{**plan,'state_checks':checks,'upper_discrete_archives':checked})
    print('Bound CUDA early states and verified CPU resume, BPE stream and RGB8.',flush=True)


def path_for(out,arm,cap):
    return out/'segments'/f'{arm}-{cap}'


def train(out,arm,cap):
    plan = read(out/'preflight.json')
    assert all(sha(Path(path))==value for path,value in plan['parents'].items())
    state,historical,data = ancestor(arm,plan)
    initial_cursor = state['steps']
    marks = CAPS[arm]
    assert cap in marks[1:]
    for point in marks[1:marks.index(cap)]:
        parent = path_for(out,arm,point)
        receipt = read(parent/'train.json')
        from_path = parent/'state.pt'
        assert sha(from_path)==receipt['state_sha256']
        assert receipt['trace_sha256']==sha(parent/'trace.json') and receipt['arm']==arm
        captured = read(parent/'trace.json')
        assert receipt['from_steps']==state['steps'] and len(captured)==point-state['steps']
        trace = state['trace']+captured
        state = torch.load(from_path,map_location='cpu',weights_only=True)
        validate_state(state,point)
        assert state['preflight_sha256']==sha(out/'preflight.json') and state['arm']==arm
        state['trace'] = trace
    source = path_for(out,arm,cap)
    source.mkdir(parents=True)
    start = state['steps']
    cumulative = layout(arm)[2]
    budget = historical[cap-1][cumulative]
    assert state['total']==historical[start-1][cumulative]
    new,stats = execute(arm,data,torch.device('cuda:0'),budget,state)
    validate_state(new,cap)
    assert len(new['trace'])==cap and new['total']==budget
    actual = new.pop('trace')[start:]
    comparable = json.loads(json.dumps(actual))
    deltas = []
    for a,b in zip(comparable,historical[start:cap],strict=True):
        deltas.append(abs(a.pop('loss')-b['loss']))
        assert a=={k:v for k,v in b.items() if k!='loss'}
    assert np.isfinite(deltas).all() and max(deltas)<=1e-5
    torch.save({**new,'arm':arm,'seed':SEED,'device':'cuda:0','initial_cursor':initial_cursor,
                'preflight_sha256':sha(out/'preflight.json')},source/'state.pt')
    save(source/'trace.json',actual)
    receipt = {**stats,'arm':arm,'steps':cap,'from_steps':start,'new_steps':len(actual),'generator_flop':budget,
        'segment_flop':budget-state['total'],'prefix_loss_delta_max':max(deltas),'state_sha256':sha(source/'state.pt'),
        'trace_sha256':sha(source/'trace.json'),'initial_cursor':initial_cursor}
    if cap==marks[-1]:
        folder = out/arm
        folder.mkdir()
        torch.save({k:v.cpu() for k,v in new['model'].items()},folder/'flow.pt')
        receipt['exclusive_flop'] = budget+plan['codec'][arm]['exclusive_flop']
        assert receipt['exclusive_flop']==plan['costs'][arm]
        receipt['flow_sha256'] = sha(folder/'flow.pt')
        receipt['final_state'] = str(source/'state.pt')
        save(folder/'train.json',receipt)
    save(source/'train.json',receipt)
    print(arm,start,'->',cap,'old loss max delta',max(deltas),flush=True)


def old_discrete(out,plan):
    table = bpe_codec.table(FIT80/'fit80-bpe.json')
    assert read(BPE_RUNS[40]/'protocol.json')['vocabulary_sha256']==sha(FIT80/'fit80-bpe.json')
    base = [bytes([i]) for i in range(256)]
    panel = plan['identities']
    checked = {}
    for arm, key, words, checkpoint in (('raw','raw40',base,RAW_HIGH/'raw-40.pt'),
                                        ('bpe','bpe80-40',table[1],BPE_RUNS[40]/'bpe80-40.pt')):
        row_path = BENCH/f'gen-{key}.json'
        record = read(row_path)
        assert record['manifest_sha256']==sha(BENCH/'manifest.json')
        digest = sha(checkpoint)
        results = []
        for row,item in zip(record['rows'],panel,strict=True):
            assert all(row[k]==v for k,v in item.items()) and (row['steps'],row['tensor_batch'],row['power'],row['failure'])==(16,1,40,None)
            assert row['checkpoint_sha256']==digest
            path = Path(row['path'])
            assert sha(path)==row['sha256']
            rgb = discrete_pixels(path,words)
            bit = sha256(rgb.tobytes()).hexdigest()
            assert bit==row['rgb_sha256']
            results.append(bit)
        checked[arm] = {'checkpoint_sha256':digest,'archive_sha256':sha(row_path),'rgb_sha256':results,'verified':len(results)}
    return checked


@torch.inference_mode()
def sample(out,arm):
    plan = read(out/'preflight.json')
    measure = runpy.run_path(str(FIVE/'measure.py'))
    source = read(FIVE/'cpu/frozen.json')
    name = QUALITY_NAMES[arm]
    cpu = torch.device('cpu')
    if arm == 'pixel':
        folder = out/arm
        folder.mkdir()
        source['packages'][name]['root'] = str(PIXEL)
        assert sha(PIXEL/'flow.pt')==plan['parents'][str(PIXEL/'flow.pt')]
    else:
        folder = out/arm
        train = read(folder/'train.json')
        assert train['steps']==CAPS[arm][-1] and train['exclusive_flop']==plan['costs'][arm]
        assert train['flow_sha256']==sha(folder/'flow.pt') and sha(Path(train['final_state']))==train['state_sha256']
        source['packages'][name]['root'] = str(folder)
    package = measure['Package'](name,source)
    package.move(cpu)
    rows, arrays = [], []
    for item in plan['identities']:
        row = {'identity':item['identity'],'flow_seed':item['flow_seed'],'steps':16,'failure':None}
        try:
            packet,timing = measure['request'](package,item,None,None,cpu)
            rgb = rgb8(packet['rgb'],1)
            if arm=='pixel':
                np.testing.assert_array_equal(measure['inverse'](packet['scan_bytes']),rgb)
            else:
                payload = packet['normalized' if arm=='vae' else 'codes']
                assert np.isfinite(payload).all()
                if arm=='vq':
                    assert payload.min()>=0 and payload.max()<vq.codec.CODES
                np.testing.assert_array_equal(decoded(arm,payload,package.codec),rgb)
            row['rgb_sha256'] = sha256(rgb.tobytes()).hexdigest()
            row['timing'] = timing
            arrays.append(packet)
        except (ValueError,RuntimeError,AssertionError) as error:
            row['failure'] = f'{type(error).__name__}: {error}'
        rows.append(row)
    data = folder/'endpoint.npz'
    if arrays:
        with data.open('xb') as stream:
            np.savez_compressed(stream,**{key:np.concatenate([p[key] for p in arrays]) for key in arrays[0]})
    save(folder/'samples.json',{'rows':rows,'attempted':len(rows),'successes':len(arrays),'batch':1,'device':'cpu',
                                'rgb_archive_sha256':sha(data) if arrays else None})
    print(arm,'RGB8',len(arrays),'/',len(rows),flush=True)


def budget_response(low,high,ref,labels):
    rng = np.random.default_rng(291203047)
    rw = frequencies(rng,labels,999)
    gw = frequencies(rng,np.zeros(len(low['raw']),dtype=np.uint8),999)
    result, change, samples = {}, {}, {}
    for arm in ARMS:
        a,b = low[arm],high[arm]
        x,y = float(mmd(a,ref)),float(mmd(b,ref))
        delta = y-x
        draw = sampled_effect(kernel(b,b)-kernel(a,a),kernel(b,ref)-kernel(a,ref),gw,rw)
        change[arm],samples[arm] = delta,draw
        result[arm] = {'low':x,'high':y,'high_minus_low':delta,'basic95':(2*delta-np.quantile(draw,[.975,.025])).tolist()}
    relative = {}
    for arm in ARMS:
        if arm == 'bpe':
            continue
        delta = change[arm]-change['bpe']
        draw = samples[arm]-samples['bpe']
        relative[arm] = {'effect':delta,'basic95':(2*delta-np.quantile(draw,[.975,.025])).tolist()}
    return result,relative


@torch.inference_mode()
def score(out):
    plan = read(out/'preflight.json')
    folders = {arm:out/arm for arm in ('pixel','vae','vq')}
    assert all((folder/'samples.json').is_file() for folder in folders.values())
    assert all(sha(Path(p))==h for p,h in plan['parents'].items())
    validate_panel(plan['costs'],TARGET)
    counts, rgb = {}, {}
    ids = [x['identity'] for x in plan['identities']]
    for arm,folder in folders.items():
        receipt = read(folder/'samples.json')
        assert receipt['attempted']==len(ids) and [row['identity'] for row in receipt['rows']]==ids
        assert [row['flow_seed'] for row in receipt['rows']]==[row['flow_seed'] for row in plan['identities']]
        failed = [row for row in receipt['rows'] if row['failure']]
        assert receipt['successes']+len(failed)==len(ids)
        counts[arm] = {'attempted':len(ids),'valid':receipt['successes'],'failures':failed}
        if failed:
            continue
        path = folder/'endpoint.npz'
        assert sha(path)==receipt['rgb_archive_sha256']
        array = images(path,len(ids))
        assert [sha256(im.tobytes()).hexdigest() for im in array]==[row['rgb_sha256'] for row in receipt['rows']]
        rgb[arm] = array
    for arm,key in (('raw','raw40'),('bpe','bpe80-40')):
        row_path = BENCH/f'gen-{key}.json'
        assert sha(row_path)==plan['upper_discrete_archives'][arm]['archive_sha256']
        rgb[arm] = np.concatenate([images(Path(row['path']),1) for row in read(row_path)['rows']])
        assert [sha256(im.tobytes()).hexdigest() for im in rgb[arm]]==plan['upper_discrete_archives'][arm]['rgb_sha256']
        counts[arm] = {'attempted':len(ids),'valid':len(ids),'failures':[]}
    if set(rgb)!=set(ARMS):
        save(out/'quality.json',{'counts':counts,'quality':None,'formal_data':False})
        raise ValueError('Five-arm quality refused for a missing RGB8 endpoint')
    gallery = ROOT/'2026-12-04-cifar-codec-drift/run'
    manifest = read(gallery/'manifest.json')
    assert manifest['ref_keys']==plan['roles']['seen_diagnostic'] and not manifest['formal_reference_or_output_read']
    assert all(sha(ASSET/name)==digest for name,digest in manifest['feature_assets'].items())
    assert sha(gallery/'panel.npz')==read(gallery/'report.json')['panel_sha256']
    with np.load(gallery/'panel.npz',allow_pickle=False) as z:
        labels, truth = z['labels'],rgb8(z['truth'],20)
    assert [sha256(im.tobytes()).hexdigest() for im in truth]==manifest['ref_keys']
    assert np.bincount(labels).tolist()==[2]*10
    with np.load(LOW/'run-r01/features.npz',allow_pickle=False) as old:
        low = {arm:old[arm] for arm in ARMS}
        old_ref = old['reference']
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    evaluator = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    ref = features(truth,evaluator,processor)
    np.testing.assert_array_equal(ref,old_ref)
    high = {arm:features(value,evaluator,processor) for arm,value in rgb.items()}
    points,relative = budget_response(low,high,ref,labels)
    with (out/'features.npz').open('xb') as stream:
        np.savez_compressed(stream,reference=ref,**high)
    save(out/'quality.json',{'steps':16,'batch':1,'seed':SEED,'budget':TARGET,'costs':plan['costs'],'counts':counts,
         'identities':ids,'quality':points,'delta_relative_to_bpe':relative,'preflight_sha256':sha(out/'preflight.json'),
         'features_sha256':sha(out/'features.npz'),'formal_data':False})
    print('Five-arm across-budget development comparison complete.',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','train','sample','score'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--arm',choices=('pixel',*CODEC_ARMS))
    parser.add_argument('--cap',type=int)
    args = parser.parse_args()
    if args.phase=='train' and (args.arm not in CAPS or args.cap not in CAPS[args.arm][1:]):
        parser.error('Select a registered latent arm and checkpoint stop.')
    if args.phase=='sample' and args.arm is None:
        parser.error('Select a registered endpoint arm.')
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.phase=='train':
        train(args.out,args.arm,args.cap)
    elif args.phase=='sample':
        sample(args.out,args.arm)
    elif args.phase=='score':
        score(args.out)
    else:
        preflight(args.out)


if __name__=='__main__':
    main()
