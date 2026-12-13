"""Reproduce the two missing latent runs at the common exclusive CIFAR-10 budget."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
from time import perf_counter

import numpy as np
import psutil
import torch

import cifar10_vae_continuous_fm as vae
import cifar10_discrete_fm_vq as vq
from cifar10_fm_five_budget_quality import (
    ARMS, ATTRIBUTION, FROZEN, QUALITY_NAMES, ROOT, SEED, ASSET, features,
    images, one_time, rgb8, summarize_panel,
)
from cifar10_fm_cost_ledger import cost, read, sha, stop, validate_panel
from cifar10_fm_length_template import save
from transformers import ViTForImageClassification, ViTImageProcessor

OUT = ROOT/'2026-12-08-cifar-five-exclusive38'
TARGET = 2**38
EXPECTED_STEPS = {'vae': 773, 'vq': 8113}
ROLLUP = ROOT/'2026-12-08-cifar-five-budget-quality/run-r02/cost.json'
FIVE = ROOT/'2026-12-04-cifar-five-endpoint'
PRIOR = {arm:ROOT/f'2026-12-02-cifar-{arm}-flow-38/gpu' for arm in EXPECTED_STEPS}
CODECS = {'vae': vae.RUN/'cpu/vae.pt', 'vq': vq.RUN/'matched-verified/vqvae.pt'}


def bind():
    roles = read(FROZEN)['roles']
    assert len(set(roles['fit'] + roles['seen_diagnostic'])) == 100
    costs = read(ROLLUP)
    fixed = one_time(roles)
    plans = {arm:stop(arm,TARGET,SEED,[],fixed[arm]['exclusive_flop']) for arm in EXPECTED_STEPS}
    values = {arm: costs['costs'][arm]['38']['generator_flop'] for arm in ARMS}
    files = {'source':sha(Path(__file__)), 'previous_totals':sha(ROLLUP), 'fit':sha(FROZEN),
             'feasibility':sha(OUT/'protocol.md'), 'identity':sha(ATTRIBUTION/'manifest.json')}
    for arm, steps in EXPECTED_STEPS.items():
        prior = PRIOR[arm]
        proto = read(prior/'protocol.json')
        assert proto['seed'] == SEED and proto['fit'] == roles['fit'] and not proto['reference_loaded']
        assert sha(CODECS[arm]) == proto['codec_sha256'] == fixed[arm]['codec_sha256']
        assert plans[arm]['steps'] == steps
        values[arm] = plans[arm]['total_flop']
        files[arm] = {str(path):sha(path) for path in (CODECS[arm],prior/'protocol.json',prior/'report.json',
            prior/('fit-normalized.npy' if arm=='vae' else 'endpoint.npz'),CODECS[arm].parent/'codec-report.json')}
        if arm == 'vae':
            path = CODECS[arm].parent/'codec-endpoint.npz'
            files[arm][str(path)] = sha(path)
    validate_panel(values,TARGET)
    return roles,fixed,plans,values,files


def cache(arm):
    if arm == 'vae':
        return np.load(PRIOR[arm]/'fit-normalized.npy',allow_pickle=False)
    with np.load(PRIOR[arm]/'endpoint.npz',allow_pickle=False) as data:
        return data['fit_codes']


def codec_model(arm):
    module = vae.GaussianVAE() if arm == 'vae' else vq.codec.VQVAE()
    module.load_state_dict(torch.load(CODECS[arm],map_location='cpu',weights_only=True),strict=True)
    return module.eval()


def norms():
    with np.load(CODECS['vae'].parent/'codec-endpoint.npz',allow_pickle=False) as data:
        return tuple(torch.from_numpy(data[name]) for name in ('location','scale'))


def decoded(arm, d, module):
    if arm == 'vae':
        location, scale = norms()
        latent = torch.from_numpy(np.asarray(d)).reshape(-1,vae.D,8,8)*scale+location
        return vq.codec.rgb8(module.decoder(latent)).numpy()
    return vq.codec.rgb8(module.decode(torch.from_numpy(np.asarray(d)).reshape(-1,*vq.codec.GRID))).numpy()


@torch.inference_mode()
def preflight(out):
    roles,fixed,plans,values,files = bind()
    fit,_,source = vae.roles.image_roles(load_diagnostic=False)
    assert roles['fit'] == source['fit']
    data = vq.pixels(fit)
    checks = {}
    for arm in EXPECTED_STEPS:
        model, frozen = codec_model(arm),cache(arm)
        if arm == 'vae':
            _,_,latent = vae.encode(model,data,vae.noise(len(fit),2))
            location, scale = norms()
            live = ((latent-location)/scale).flatten(1).numpy()
            np.testing.assert_allclose(live,frozen,rtol=1e-4,atol=1e-4)
        else:
            codes,_ = vq.encode_and_check(model,data,torch.device('cpu'))
            live = codes.flatten(1).numpy()
            np.testing.assert_array_equal(live,frozen)
        rebuilt = rgb8(decoded(arm,frozen,model),80)
        assert rebuilt.size == 80*3072
        checks[arm] = {'shape':list(frozen.shape),'dtype':str(frozen.dtype),'cpu_encoder_max_abs':float(np.abs(live-frozen).max()),
                       'real_decoded_images':len(rebuilt), 'per_update_flop':sum(sum(t.values()) for t in cost(arm,frozen.shape[1])[1].values())}
    save(out/'preflight.json',{'roles':roles,'codecs':fixed,'plans':plans,'exclusive_work':values,
                              'files':files,'cache_check':checks,'reference_pixels_read':0})


def train(out, arm, device):
    _,_,plan,values,files = bind()
    assert read(out/'preflight.json')['files'] == files
    folder = out/arm
    folder.mkdir()
    shape_data = cache(arm)
    generator_target = TARGET - (values[arm]-plan[arm]['generator_flop'])
    captured = {}
    if arm == 'vae':
        model,trace,stats = vae.flow.train(torch.from_numpy(shape_data),device,generator_target,capture=captured)
        result = stats['flop']
        prefix = read(PRIOR[arm]/'report.json')['trace']
    else:
        model,initial,trace,result,wall,forward,peak = vq.flow.train(shape_data,vq.codec.CODES,vq.codec.CODES,
            device,generator_target,capture=captured)
        old = read(PRIOR[arm]/'report.json')
        assert initial == old['initial_sha256']
        prefix = old['train']
        stats = {'initial_sha256':initial,'train_s':wall,'forward_convolution_ms':forward,'allocated_peak_bytes':peak}
    assert len(trace) == plan[arm]['steps'] and result == plan[arm]['generator_flop']
    normalize = lambda x: json.loads(json.dumps(x))
    comparable = normalize(trace)
    loss_deltas = []
    for a,b in zip(comparable,prefix[:len(trace)],strict=True):
        loss_deltas.append(abs(a.pop('loss')-b['loss']))
        assert a == {k:v for k,v in b.items() if k!='loss'}
    assert np.isfinite(loss_deltas).all() and max(loss_deltas) <= 1e-5
    state = {k:captured[k] for k in ('model','optimizer','rng','total')}
    optimizer_steps = [int(item['step'].item()) for item in state['optimizer']['state'].values()]
    assert len(optimizer_steps) == len(model.state_dict()) and set(optimizer_steps) == {len(trace)}
    torch.save({**state,'steps':len(trace),'arm':arm,'seed':SEED,'device':str(device),'files':files[arm]},folder/'state.pt')
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},folder/'flow.pt')
    save(folder/'train.json',{**stats,'arm':arm,'device':str(device),'steps':len(trace),'generation_flop':result,
         'exclusive_flop':values[arm],'trace':trace,'prefix_loss_delta_max':max(loss_deltas),
         'state_sha256':sha(folder/'state.pt'),'flow_sha256':sha(folder/'flow.pt')})
    print(arm,len(trace),result,max(loss_deltas),flush=True)


@torch.inference_mode()
def sample(out):
    previous = read(ATTRIBUTION/'manifest.json')
    pre = read(out/'preflight.json')
    assert pre['files']['identity'] == sha(ATTRIBUTION/'manifest.json')
    panel = previous['identities']
    assert len(panel) == len({row['identity'] for row in panel}) == 12
    measure = runpy.run_path(str(FIVE/'measure.py'))
    source = read(FIVE/'cpu/frozen.json')
    cpu = torch.device('cpu')
    for arm in EXPECTED_STEPS:
        folder = out/arm
        training = read(folder/'train.json')
        assert training['flow_sha256'] == sha(folder/'flow.pt')
        name = QUALITY_NAMES[arm]
        source['packages'][name]['root'] = str(folder)
        package = measure['Package'](name,source)
        package.move(cpu)
        rows, arrays = [], []
        for item in panel:
            row = {'identity':item['identity'],'flow_seed':item['flow_seed'],'steps':16,'failure':None}
            try:
                packet, timing = measure['request'](package,item,None,None,cpu)
                payload = packet['normalized' if arm=='vae' else 'codes']
                rgb8(packet['rgb'],1)
                assert np.isfinite(payload).all()
                if arm == 'vq':
                    assert payload.min()>=0 and payload.max()<vq.codec.CODES
                np.testing.assert_array_equal(decoded(arm,payload,package.codec),packet['rgb'])
                arrays.append(packet)
                row.update(rgb_sha256=measure['digest'](packet['rgb']),timing=timing)
            except (ValueError,RuntimeError,AssertionError) as error:
                row['failure'] = f'{type(error).__name__}: {error}'
            rows.append(row)
        data = folder/'endpoint.npz'
        if arrays:
            with data.open('xb') as stream:
                np.savez_compressed(stream,**{key:np.concatenate([row[key] for row in arrays]) for key in arrays[0]})
        save(folder/'samples.json',{'rows':rows,'attempted':len(rows),'successes':len(arrays),'batch':1,'device':'cpu',
                                    'rgb_archive_sha256':sha(data) if arrays else None})
        print(arm,'RGB8',len(arrays),'/',len(rows),flush=True)


@torch.inference_mode()
def score(out):
    pre = read(out/'preflight.json')
    panel = read(ATTRIBUTION/'manifest.json')
    proof = read(ATTRIBUTION/'endpoints.json')
    assert pre['files']['identity'] == sha(ATTRIBUTION/'manifest.json') == proof['manifest_sha256']
    ids = [row['identity'] for row in panel['identities']]
    roles = pre['roles']
    ref_dir = ROOT/'2026-12-04-cifar-codec-drift/run'
    ref_manifest = read(ref_dir/'manifest.json')
    assert ref_manifest['ref_keys'] == panel['ref_keys'] == roles['seen_diagnostic']
    assert not ref_manifest['formal_reference_or_output_read']
    assert all(sha(ASSET/name) == digest for name,digest in ref_manifest['feature_assets'].items())
    assert sha(ref_dir/'panel.npz') == read(ref_dir/'report.json')['panel_sha256']
    with np.load(ref_dir/'panel.npz',allow_pickle=False) as packet:
        labels, truth = packet['labels'],rgb8(packet['truth'],20)
    assert [sha256(im.tobytes()).hexdigest() for im in truth] == roles['seen_diagnostic']
    assert np.bincount(labels).tolist() == [2]*10 and len(set(roles['fit']+roles['seen_diagnostic']))==100
    processor = ViTImageProcessor.from_pretrained(str(ASSET),local_files_only=True)
    extractor = ViTForImageClassification.from_pretrained(str(ASSET),local_files_only=True).eval()
    gallery = features(truth,extractor,processor)
    merged, counts = {}, {}
    for arm in ARMS:
        name = QUALITY_NAMES[arm]
        if arm in EXPECTED_STEPS:
            location = out/arm
            result = read(location/'samples.json')
            assert [row['identity'] for row in result['rows']] == ids and result['attempted']==len(ids)
            counts[arm] = {'attempted':result['attempted'],'valid':result['successes'],
                           'failures':[row for row in result['rows'] if row['failure']]}
            assert result['successes']==len(ids)-len(counts[arm]['failures'])
            if result['successes'] != len(ids):
                continue
            path = location/'endpoint.npz'
            assert sha(path) == result['rgb_archive_sha256']
            array = images(path,len(ids))
            assert [sha256(im.tobytes()).hexdigest() for im in array] == [row['rgb_sha256'] for row in result['rows']]
        else:
            old = proof['proofs'][name]
            assert not proof['failed'] and [row['identity'] for row in old]==ids
            captured = []
            for row in old:
                path = Path(row['path'])
                assert sha(path) == row['sha256']
                captured.append(images(path,1)[0])
            array = np.stack(captured)
            counts[arm] = {'attempted':len(ids),'valid':len(ids),'failures':[]}
        merged[arm] = features(array,extractor,processor)
    with np.load(ATTRIBUTION/'features.npz',allow_pickle=False) as old:
        np.testing.assert_array_equal(gallery,old['ref_truth'])
        for arm in ('raw','bpe','pixel'):
            np.testing.assert_array_equal(merged[arm],old[f'cpu12_{QUALITY_NAMES[arm]}'])
        marginal = {arm:old['cpu12_'+name] for arm,name in QUALITY_NAMES.items()}
    with (out/'features.npz').open('xb') as stream:
        np.savez_compressed(stream, reference=gallery,**merged)
    full = None
    if set(merged) == set(ARMS):
        validate_panel(pre['exclusive_work'],TARGET)
        main = summarize_panel(merged,gallery,labels,1)
        readout = summarize_panel({'raw':merged['bpe'], **{arm:merged[arm] for arm in EXPECTED_STEPS}},gallery,labels,1)
        against_bpe = {arm:readout['contrasts'][arm+'_minus_raw'] for arm in EXPECTED_STEPS}
        adjusted = {}
        for arm in EXPECTED_STEPS:
            # Marginal and exclusive samples share ID and frozen sampling streams.
            paired = summarize_panel({'raw':marginal[arm],arm:merged[arm]},gallery,labels,1)
            adjusted[arm] = paired['contrasts'][arm+'_minus_raw']
        full = {'panel':main,'latent_minus_bpe':against_bpe,'exclusive_minus_marginal_same_id':adjusted}
    save(out/'quality.json',{'counts':counts,'quality':full,'identities':ids,'features_sha256':sha(out/'features.npz'),
                            'research_protocol_sha256':pre['files']['feasibility'],'formal_data':False})
    print('Full five-route panel:', full is not None,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('preflight','train','sample','score'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--arm',choices=EXPECTED_STEPS)
    args = parser.parse_args()
    if (args.phase=='train') != (args.arm is not None):
        parser.error('Training requires exactly one of the two frozen latent arms.')
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.phase == 'train':
        train(args.out,args.arm,torch.device('cuda:0'))
    else:
        {'preflight':preflight,'sample':sample,'score':score}[args.phase](args.out)


if __name__ == '__main__':
    main()
