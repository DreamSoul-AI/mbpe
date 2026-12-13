"""Bind archived CIFAR generation work and plan separate comparison budgets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cifar10_fm_compute import CompleteBudget, convolution_terms


ROOT = Path('tmp')
DENSE = ROOT/'2026-12-01-cifar-fm-full'/'dense-gpu'
HIGH = ROOT/'2026-12-01-cifar-fm-38'/'dense'
VQ = ROOT/'2026-12-01-cifar-vq-flow'
VQ_HIGH = ROOT/'2026-12-02-cifar-vq-flow-38'/'gpu'
VAE = ROOT/'2026-12-01-cifar-vae-flow'
VAE_HIGH = ROOT/'2026-12-02-cifar-vae-flow-38'/'gpu'
PIXEL = ROOT/'2026-12-01-cifar-cont-flow'/'gpu'
PIXEL_HIGH = ROOT/'2026-12-01-cifar-cont-flow-38'/'gpu'
FROZEN = ROOT/'2026-12-01-cifar-bpe-fm'/'verified'/'protocol.json'
BPE = ROOT/'2026-11-30-raw-bpe-factor'
POWERS = (36,38,40,42)
ARMS = ('raw','bpe','vq','pixel','vae')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def fit_digest(fit):
    return hashlib.sha256('\n'.join(fit).encode()).hexdigest()


class FrozenCodec:
    """One fit and one pre-encode per frozen asset and ordered image manifest."""
    def __init__(self, asset, fit):
        self.asset = asset
        self.fit = fit
        self.events = {}

    def add(self, phase, amount, evidence):
        if phase not in ('fit','encode') or phase in self.events or amount<=0:
            raise ValueError('Invalid or repeated codec charge')
        self.events[phase] = {'flop':amount,'evidence':str(evidence)}

    def reuse(self, asset, fit):
        if (asset,fit)!=(self.asset,self.fit) or set(self.events)!={'fit','encode'}:
            raise ValueError('Unbound codec reuse')
        return sum(event['flop'] for event in self.events.values())


def geometry(name):
    if name in ('pixel','vae'):
        return [(24,2,3),(24,24,3),(1,24,1)],3072 if name=='pixel' else 1024
    channels = {'raw':256,'bpe':1280,'vq':128}[name]
    return [(24,13,3),(24,24,3),(channels,24,1)],64 if name=='vq' else 3072


def cost(name, width):
    kernels, _ = geometry(name)
    shapes = [([2,c,width],[2,o,width]) for o,c,_ in kernels]
    terms = convolution_terms(shapes,kernels)
    if name in ('pixel','vae'):
        terms['input']['input_grad'] = 0
    return shapes,terms


def batches(seed, count):
    rng = np.random.default_rng(seed)
    while True:
        yield from rng.permutation(count).reshape(-1,2).tolist()


def stop(name, total, seed, lengths, fixed=0):
    available = total-fixed
    if available<=0:
        return {'status':'fixed_cost_exceeds_budget','fixed_flop':fixed}
    if name!='bpe':
        _, parts = cost(name,geometry(name)[1])
        work = sum(sum(part.values()) for part in parts.values())
        steps = (2*available+work-1)//(2*work)
        generator = steps*work
    else:
        ledger = CompleteBudget(available)
        for indices in batches(seed,len(lengths)):
            _, parts = cost(name,max(lengths[i] for i in indices))
            work = sum(sum(part.values()) for part in parts.values())
            if not ledger.fits_closer(work):
                break
            ledger.commit(work)
        steps,generator = ledger.steps,ledger.total
    spent = fixed+generator
    if not steps or abs(spent-total)>.05*total:
        return {'status':'outside_tolerance','fixed_flop':fixed,'candidate_flop':spent}
    return {'status':'planned','steps':steps,'exposures':steps*2,'generator_flop':generator,
            'fixed_flop':fixed,'total_flop':spent,'signed_error_fraction':(spent-total)/total}


def encoder_work(vq, images):
    spatial = [(16,32,3,4),(8,32,32,4),(8,16 if vq else 32,32,3)]
    conv = 2*images*sum(side**2*out*inc*k**2 for side,out,inc,k in spatial)
    score = 2*images*64*16*128 if vq else 0
    return conv,score


def validate_panel(entries, target):
    if set(entries)!=set(ARMS):
        raise ValueError('Missing or unexpected comparison arm')
    totals = list(entries.values())
    if any(not isinstance(n,int) or n<=0 or abs(n-target)>.05*target for n in totals) or max(totals)-min(totals)>.05*target:
        raise ValueError('Comparison outside budget tolerance')


def validate_archive_item(item, *, arm, power, seed):
    """Check an engineering archive handoff without loading images or scoring."""
    if (item['arm'],item['generator_budget_power'],item['training_seed']) != (arm,power,seed):
        raise ValueError('Archive arm, budget or seed differs from request')
    if not {item['checkpoint'],item['endpoint']} <= item['sha256'].keys():
        raise ValueError('Checkpoint or endpoint digest missing')
    for path,digest in item['sha256'].items():
        if sha(Path(path))!=digest:
            raise ValueError('Archive digest differs from manifest')


def manifest_row(name, power, directory, protocol, arm, fit):
    prefix = name+'-' if name in ('raw','bpe') else ''
    checkpoint = directory/(name+'.pt' if prefix else 'flow.pt')
    endpoint = directory/(prefix+'endpoint.npz')
    with np.load(endpoint,allow_pickle=False) as archive:
        rgb = archive['rgb']
        if rgb.shape!=(20,32,32,3) or rgb.dtype!=np.uint8:
            raise ValueError('Incorrect generated image coverage')
    if protocol.get('sample_identities',list(range(20)))!=list(range(20)):
        raise ValueError('Unexpected generation identities')
    if len(fit)!=80 or len(set(fit))!=80:
        raise ValueError('Bad fitting identity')
    row = {'arm':name,'generator_budget_power':power,'fit_sha256':fit_digest(fit),
            'training_seed':protocol['seed'],'generated_identities':list(range(20)),
            'sample_identity_binding':'protocol' if 'sample_identities' in protocol else 'frozen seed and endpoint row order',
            'sample_seed_by_batch_start':{i:protocol['seed']+3+i for i in range(0,20,2)},
            'sampling_steps':16,'structure_failures':sum(s['failure'] is not None for s in arm['samples']) if prefix else arm['failed'],
            'unconstrained_failures':sum(s['free_bytes']!=3072 for s in arm['samples']) if prefix else None,
            'checkpoint':str(checkpoint),'endpoint':str(endpoint),
            'sha256':{str(path):sha(path) for path in (checkpoint,endpoint,directory/'protocol.json',directory/'report.json')}}
    if row['structure_failures']:
        raise ValueError('Archive contains failed generation identities')
    return row


def run():
    frozen = read(FROZEN)
    fit = frozen['roles']['fit']
    lengths = frozen['fit_bpe_lengths']
    directories = {'raw':DENSE,'bpe':DENSE,'vq':VQ/'matched-gpu','pixel':PIXEL,'vae':VAE/'gpu'}
    codecs = {}
    for name,folder,filename in (('vq',VQ/'matched-verified','vqvae.pt'),('vae',VAE/'cpu','vae.pt')):
        codec_protocol = read(folder/'codec-protocol.json')
        codec_report = read(folder/'codec-report.json')
        if codec_protocol['fit']!=fit or not codec_report['gate']:
            raise ValueError('Codec training identity or gate mismatch')
        weight = sha(folder/filename)
        if read(directories[name]/'protocol.json')['codec_sha256']!=weight:
            raise ValueError('Codec weight mismatch')
        entry = FrozenCodec(weight,fit_digest(fit))
        entry.add('fit',codec_report['counted_training_flop' if name=='vq' else 'train_flop'],folder/'codec-report.json')
        conv,matmul = encoder_work(name=='vq',len(fit))
        entry.add('encode',conv+matmul,directories[name]/'report.json')
        codecs[name] = {'asset_sha256':weight,'fit_sha256':entry.fit,'events':entry.events,
                        'encode_terms':{'convolution':conv,'matrix_multiply':matmul},'fixed_flop':entry.reuse(weight,entry.fit)}
    dictionary = BPE/'cifar-raw-bpe.json'
    provenance = read(BPE/'inputs.json')['tables']['cifar']
    if sha(dictionary)!=provenance['sha256']:
        raise ValueError('Invalid archived BPE vocabulary identity')
    codecs['bpe'] = {'asset_sha256':sha(dictionary),'fixed_flop':None,
        'reason':'Historical vocabulary learning and pre-tokenization have no comparable FLOP ledger',
        'historical_fit_images':provenance['corpus']['image_count']}
    runs, generator, cumulative, archived = {},{}, {},[]
    for name,directory in directories.items():
        generator[name],cumulative[name],runs[name] = {},{},{}
        paths = [(36,directory)]
        second = {'raw':HIGH,'bpe':HIGH,'pixel':PIXEL_HIGH,'vae':VAE_HIGH,'vq':VQ_HIGH}[name]
        if second is not None and (second/'report.json').is_file():
            paths.append((38,second))
        for power, path in paths:
            protocol = read(path/'protocol.json')
            if protocol.get('identity',protocol)['fit']!=fit:
                raise ValueError('Arm uses different fit images')
            if protocol.get('training_flop_target',protocol.get('target_flop',protocol.get('budget'))) != 2**power:
                raise ValueError('Archive declared a different budget')
            if name in ('vae','vq') and protocol['codec_sha256']!=codecs[name]['asset_sha256']:
                raise ValueError('Archive changed its frozen codec')
            report = read(path/'report.json')
            arm = report[name] if name in ('raw','bpe') else report
            rows = arm.get('updates',arm.get('train',arm.get('trace')))
            index = batches(protocol['seed'],len(fit))
            ledger = CompleteBudget(2**power)
            for row in rows:
                ids = next(index)
                width = max(lengths[i] for i in ids) if name=='bpe' else geometry(name)[1]
                shapes,terms = cost(name,width)
                flat = {key:sum(value.values()) for key,value in terms.items()}
                if (row.get('fit_indices',row.get('rows'))!=ids or
                    row.get('conv_shapes',row.get('shapes'))!=[list(pair) for pair in shapes] or
                    row.get('conv_train_flop',flat)!=flat or
                    row.get('terms',row.get('conv_flop_terms',terms))!=terms):
                    raise ValueError('Archived optimizer update contradicts the common protocol')
                ledger.commit(sum(flat.values()))
                if row.get('cumulative',row.get('cumulative_conv_flop',ledger.total))!=ledger.total:
                    raise ValueError('Invalid cumulative total')
            ledger.check()
            expected = stop(name,2**power,protocol['seed'],lengths)
            total = arm.get('training_flop',arm.get('generator_shape_flop',arm.get('flop')))
            if ledger.total!=total or (ledger.total,ledger.steps)!=(expected['generator_flop'],expected['steps']):
                raise ValueError('Archived budget is not its nearest complete update')
            setup = codecs.get(name,{}).get('fixed_flop',0)
            runs[name][power] = {'generator_flop':total,'steps':ledger.steps,'exposures':2*ledger.steps,
                'total_counted_flop':total+setup if setup is not None else None,
                'known_lower_bound_flop':total+(setup or 0),'gpu_training_wall_s':arm['train_s'],
                'gpu_preencode_wall_s':arm.get('encode_s')}
            archived.append(manifest_row(name,power,path,protocol,arm,fit))
        for power in POWERS:
            seed = frozen['seed']
            generator[name][power] = stop(name,2**power,seed,lengths)
            fixed = codecs.get(name,{}).get('fixed_flop',0)
            cumulative[name][power] = (stop(name,2**power,seed,lengths,fixed) if fixed is not None else
                    {'status':'unknown_codec_work','generator_only_upper':generator[name][power]})
    for power in POWERS:
        validate_panel({name:generator[name][power]['total_flop'] for name in ARMS},2**power)
    for power in (38,40,42):
        known = [cumulative[name][power]['total_flop'] for name in ARMS if name!='bpe']
        if max(known)-min(known)>.05*(2**power):
            raise ValueError('Known total-cost subset does not align')
    validate_panel({name:runs[name][36]['generator_flop'] for name in ARMS},2**36)
    return {'archived':runs,'generator_stops':generator,'total_counted_stops':cumulative,'codecs':codecs,
            'scope':'shape-based conv/matmul only; no CPU wall-clock conversion, no decoder inference, no optimizer or other uncounted operations',
            'blind_manifest':{'status':'engineering only, formal reference not bound','items':archived,
                'formal_per_seed':1000,'formal_training_seeds_required':3,'seeds_bound':[frozen['seed']],
                'new_seed_slots_unbound':2,'formal_authorized_reference_count':0,'quality_read':False}}


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result=run()
    with args.output.open('x',encoding='utf-8') as handle:
        json.dump(result,handle,indent=2)
