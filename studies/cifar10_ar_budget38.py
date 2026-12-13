"""Continue the exact two AR tracks at the one frozen third budget."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch

import cifar10_ar_budget37 as prior


ROOT = Path('tmp/2026-12-11-cifar-ar-budget38')
SOURCE = prior.ROOT/'run-r01'
BUDGET,ARMS = 2**38,prior.ARMS
AR,GROUPED = prior.AR,prior.grouped
READ,SAVE,SHA = prior.READ,prior.SAVE,prior.SHA


def names(seed,arm):
    weight,_,resume = prior.checkpoint_names(seed,arm)
    return weight,f'{seed}-{arm}-training.json',resume


def restore(seed,arm,model,layout,images,plan):
    weights,record,resume = names(seed,arm)
    meta = READ(SOURCE/record)
    state = torch.load(SOURCE/resume,map_location='cpu',weights_only=True)
    actual = torch.load(SOURCE/weights,map_location='cpu',weights_only=True)
    assert SHA(SOURCE/resume)==meta['resume_sha256'] and SHA(SOURCE/weights)==meta['weights_sha256']
    assert state['seed']==seed and state['arm']==arm and state['parent_sha256']==meta['parent']['state_sha256']
    old_steps = len(meta['trace'])
    assert state['steps']==meta['steps']==old_steps<len(plan) and state['flops']==meta['work']
    assert all(all(old[k]==v for k,v in planned.items()) for old,planned in zip(meta['trace'],plan[:old_steps],strict=True))
    assert sum(p['work'] for p in plan[:old_steps])==state['flops']
    assert all(torch.equal(t,actual[k]) for k,t in state['model'].items()) and set(actual)==set(state['model'])
    model.load_state_dict(state['model'],strict=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    optimizer.load_state_dict(state['optimizer'])
    assert all(group['lr']==.001 for group in optimizer.param_groups)
    expected = prior.steps_by_name(optimizer,model,arm,layout,images,meta['trace'])
    assert expected==meta['end_optimizer_steps']
    rng = state['rng']
    digest = sha256(rng.numpy().tobytes()).hexdigest()
    assert digest==meta['end_rng_sha256']
    torch.set_rng_state(rng)
    return meta,optimizer,rng,{'resume_sha256':SHA(SOURCE/resume),'weights_sha256':SHA(SOURCE/weights),
        'low37_ancestor_36_sha256':state['parent_sha256'],'rng_sha256':digest,'optimizer_steps':expected,
        'tensor_sha256':prior.model_digest(state['model'])}


def train(out,seed,arm,streams,layout,images,plan,same_steps):
    stream = streams['raw' if arm=='raw' else 'bpe']
    model = prior.new_model(seed,arm,streams,layout)
    meta,optimizer,rng,source = restore(seed,arm,model,layout,images,plan)
    trace = meta['trace'][:]
    first_new = None
    started = perf_counter()
    for step,row in enumerate(plan[len(trace):],len(trace)+1):
        begin = perf_counter()
        ce,calls = prior.update(model,stream,row,images,optimizer,arm)
        trace.append(row|{'cross_entropy':ce,'conditional_calls':calls,'step_s':perf_counter()-begin})
        if first_new is None:
            first_new = {'step':step,'indices':row['indices'],'cross_entropy':ce,
                         'tensor_sha256':prior.model_digest(model.state_dict())}
        if step==same_steps and step<len(plan):
            torch.save(model.state_dict(),out/f'{seed}-{arm}-bridge-{step}.pt')
    train_elapsed = perf_counter()-started
    assert len(trace)==len(plan) and torch.equal(torch.get_rng_state(),rng)
    end_counts = prior.steps_by_name(optimizer,model,arm,layout,images,trace)
    weights,record,resume = names(seed,arm)
    work = sum(row['work'] for row in trace)
    weight_bytes = sum(p.numel()*p.element_size() for p in model.state_dict().values())
    torch.save(model.state_dict(),out/weights)
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),
                'steps':len(trace),'flops':work,'seed':seed,'arm':arm,'parent_sha256':source['resume_sha256']},out/resume)
    bridge = out/(weights if same_steps==len(plan) else f'{seed}-{arm}-bridge-{same_steps}.pt')
    report = {'seed':seed,'arm':arm,'steps':len(trace),'old_steps':meta['steps'],'work':work,'old_work':meta['work'],
        'trace':trace,'first_new':first_new,'parent':source,'end_optimizer_steps':end_counts,
        'end_rng_sha256':sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),'new_train_seconds':train_elapsed,
        'head_and_trunk':{k:sum(r['parts'][k] for r in trace) for k in trace[0]['parts']},
        'weights_file':weights,'numeric_weight_bytes':weight_bytes,'weights_archive_bytes':(out/weights).stat().st_size,
        'previous_weight_archive_bytes':(SOURCE/weights).stat().st_size,'weights_sha256':SHA(out/weights),
        'resume_file':resume,'resume_sha256':SHA(out/resume),'bridge_step':same_steps,'bridge_sha256':SHA(bridge)}
    SAVE(out/record,report)
    print('Resumed',seed,arm,meta['steps'],'->',len(trace),work,flush=True)
    return model.eval(),report


def baseline():
    lock,report = READ(SOURCE/'lock.json'),READ(SOURCE/'report.json')
    assert SHA(SOURCE/'lock.json')==report['lock_sha256'] and SHA(Path(prior.__file__))==lock['source_sha256']
    assert not lock['formal_or_sealed_read'] and len(report['rows'])==80 and lock['target']==2**37
    old = prior.old_files()
    rows = {}
    for r in report['rows']:
        seed,arm,i = r['seed'],r['arm'],r['index']
        previous = old[seed,arm,i]
        file = SOURCE/'frames'/f'{seed}-{arm}-{i:02}.bin'
        assert previous['identity']==r['identity'] and previous['file_bytes']*8==r['low']['file_bits']
        assert SHA(file)==r['high_frame']['file_sha256'] and file.stat().st_size*8==r['high']['file_bits']
        rows[seed,arm,i] = r
    return lock,rows


def encode(out,seed,arm,streams,layout,counts,dev,frames,role,prev,model,report):
    stream = streams['raw' if arm=='raw' else 'bpe']
    matched = prior.new_model(seed,arm,streams,layout).eval()
    step = report['bridge_step']
    weights = out/(report['weights_file'] if step==report['steps'] else f'{seed}-{arm}-bridge-{step}.pt')
    assert SHA(weights)==report['bridge_sha256']
    matched.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    born = perf_counter()
    driver = None if arm=='raw' else GROUPED.Endpoint(model.factor)
    setup = perf_counter()-born
    rows = []
    for i,(image,frame) in enumerate(zip(dev,frames,strict=True)):
        old = prev[seed,arm,i]
        assert old['identity']==role[i]
        name = out/'frames'/f'{seed}-{arm}-{i:02}.bin'
        row = {'seed':seed,'arm':arm,'index':i,'identity':role[i],'36':old['low'],'37':old['high'],
               'bridge36_bits':old['old_bridge_bits'],'bridge37_bits':old['new_bridge_bits']}
        tick = perf_counter()
        try:
            bits,teacher,parts = prior.float_score(model,arm,stream,frame,layout,counts)
            bridge,_,_ = prior.float_score(matched,arm,stream,frame,layout,counts)
            if arm=='raw':
                result = AR.code(name,model,stream,frame,image,teacher)
                quantized,performed = result['integer_nll_bits'],result['arithmetic_bits']
            else:
                result = GROUPED.frame_roundtrip(name,model,stream,driver,np.concatenate(frame),image)
                np.testing.assert_allclose(parts,result['float_bits'],rtol=0,atol=.003)
                quantized,performed = sum(result['integer_bits']),result['actual_arithmetic_bits']
            split = prior.file_parts(bits,quantized,performed,result['payload_bytes'],result['file_bytes'])
            rows.append(row|{'38':split,'bridge38_bits':bridge,'high_frame':result,'elapsed_total_s':perf_counter()-tick,
                             'roundtrip_rgb8':True,'failure':None})
        except (AssertionError,ValueError,IndexError) as error:
            rows.append(row|{'elapsed_total_s':perf_counter()-tick,'roundtrip_rgb8':False,
                             'failure':type(error).__name__+': '+str(error)})
            print('Frame refused',seed,arm,i,repr(error),flush=True)
    SAVE(out/f'{seed}-{arm}-files.json',{'rows':rows,'endpoint_startup_s':setup})
    print('RGB8 files',seed,arm,sum(r['failure'] is None for r in rows),'/',len(rows),flush=True)
    return rows


def run(out):
    parent,previous = baseline()
    fit,dev,roles = AR.sources()
    assert roles['fit']==parent['fit'] and roles['seen_diagnostic']==parent['dev'] and SHA(AR.WORDS)==parent['word_sha256']
    streams = {a:AR.Stream(a) for a in AR.ARMS}
    layout = GROUPED.Layout(streams['bpe'])
    fit_data = {a:[s.encode(x) for x in fit] for a,s in streams.items()}
    dev_data = {a:[s.encode(x) for x in dev] for a,s in streams.items()}
    counts = np.bincount(np.concatenate([w for f in fit_data['bpe'] for w in f]),minlength=streams['bpe'].classes)
    with patch.object(AR,'BUDGET',BUDGET):
        plans = {(s,a):AR.schedule(s,fit_data['raw'],256) if a=='raw' else GROUPED.plan(s,fit_data['bpe'],layout)
                 for s in AR.SEEDS for a in ARMS}
    for seed in AR.SEEDS:
        p,q = (plans[seed,a] for a in ARMS)
        totals = [sum(r['work'] for r in plan) for plan in (p,q)]
        assert all(abs(v-BUDGET)<=.05*BUDGET for v in totals) and abs(totals[0]-totals[1])<=.05*BUDGET
        assert all(x['indices']==y['indices'] for x,y in zip(p,q))
    out.mkdir(exist_ok=False)
    (out/'frames').mkdir()
    SAVE(out/'lock.json',{'protocol_sha256':SHA(ROOT/'protocol.md'),'source_sha256':SHA(Path(__file__)),
        'parent_locks':{'37':SHA(SOURCE/'lock.json')},'parent_reports':{'37':SHA(SOURCE/'report.json')},
        'word_sha256':SHA(AR.WORDS),'word_bytes':AR.WORDS.stat().st_size,'target':BUDGET,
        'fit':roles['fit'],'dev':roles['seen_diagnostic'],'formal_or_sealed_read':False,
        'plans':{f'{s}-{a}':v for (s,a),v in plans.items()}})
    rows = []
    for seed in AR.SEEDS:
        same_steps = min(len(plans[seed,a]) for a in ARMS)
        for arm in (ARMS if seed==AR.SEEDS[0] else ARMS[::-1]):
            k = 'raw' if arm=='raw' else 'bpe'
            model,ledger = train(out,seed,arm,streams,layout,fit_data[k],plans[seed,arm],same_steps)
            rows.extend(encode(out,seed,arm,streams,layout,counts,dev,dev_data[k],roles['seen_diagnostic'],previous,model,ledger))
    rejected = [row for row in rows if row['failure']]
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'rows':rows,'failures':rejected,'formal_or_sealed_read':False})
    assert len(rows)==80 and not rejected


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
