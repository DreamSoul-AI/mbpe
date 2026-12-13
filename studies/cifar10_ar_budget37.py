"""Continue the two validated CIFAR AR codecs to one common training budget."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_ar_firstbyte as grouped


ROOT = Path('tmp/2026-12-11-cifar-ar-budget37')
ARMS = ('raw','factor')
OLD = {'raw':grouped.PRIOR,'factor':grouped.ROOT/'run-r02'}
AR = grouped.old
BUDGET = 2**37
READ,SAVE,SHA = grouped.READ,grouped.SAVE,grouped.SHA


def checkpoint_names(seed,arm):
    code = 'raw' if arm=='raw' else 'final'
    meta = f'{seed}-raw-training.json' if arm=='raw' else f'{seed}-training.json'
    resume = f'{seed}-raw-resume.pt' if arm=='raw' else f'{seed}-resume.pt'
    return f'{seed}-{code}.pt',meta,resume


def new_model(seed,arm,streams,layout):
    if arm=='raw':
        return AR.initialize(streams,seed)['raw']
    return grouped.initialize(streams['bpe'],layout,seed)


def model_digest(state):
    digest = sha256()
    for name,value in state.items():
        digest.update(name.encode('utf-8'))
        digest.update(value.detach().numpy().tobytes())
    return digest.hexdigest()


def steps_by_name(optimizer,model,armlabel,layout,fit,trace):
    observed = np.zeros(256,dtype=np.int64)
    if armlabel=='factor':
        for row in trace:
            sample = np.concatenate([w for i in row['indices'] for w in fit[i]])
            observed[np.unique(layout.first[sample])] += 1
    steps = {}
    for name,param in model.named_parameters():
        expected = (int(observed[int(name.split('.')[2])]) if name.startswith('factor.members.') else len(trace))
        got = optimizer.state.get(param)
        if expected:
            assert got is not None and int(got['step'])==expected, (name,expected)
            for key in ('exp_avg','exp_avg_sq'):
                assert got[key].shape==param.shape and torch.isfinite(got[key]).all()
        else:
            assert got is None
        steps[name] = expected
    return steps


def restore(seed,arm,model,layout,fit,high):
    folder = OLD[arm]
    weights,meta,resume = checkpoint_names(seed,arm)
    low = READ(folder/meta)
    assert low['seed']==seed and low['steps']==len(low['trace']) and len(high)>low['steps']
    assert SHA(folder/weights)==low['weights_sha256'] and SHA(folder/resume)==low['resume_sha256']
    archived = torch.load(folder/weights,map_location='cpu',weights_only=True)
    state = torch.load(folder/resume,map_location='cpu',weights_only=True)
    assert state['seed']==seed and state['steps']==low['steps']
    assert state.get('arm',arm)==arm and state.get('flops',state.get('work'))==low['work']
    assert set(state['model'])==set(archived) and all(torch.equal(v,state['model'][name]) for name,v in archived.items())
    assert sum(row['work'] for row in high[:low['steps']])==low['work']
    for new,old in zip(high[:low['steps']],low['trace'],strict=True):
        assert all(old[k]==v for k,v in new.items())
    model.load_state_dict(state['model'],strict=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    optimizer.load_state_dict(state['optimizer'])
    assert all(row['lr']==.001 for row in optimizer.param_groups)
    counts = steps_by_name(optimizer,model,arm,layout,fit,low['trace'])
    rng = state['rng']
    torch.set_rng_state(rng)
    assert torch.equal(torch.get_rng_state(),rng)
    return low,optimizer,rng,{'weights_sha256':SHA(folder/weights),'state_sha256':SHA(folder/resume),
                             'rng_sha256':sha256(rng.numpy().tobytes()).hexdigest(),'optimizer_steps':counts,
                             'tensor_sha256':model_digest(state['model'])}


def update(model,stream,row,fit,optimizer,arm):
    optimizer.zero_grad(set_to_none=True)
    groups,losses,active,member,calls = [],[],0,0,0
    for (x,pos,y),_ in AR.tensors(stream,[fit[j] for j in row['indices']]):
        groups.append(list(y.shape))
        live = y>=0
        active += int(live.sum())
        if arm=='raw':
            logits = model(x,pos).squeeze(2)
            assert logits.shape==(*y.shape,stream.classes)
            terms = F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction='sum')
        else:
            state = model.states(x,pos)
            assert state.shape==(*y.shape,AR.WIDTH)
            terms,used = model.factor.target_loss(state[live],y[live])
            member += sum(n*w for _,n,w in used)
            calls += len(used)
        loss = terms/row['active']
        loss.backward()
        losses.append(float(loss.detach()))
    assert groups==row.get('groups',row.get('shapes')) and active==row['active']
    assert not (arm=='factor' and row['member_rows']!=member) and np.isfinite(losses).all()
    optimizer.step()
    return sum(losses),calls


def continue_cell(out,seed,arm,streams,layout,fit,planned,bridge_step):
    stream = streams['raw' if arm=='raw' else 'bpe']
    model = new_model(seed,arm,streams,layout)
    low,optimizer,rng,source = restore(seed,arm,model,layout,fit,planned)
    trace = low['trace'][:]
    first_new = None
    begin = perf_counter()
    for at,row in enumerate(planned[len(trace):],len(trace)+1):
        tick = perf_counter()
        ce,calls = update(model,stream,row,fit,optimizer,arm)
        trace.append(row|{'cross_entropy':ce,'conditional_calls':calls,'step_s':perf_counter()-tick})
        if at==low['steps']+1:
            first_new = {'step':at,'indices':row['indices'],'tensor_sha256':model_digest(model.state_dict()),'cross_entropy':ce}
        if at==bridge_step and at<len(planned):
            torch.save(model.state_dict(),out/f'{seed}-{arm}-bridge-{at}.pt')
    elapsed = perf_counter()-begin
    assert len(trace)==len(planned) and torch.equal(rng,torch.get_rng_state())
    groups = steps_by_name(optimizer,model,arm,layout,fit,trace)
    weights,_,resume = checkpoint_names(seed,arm)
    torch.save(model.state_dict(),out/weights)
    spent = sum(r['work'] for r in trace)
    numeric = sum(w.numel()*w.element_size() for w in model.state_dict().values())
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),
                'steps':len(trace),'flops':spent,'seed':seed,'arm':arm,'parent_sha256':source['state_sha256']},out/resume)
    meta = {'steps':len(trace),'old_steps':low['steps'],'new_steps':len(trace)-low['steps'],'work':spent,'old_work':low['work'],
            'new_work':spent-low['work'],'trace':trace,'continued_train_seconds':elapsed,'parent':source,'first_new':first_new,
            'end_rng_sha256':sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),'end_optimizer_steps':groups,
            'head_and_trunk':{k:sum(row['parts'][k] for row in trace) for k in trace[0]['parts']},
            'weights_file':weights,'weights_sha256':SHA(out/weights),'resume_file':resume,'resume_sha256':SHA(out/resume),
            'numeric_weight_bytes':numeric,'old_weight_archive_bytes':(OLD[arm]/weights).stat().st_size,
            'weights_archive_bytes':(out/weights).stat().st_size,'bridge_step':bridge_step,
            'bridge_sha256':SHA(out/weights if len(trace)==bridge_step else out/f'{seed}-{arm}-bridge-{bridge_step}.pt')}
    SAVE(out/f'{seed}-{arm}-training.json',meta)
    print('Resumed',seed,arm,low['steps'],'->',len(trace),spent,flush=True)
    return model.eval(),meta


def old_files():
    sources = {}
    for arm,folder in OLD.items():
        lock,report = READ(folder/'lock.json'),READ(folder/'report.json')
        assert report['lock_sha256']==SHA(folder/'lock.json') and SHA(AR.WORDS)==lock['word_sha256']
        for row in report['rows']:
            if arm=='raw' and row['arm']!='raw':
                continue
            seed,i = row['seed'],row['index']
            file = folder/(f'frames/{seed}-raw-{i:02}.bin' if arm=='raw' else f'final/{seed}-{i:02}.bin')
            assert SHA(file)==row['file_sha256'] and file.stat().st_size==row['file_bytes']
            sources[seed,arm,i] = row
    assert len(sources)==80
    return sources


def float_score(model,arm,stream,frame,layout,counts):
    if arm=='raw':
        bits,teacher = AR.score(model,stream,frame)
        return float(bits[0]),teacher,None
    detail = grouped.score(model,stream,frame,layout,counts,factor=True)
    return sum(detail['root_inner_count'][:2]),None,detail['root_inner_count'][:2]


def old_payload(arm,row):
    if arm=='raw':
        return row['legal_nll_bits'],row['integer_nll_bits'],row['arithmetic_bits']
    return sum(row['candidate']['root_inner_count'][:2]),sum(row['integer_bits']),row['actual_arithmetic_bits']


def file_parts(model_bits,integer_bits,arith_bits,payload_bytes,frame_bytes):
    padding = payload_bytes*8-arith_bits
    header = (frame_bytes-payload_bytes)*8
    assert 0<=padding<8 and header==8*AR.wire.FRAME.size
    return {'float_path_bits':model_bits,'integer_bits':integer_bits,'arithmetic_bits':arith_bits,
            'integer_quantization_bits':integer_bits-model_bits,'arithmetic_termination_bits':arith_bits-integer_bits,
            'payload_padding_bits':padding,'header_bits':header,'file_bits':frame_bytes*8}


def encode_cell(out,seed,arm,streams,layout,counts,dev,frames,orig,lower,model,train):
    stream = streams['raw' if arm=='raw' else 'bpe']
    bridge = new_model(seed,arm,streams,layout).eval()
    path = out/(train['weights_file'] if train['steps']==train['bridge_step'] else f'{seed}-{arm}-bridge-{train["bridge_step"]}.pt')
    assert SHA(path)==train['bridge_sha256']
    bridge.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    start = perf_counter()
    endpoint = None if arm=='raw' else grouped.Endpoint(model.factor)
    startup_s = perf_counter()-start
    rows = []
    for i,(image,frame) in enumerate(zip(dev,frames,strict=True)):
        old = lower[seed,arm,i]
        assert orig[i]==old['identity']
        path = out/'frames'/f'{seed}-{arm}-{i:02}.bin'
        began = perf_counter()
        bits,teacher,root_inner = float_score(model,arm,stream,frame,layout,counts)
        bridge_bits,_,_ = float_score(bridge,arm,stream,frame,layout,counts)
        if arm=='raw':
            code = AR.code(path,model,stream,frame,image,teacher)
            high = file_parts(bits,code['integer_nll_bits'],code['arithmetic_bits'],code['payload_bytes'],code['file_bytes'])
        else:
            code = grouped.frame_roundtrip(path,model,stream,endpoint,np.concatenate(frame),image)
            np.testing.assert_allclose(root_inner,code['float_bits'],rtol=0,atol=.003)
            high = file_parts(bits,sum(code['integer_bits']),code['actual_arithmetic_bits'],code['payload_bytes'],code['file_bytes'])
        low = file_parts(*old_payload(arm,old),old['payload_bytes'],old['file_bytes'])
        # The low common 25-step branch is available for both representations.
        low_bridge = old['legal_nll_bits'] if arm=='raw' else sum(old['bridge']['25']['root_inner_count'][:2])
        rows.append({'seed':seed,'arm':arm,'index':i,'identity':orig[i],'low':low,'high':high,'high_frame':code,
                     'new_bridge_bits':bridge_bits,'old_bridge_bits':low_bridge,'root_inner_bits':root_inner,
                     'elapsed_s_including_scores':perf_counter()-began,'roundtrip_rgb8':True})
    SAVE(out/f'{seed}-{arm}-files.json',{'rows':rows,'endpoint_startup_s':startup_s})
    print('True RGB8 files',seed,arm,len(rows),flush=True)
    return rows


def run(out):
    fit,dev,roles = AR.sources()
    frozen = {a:READ(folder/'lock.json') for a,folder in OLD.items()}
    assert all(x['fit']==roles['fit'] for x in frozen.values())
    assert not frozen['raw']['sealed_or_formal_read'] and not frozen['factor']['formal_or_sealed_read']
    assert frozen['raw']['seen_diagnostic']==frozen['factor']['dev']==roles['seen_diagnostic']
    streams = {arm:AR.Stream(arm) for arm in AR.ARMS}
    layout = grouped.Layout(streams['bpe'])
    assert frozen['factor']['groups']==[x.tolist() for x in layout.groups]
    fit_data = {arm:[s.encode(x) for x in fit] for arm,s in streams.items()}
    dev_data = {arm:[s.encode(x) for x in dev] for arm,s in streams.items()}
    counts = np.bincount(np.concatenate([w for f in fit_data['bpe'] for w in f]),minlength=streams['bpe'].classes)
    assert counts.tolist()==frozen['factor']['fit_counts']
    lower = old_files()
    with patch.object(AR,'BUDGET',BUDGET):
        budgets = {(s,a):AR.schedule(s,fit_data['raw'],256) if a=='raw' else grouped.plan(s,fit_data['bpe'],layout)
                   for s in AR.SEEDS for a in ARMS}
    for seed in AR.SEEDS:
        rays = [budgets[seed,a] for a in ARMS]
        totals = [sum(r['work'] for r in x) for x in rays]
        assert max(abs(n-BUDGET) for n in totals)<=.05*BUDGET and abs(totals[0]-totals[1])<=.05*BUDGET
        assert all(x['indices']==y['indices'] for x,y in zip(*rays))
    out.mkdir(exist_ok=False)
    (out/'frames').mkdir()
    SAVE(out/'lock.json',{'protocol_sha256':SHA(ROOT/'protocol.md'),'source_sha256':SHA(Path(__file__)),
        'parent_locks':{a:SHA(f/'lock.json') for a,f in OLD.items()},'parent_reports':{a:SHA(f/'report.json') for a,f in OLD.items()},
        'word_sha256':SHA(AR.WORDS),'word_bytes':AR.WORDS.stat().st_size,'fit':roles['fit'],'dev':roles['seen_diagnostic'],
        'formal_or_sealed_read':False,'target':BUDGET,'plans':{f'{s}-{a}':b for (s,a),b in budgets.items()}})
    results = []
    for seed in AR.SEEDS:
        same_steps = min(len(budgets[seed,a]) for a in ARMS)
        for arm in (ARMS if seed==AR.SEEDS[0] else ARMS[::-1]):
            kind = 'raw' if arm=='raw' else 'bpe'
            model,ledger = continue_cell(out,seed,arm,streams,layout,fit_data[kind],budgets[seed,arm],same_steps)
            results.extend(encode_cell(out,seed,arm,streams,layout,counts,dev,dev_data[kind],roles['seen_diagnostic'],lower,model,ledger))
    assert len(results)==80
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'rows':results,'formal_or_sealed_read':False})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
