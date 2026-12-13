"""Exercise first-byte factorization in the native CIFAR discrete flow paths."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_ar_firstbyte as ar
import cifar10_fm_med_bpe_budget as pair
from cifar10_bpe80_lowrank_head import noisy_pairs as fixed_dev_noise
from cifar10_fm_sample_shards import generate
from rust_bpe_bytes import decode_rows


ROOT = Path('tmp/2026-12-11-cifar-fm-firstbyte')
PREVIOUS = pair.ROOT/'run-r01'
FM,EXACT = pair.flow.pilot,pair.exact
READ,SAVE,SHA = pair.read,pair.save,pair.sha
ARMS = ('dense','factor','raw')
BATCH_INDICES = (0,7,23,47)
SEED = 291203
WIDTH = FM.WIDTH
TARGET = 2**36


class FirstProjection(ar.FirstHead):
    """Use the audited AR target loss with FM's 24-channel convolution rows."""

    def __init__(self,dense,layout):
        nn.Module.__init__(self)
        self.layout = layout
        self.root = nn.Linear(dense.in_channels,256)
        self.members = nn.ModuleDict({str(g):nn.Linear(dense.in_channels,len(ids)) for g,ids in enumerate(layout.groups) if len(ids)>1})
        with torch.no_grad():
            for g,ids in enumerate(layout.groups):
                weight,bias = dense.weight[ids,:,0],dense.bias[ids]
                self.root.weight[g].copy_(bias.softmax(0)@weight)
                self.root.bias[g].copy_(bias.logsumexp(0))
                if len(ids)>1:
                    member = self.members[str(g)]
                    member.weight.copy_(weight)
                    member.bias.copy_(bias)


class FactorFlow(nn.Module):
    def __init__(self,dense,layout):
        super().__init__()
        self.core = deepcopy(dense)
        self.core.head = nn.Identity()
        self.head = FirstProjection(dense.head,layout)

    def hidden(self,state,time,active):
        return self.core.hidden(state,time,active)


class PackedProjection:
    """Project all non-singleton groups once, then normalize equal-width slices."""

    def __init__(self,head):
        self.root = head.root
        states,side,segments,order = [],[],[],[]
        member_start = out_start = 0
        for size in np.unique(head.layout.sizes):
            g = np.flatnonzero(head.layout.sizes==size)
            count = int(size)*len(g)
            order.extend(i for group in g for i in head.layout.groups[group])
            end = member_start+count if size>1 else member_start
            segments.append((int(size),torch.from_numpy(g),slice(member_start,end),slice(out_start,out_start+count)))
            if size>1:
                for group in g:
                    layer = head.members[str(group)]
                    states.append(layer.weight.detach()); side.append(layer.bias.detach())
            member_start,end_out = end,out_start+count
            out_start = end_out
        self.weight,self.bias = torch.cat(states),torch.cat(side)
        self.restore = torch.from_numpy(np.argsort(order))
        self.segments = segments

    def __call__(self,state):
        root = self.root(state).log_softmax(-1)
        members = F.linear(state,self.weight,self.bias)
        out = torch.empty((*state.shape[:-1],len(self.restore)),dtype=state.dtype)
        for size,group,member,output in self.segments:
            value = root[...,group]
            if size>1:
                shape = (*state.shape[:-1],len(group),size)
                value = (value.unsqueeze(-1)+members[...,member].reshape(shape).log_softmax(-1)).flatten(-2)
            out[...,output] = value
        return out.index_select(-1,self.restore)


class TimedFlow:
    def __init__(self,model,kind):
        self.model = model
        self.packed = PackedProjection(model.head) if kind=='factor' else None
        self.trunk_s = self.projection_s = 0.
        self.projected = [0,0]
        self.position_count = 0
        self.steps = 0

    def __call__(self,state,time,active):
        begin = perf_counter()
        values = self.model.hidden(state,time,active)
        corner = perf_counter()
        self.trunk_s += corner-begin
        n = state.numel()
        self.steps += 1
        self.position_count += n
        if self.packed is None:
            out = self.model.head(values)
            self.projected[0] += n*out.shape[1]
        else:
            out = self.packed(values.transpose(1,2)).transpose(1,2)
            self.projected[0] += n*256
            self.projected[1] += n*len(self.packed.weight)
        self.projection_s += perf_counter()-corner
        return out


def read_models():
    words,codec,streams,refs,authority = pair.tables()
    lock = READ(PREVIOUS/'inputs-lock.json')
    assert not lock['formal_read'] and lock['fit']==authority['fit'] and lock['ref']==authority['reference']
    assert SHA(pair.WORDS)==lock['sources'][str(pair.WORDS)] and len(words)==1280
    for role in ('fit','dev'):
        rows = streams[role,'bpe']
        np.testing.assert_array_equal(decode_rows(codec[0],[codec[2][row] for row in rows],3072,256),np.stack(streams[role,'raw']))
    base = {}
    receipts = {}
    for seed in pair.SEEDS:
        bpe = PREVIOUS/'train'/f'36-{seed}-bpe.pt'
        raw = lock['known'][f'36-{seed}-raw']
        descriptions = {'dense':(bpe,READ(bpe.with_suffix('.json'))['checkpoint_sha256']),
                        'raw':(Path(raw['path']),raw['checkpoint_sha256'])}
        for arm,(path,sha) in descriptions.items():
            assert SHA(path)==sha
            state = torch.load(path,map_location='cpu',weights_only=True)
            assert state['seed']==seed and state['device']=='cpu' and abs(state['total']-TARGET)<.05*TARGET
            model = pair.NATIVE_ENDPOINT(1280 if arm=='dense' else 256).eval()
            model.load_state_dict(state['model'],strict=True)
            base[seed,arm] = model
            receipts[f'{seed}-{arm}'] = {'path':str(path),'sha256':sha,'work':state['total'],'steps':len(state['trace'])}
    return words,codec,streams,refs,authority,lock,base,receipts


def make_batch(rows,seed,step,indices):
    lens = [len(rows[i]) for i in indices]
    width = max(lens)
    y = torch.full((2,width),-100,dtype=torch.long)
    for j,(index,length) in enumerate(zip(indices,lens,strict=True)):
        y[j,:length] = torch.from_numpy(rows[index].astype(np.int64))
    rng = torch.Generator().manual_seed(pair.old_high.noise_seed(seed,step))
    time = torch.rand(2,generator=rng)
    x = FM.transition(y,time,1280,rng)
    return x,time,y,y>=0


def work(layout,y,active,kind):
    paid = y.numel()
    logical = {'input':6*paid*(FM.EMBED+1)*WIDTH*3,'body':6*paid*WIDTH*WIDTH*3}
    group_rows = 0
    if kind=='dense':
        logical['output'] = 6*paid*WIDTH*1280
    else:
        valid_ids = y[active].numpy()
        sizes = layout.sizes[layout.first[valid_ids]]
        group_rows = int(np.where(sizes>1,sizes,0).sum())
        logical.update(root=6*len(valid_ids)*WIDTH*256,member=6*group_rows*WIDTH)
    return logical,group_rows


def update(model,optimizer,batch,layout,kind):
    x,t,y,active = batch
    start = perf_counter()
    optimizer.zero_grad(set_to_none=True)
    hidden = model.hidden(x,t,active)
    front = perf_counter()
    if kind=='dense':
        z = model.head(hidden)
        loss = F.cross_entropy(z,y)
        assert z.shape==(2,1280,y.shape[1])
        routed = []
    else:
        total,routed = model.head.target_loss(hidden.transpose(1,2)[active],y[active])
        loss = total/int(active.sum())
    scored = perf_counter()
    loss.backward()
    backed = perf_counter()
    optimizer.step()
    end = perf_counter()
    parts,expected = work(layout,y,active,kind)
    assert expected==sum(n*w for _,n,w in routed)
    return {'s':end-start,'trunk_s':front-start,'loss_readout_s':scored-front,'backward_s':backed-scored,'adamw_s':end-backed,
        'training_flop':sum(parts.values()),'shape_terms':parts,'ce':float(loss.detach()),'raw_group_calls':len(routed),
        'hidden_shape':list(hidden.shape),'active':int(active.sum()),'paid':y.numel(),'member_output_elements':expected}


def timed_updates(dense,factor,rows,layout):
    pairs = list(islice(pair.base.batches(SEED,80),max(BATCH_INDICES)+1))
    result = []
    for i in BATCH_INDICES:
        batch = make_batch(rows,SEED,i,pairs[i])
        for trial in range(8):
            order = ('dense','factor') if (trial+i)%2 else ('factor','dense')
            timed = {}
            for kind in order:
                m = deepcopy(dense if kind=='dense' else factor).train()
                opt = torch.optim.AdamW(m.parameters(),lr=.001)
                timed[kind] = update(m,opt,batch,layout,kind)
            result.append({'batch':i,'fit_indices':pairs[i],'trial':trial,'warmup':trial<2,'order':list(order),'cells':timed})
    return result


def verify_probabilities(dense,factor,fit,layout):
    ids = next(iter(pair.base.batches(SEED,80)))
    x,t,y,active = make_batch(fit,SEED,0,ids)
    with torch.no_grad():
        h = factor.hidden(x,t,active)
        torch.testing.assert_close(h,dense.hidden(x,t,active),rtol=0,atol=0)
        torch.testing.assert_close(h,factor.hidden(x.masked_fill(~active,100),t,active),rtol=0,atol=0)
        assert (h.transpose(1,2)[~active]==0).all()
        chosen = h.transpose(1,2)[active][:256].detach().double()
        labels = y[active][:256]
    chosen.requires_grad_()
    head = deepcopy(factor.head).double()
    oracle = head.expanded(chosen)
    routed,_ = head.target_loss(chosen,labels)
    expanded = -oracle[torch.arange(len(labels)),labels].sum()
    params = (chosen,*head.parameters())
    left = torch.autograd.grad(routed,params,allow_unused=True)
    right = torch.autograd.grad(expanded,params)
    error = max(float((b if a is None else a-b).abs().max()) for a,b in zip(left,right,strict=True))
    assert error<1e-10 and abs(float(routed.detach()-expanded.detach()))<1e-10
    np.testing.assert_allclose(oracle.detach().logsumexp(1),0,rtol=0,atol=2e-14)
    with torch.no_grad():
        visible = h.transpose(1,2)[active][:256]
        packed = PackedProjection(factor.head)(visible)
        plain = factor.head.expanded(visible)
        torch.testing.assert_close(packed,plain,rtol=0,atol=2e-6)
        widths = layout.widths
        _,mean,sizes,_ = EXACT.prepare(packed.numpy(),widths,len(packed))
        collapsed = np.zeros_like(mean)
        p = packed.double().softmax(-1).numpy()
        for group in layout.groups:
            for i,w in enumerate(sizes):
                collapsed[:,i] += p[:,group[widths[group]==w]].sum(1)
        np.testing.assert_allclose(collapsed,np.exp(mean),rtol=0,atol=2e-12)
    return {'gradient_max_abs':error,'loss_diff':float(routed.detach()-expanded.detach()),
            'packed_logprob_max_abs':float((packed-plain).abs().max()),'valid_group_widths':sizes.tolist(),
            'mixed_width_groups':sum(len(np.unique(layout.widths[g]))>1 for g in layout.groups),
            'width_probability_max_abs':float(abs(collapsed-np.exp(mean)).max()),'padding_checked':True}


def exact_endpoint(words,codec,tally):
    widths = np.array(list(map(len,words)))

    def callback(scores,free,key,timing):
        start = perf_counter()
        logp,group,lens,_ = EXACT.prepare(scores,widths,len(free))
        prepared = perf_counter()
        extra = FM.SIZE-len(free)*int(lens[0])
        dp = EXACT.suffix(group,lens-lens[0],extra)
        built = perf_counter()
        tokens = EXACT.exact_sample(logp,widths-lens[0],dp,extra,key['constraint_seed'])
        sampled = perf_counter()
        timing['constraint_s'] += sampled-start
        rgb = EXACT.decode(words,tokens)
        direct = decode_rows(codec[0],[codec[2][tokens]],FM.SIZE,256)[0]
        np.testing.assert_array_equal(FM.pixel_rows(words,tokens),direct)
        np.testing.assert_array_equal(FM.pixels(direct),rgb)
        timing['decode_s'] += perf_counter()-sampled
        tally.update({'prepare_fp64_s':prepared-start,'suffix_s':built-prepared,'exact_draw_s':sampled-built,
            'negative_log_length_mass':float(-dp[0,extra]),'suffix_nbytes':dp.nbytes,
            'native_logits_nbytes':scores.nbytes,'width_table_nbytes':group.nbytes,'width_support':lens.tolist(),
            'constant_width_observation':bool(np.all(widths==1)),'width_log_mass':group,
            'token_scores_sha256':sha256(scores.tobytes()).hexdigest(),'device_transfer_bytes':0})
        return {'failure':None,'free_bytes':int(widths[free].sum())},tokens,free,rgb
    return callback


def sample(model,kind,words,codec,key):
    start = perf_counter()
    observer = TimedFlow(model,kind)
    initialized = perf_counter()
    timing,tally = {},{}
    raw_words = tuple(bytes([i]) for i in range(256))
    args = (raw_words,None) if kind=='raw' else (words,exact_endpoint(words,codec,tally))
    status,ids,free,rgb = generate(observer,args[0],None,[key],timings=timing,endpoint=args[1])[0]
    elapsed = perf_counter()-initialized
    assert observer.steps==16
    width_log_mass = tally.pop('width_log_mass',None)
    if status['failure'] is None:
        assert rgb.shape==(32,32,3) and rgb.dtype==np.uint8
        raw = FM.pixel_rows(args[0],ids)
        np.testing.assert_array_equal(FM.pixels(raw),rgb)
    meta = key|status|timing|tally|{'total_s':elapsed,'model_warm_call_setup_s':initialized-start,
          'actual_trunk_s':observer.trunk_s,'actual_head_s':observer.projection_s,'projection_outputs':observer.projected,
          'model_paid_positions':observer.position_count,'steps':observer.steps}
    return meta,{'ids':ids,'free':free,'rgb':rgb,**({'width_log_mass':width_log_mass} if width_log_mass is not None else {})}


@torch.inference_mode()
def nll(models,dev,layout):
    out = {}
    for phase in range(3):
        values = {'dense':[],'factor':[]}
        for _,x,time,y,active in fixed_dev_noise(dev,1,phase):
            for k,m in models.items():
                h = m.hidden(x,time,active)
                logits = m.head(h).transpose(1,2).log_softmax(-1) if k=='dense' else PackedProjection(m.head)(h.transpose(1,2))
                for i in range(len(y)):
                    n = int(active[i].sum())
                    a = y[i,:n]
                    np.testing.assert_equal(layout.widths[a.numpy()].sum(),FM.SIZE)
                    losses = -logits[i,:n].gather(1,a[:,None])[:,0].double().numpy()
                    multi = layout.widths[a.numpy()]>1
                    values[k].append([float(losses.sum()/FM.SIZE/np.log(2)),float(losses[multi].sum()/FM.SIZE/np.log(2))])
        out[str(phase)] = values
    return out


def run(out):
    words,codec,streams,_,_,locked,models,responses = read_models()
    # The group layout only depends on the frozen vocabulary, shared with the AR experiment.
    stream = ar.old.Stream('bpe')
    assert stream.words==words
    layout = ar.Layout(stream)
    dense=models[SEED,'dense']; raw=models[SEED,'raw']; factor=FactorFlow(dense,layout).eval()
    fit=streams['fit','bpe']; dev=streams['dev','bpe']
    out.mkdir(exist_ok=False)
    SAVE(out/'lock.json',{'protocol_sha256':SHA(ROOT/'protocol.md'),'source_sha256':SHA(Path(__file__)),
        'base_lock_sha256':SHA(PREVIOUS/'inputs-lock.json'),'checkpoint_sources':responses,'word_sha256':SHA(pair.WORDS),
        'fit':locked['fit'],'dev':locked['ref'],'identities':locked['identities'][:4],'batches':list(BATCH_INDICES),
        'formal_or_sealed_read':False,'integer_probability_quantization':False})
    check = verify_probabilities(dense,factor,fit,layout)
    print('Readout probability and true B2 gradients verified',flush=True)
    updates = timed_updates(dense,factor,fit,layout)
    SAVE(out/'updates.json',updates)
    print('Paired real CPU training updates timed',flush=True)
    jobs = {'dense':dense,'factor':factor,'raw':raw}
    keys = locked['identities'][:4]
    samples = []
    for k,m in jobs.items():
        sample(m,k,words,codec,keys[0])
    for i,key in enumerate(keys):
        order = ARMS[i%3:]+ARMS[:i%3]
        for arm in order:
            stats,data = sample(jobs[arm],arm,words,codec,key)
            artifact = out/f'{arm}-{i:02}.npz'
            np.savez_compressed(artifact,**data)
            samples.append(stats|{'arm':arm,'sha256':SHA(artifact),'artifact':artifact.name})
        print('Generated native 16 steps',key['identity'],flush=True)
    choice = [r['cells'] for r in updates if not r['warmup']]
    median_train = {k:float(np.median([r[k]['s'] for r in choice])) for k in ('dense','factor')}
    flange = {k:float(np.median([r['total_s'] for r in samples if r['arm']==k])) for k in ARMS}
    billed = {k:sum(r[k]['training_flop'] for r in choice) for k in ('dense','factor')}
    gates = {'flop':billed['factor']<=.8*billed['dense'],'cpu_update':median_train['factor']<=.9*median_train['dense'],
             'rgb_endpoint':flange['factor']<=1.1*flange['dense'],'legal':all(r['failure'] is None for r in samples)}
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'check':check,'samples':samples,'update_median_s':median_train,
        'generation_median_s':flange,'optimizer_matrix_flop':billed,'engineering_gates':gates,'next_train_allowed':all(gates.values()),
        'frozen_conversion_dev_nll':nll({'dense':dense,'factor':factor},dev,layout),'short_training_run':False})


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
