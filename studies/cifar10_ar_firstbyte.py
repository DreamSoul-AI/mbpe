"""First-byte output factorization for the existing CIFAR AR coding contract."""

from argparse import ArgumentParser
from bisect import bisect_right
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_ar_compute_code as old


ROOT = Path('tmp/2026-12-10-cifar-ar-firstbyte')
PRIOR = old.ROOT/'run-r02'
WINDOW,SIZE,TOTAL,WIDTH = old.WINDOW,old.SIZE,old.TOTAL,old.WIDTH
SEEDS,READ,SAVE,SHA = old.SEEDS,old.read,old.save,old.sha
BYTE_CLASSES = 256


class Layout:
    def __init__(self,stream):
        self.widths = stream.widths
        self.first = np.array([x[0] for x in stream.words],dtype=np.int64)
        self.groups = tuple(np.flatnonzero(self.first==b) for b in range(BYTE_CLASSES))
        self.sizes = np.array(list(map(len,self.groups)))
        self.member = np.empty(stream.classes,dtype=np.int64)
        for g,ids in enumerate(self.groups):
            assert len(ids) and ids[0]==g and self.widths[g]==1
            assert all(stream.words[i][0]==g for i in ids)
            self.member[ids] = np.arange(len(ids))
        assert sum(self.sizes)==stream.classes and len(np.unique(self.first))==BYTE_CLASSES
        self.maximum = np.array([self.widths[ids].max() for ids in self.groups])


class FirstHead(nn.Module):
    def __init__(self,dense,layout):
        super().__init__()
        self.layout = layout
        self.root = nn.Linear(WIDTH,BYTE_CLASSES)
        self.members = nn.ModuleDict({str(g):nn.Linear(WIDTH,len(ids)) for g,ids in enumerate(layout.groups) if len(ids)>1})
        with torch.no_grad():
            for g,ids in enumerate(layout.groups):
                source_weight,source_bias = dense.weight[ids],dense.bias[ids]
                self.root.weight[g].copy_(source_bias.softmax(0)@source_weight)
                self.root.bias[g].copy_(source_bias.logsumexp(0))
                if len(ids)>1:
                    child = self.members[str(g)]
                    child.weight.copy_(source_weight)
                    child.bias.copy_(source_bias)

    def target_loss(self,state,labels):
        if state.ndim!=2 or labels.shape!=state.shape[:1] or not len(labels) or (labels<0).any():
            raise ValueError('Invalid active target rows')
        group = torch.from_numpy(self.layout.first[labels.numpy()])
        member = torch.from_numpy(self.layout.member[labels.numpy()])
        primary = F.cross_entropy(self.root(state),group,reduction='sum')
        order = torch.argsort(group,stable=True)
        counts = torch.bincount(group,minlength=BYTE_CLASSES).tolist()
        by_group = state[order].split(counts)
        y = member[order].split(counts)
        secondary = []
        used = []
        for key,layer in self.members.items():
            j = int(key)
            if counts[j]:
                secondary.append(F.cross_entropy(layer(by_group[j]),y[j],reduction='sum'))
                used.append((j,counts[j],layer.out_features))
        return primary+(torch.stack(secondary).sum() if secondary else 0),used

    def expanded(self,state):
        roots = self.root(state).log_softmax(-1)
        result = torch.empty((*state.shape[:-1],len(self.layout.first)),dtype=state.dtype,device=state.device)
        for g,ids in enumerate(self.layout.groups):
            root = roots[...,g:g+1]
            if len(ids)>1:
                root = root+self.members[str(g)](state).log_softmax(-1)
            result[...,ids] = root
        return result


class FactorAR(nn.Module):
    def __init__(self,original,layout):
        super().__init__()
        self.trunk,self.embed,self.positions = original.trunk,original.embed,original.positions
        self.norm = original.head[0]
        self.factor = FirstHead(original.head[1],layout)

    def input_features(self,ids,positions):
        return self.embed(ids[...,0])+self.positions(positions)

    def states(self,x,p):
        return self.norm(self.trunk(self.input_features(x,p)))


class CacheView:
    arity,classes,head = 1,WIDTH,nn.Identity()

    def __init__(self,model):
        self.trunk = model.trunk
        self.input_features = model.input_features


class Endpoint:
    """Root adjustment computes only groups with words crossing the byte boundary."""

    def __init__(self,head):
        self.layout = head.layout
        self.root = tuple(x.detach().numpy() for x in (head.root.weight,head.root.bias))
        self.children = {int(k):tuple(x.detach().numpy() for x in (m.weight,m.bias)) for k,m in head.members.items()}
        self.rules = {}
        for r in range(1,WINDOW+1):
            affected = np.flatnonzero(self.layout.maximum>r)
            starts = np.r_[0,self.layout.sizes[affected].cumsum()]
            if len(affected):
                all_ids = np.concatenate([self.layout.groups[g] for g in affected])
                legal = self.layout.widths[all_ids]<=r
                mats,bs = zip(*(self.children[g] for g in affected),strict=True)
                self.rules[r] = (affected,starts,np.concatenate(mats),np.concatenate(bs),legal)

    def roots(self,state,remaining):
        w,b = self.root
        score = (w@state+b).astype(np.float64)
        branches = {}
        pay = 0
        if remaining in self.rules:
            affected,starts,w,b,legal = self.rules[remaining]
            values = (w@state+b).astype(np.float64)
            masked = np.where(legal,values,-np.inf)
            score[affected] += np.logaddexp.reduceat(masked,starts[:-1])-np.logaddexp.reduceat(values,starts[:-1])
            branches = {int(g):masked[left:right] for g,left,right in zip(affected,starts[:-1],starts[1:],strict=True)}
            pay = len(values)
        return score-np.logaddexp.reduce(score),branches,pay

    def child(self,state,group,branches):
        if group in branches:
            row = branches[group]
            return row-np.logaddexp.reduce(row),0
        if group not in self.children:
            return np.zeros(1),0
        w,b = self.children[group]
        scores = (w@state+b).astype(np.float64)
        return scores-np.logaddexp.reduce(scores),len(scores)

    def expanded(self,state,remaining):
        root,branches,_ = self.roots(state,remaining)
        output = np.empty(len(self.layout.first))
        for g,ids in enumerate(self.layout.groups):
            output[ids] = root[g]+self.child(state,g,branches)[0]
        return output


def integer_cdf(logp):
    p = np.exp(logp)
    valid = np.isfinite(logp)
    assert valid.any() and np.isfinite(p).all()
    frequencies = np.floor(p*(TOTAL-int(valid.sum()))).astype(np.int64)+valid
    frequencies[np.argmax(p)] += TOTAL-frequencies.sum()
    assert frequencies.sum()==TOTAL and np.all(frequencies[valid]>0) and not frequencies[~valid].any()
    return np.r_[0,frequencies.cumsum()]


class Range:
    """The original 64-bit interval recurrence with one explicit CDF per event."""

    def __init__(self,payload=None):
        self.low,self.high,self.code,self.pending = 0,old.wire.TOP,0,0
        self.H,self.Q = old.wire.HALF,old.wire.QUARTER
        self.reader = None if payload is None else old.wire.BitReader(payload)
        self.writer = old.wire.BitWriter() if payload is None else None
        if self.reader is not None:
            for _ in range(64):
                self.code = 2*self.code+self.reader.get()

    def emit(self,bit):
        self.writer.put(bit)
        for _ in range(self.pending):
            self.writer.put(1-bit)
        self.pending = 0

    def event(self,row,symbol,*,total=TOTAL):
        width = self.high-self.low+1
        if self.reader is not None:
            value = ((self.code-self.low+1)*total-1)//width
            symbol = bisect_right(row,value)-1
        assert 0<=symbol<len(row)-1 and row[symbol+1]>row[symbol]
        self.high = self.low+width*int(row[symbol+1])//total-1
        self.low += width*int(row[symbol])//total
        while True:
            if self.high<self.H:
                if self.writer is not None:
                    self.emit(0)
            elif self.low>=self.H:
                if self.writer is not None:
                    self.emit(1)
                self.low -= self.H; self.high -= self.H; self.code -= self.H
            elif self.low>=self.Q and self.high<3*self.Q:
                if self.writer is not None:
                    self.pending += 1
                self.low -= self.Q; self.high -= self.Q; self.code -= self.Q
            else:
                break
            self.low,self.high = 2*self.low,2*self.high+1
            if self.reader is not None:
                self.code = 2*self.code+self.reader.get()
        return symbol

    def finish(self):
        self.pending += 1
        self.emit(int(self.low>=self.Q))
        return self.writer.finish()


@torch.inference_mode()
def transcode(model,stream,endpoint,*,truth=None,payload=None):
    assert (truth is None)!=(payload is None)
    view = CacheView(model)
    coder = Range(payload)
    data = []
    previous,address = stream.classes,0
    integer_bits = np.zeros(2)
    float_bits = np.zeros(2)
    cdf_rows = np.zeros(2,dtype=np.int64)
    cdf_entries = np.zeros(2,dtype=np.int64)
    boundary_outputs,conditional_outputs = 0,0
    while address<SIZE:
        remaining = WINDOW-address%WINDOW
        if remaining==WINDOW:
            cache = None
            previous = stream.classes
        hidden,cache = old.step(view,torch.tensor([previous]),address,cache)
        state = model.norm(hidden)[0].numpy()
        root,branches,paid = endpoint.roots(state,remaining)
        boundary_outputs += paid
        token = None if truth is None else truth[len(data)]
        group_given = None if token is None else endpoint.layout.first[token]
        root_table = integer_cdf(root)
        group = coder.event(root_table,group_given)
        cdf_rows[0] += 1; cdf_entries[0] += len(root_table)
        integer_bits[0] += np.log2(TOTAL/(root_table[group+1]-root_table[group]))
        float_bits[0] -= root[group]/np.log(2)
        inner,paid = endpoint.child(state,group,branches)
        conditional_outputs += paid
        allowed = np.flatnonzero(np.isfinite(inner))
        if len(allowed)>1:
            inner_table = integer_cdf(inner)
            slot = coder.event(inner_table,None if token is None else endpoint.layout.member[token])
            integer_bits[1] += np.log2(TOTAL/(inner_table[slot+1]-inner_table[slot]))
            cdf_rows[1] += 1; cdf_entries[1] += len(inner_table)
        else:
            slot = allowed.item()
        float_bits[1] -= inner[slot]/np.log(2)
        previous = endpoint.layout.groups[group][slot]
        assert token is None or previous==token
        need = stream.widths[previous]
        assert 1<=need<=remaining
        address += int(need)
        data.append(previous)
    assert address==SIZE and (truth is None or len(data)==len(truth))
    result = {'integer_bits':integer_bits.tolist(),'float_bits':float_bits.tolist(),'cdf_rows':cdf_rows.tolist(),
        'cdf_entries':cdf_entries.tolist(),'boundary_member_projection_rows':boundary_outputs,
        'other_member_projection_rows':conditional_outputs}
    return np.array(data,dtype=np.int64),None if truth is None else coder.finish(),result


def frame_roundtrip(path,model,stream,driver,ids,source):
    began = perf_counter()
    _,(bits,length),probe = transcode(model,stream,driver,truth=ids)
    encoding = perf_counter()-began
    path.write_bytes(old.wire.FRAME.pack(len(bits),zlib.crc32(source))+bits)
    frame = path.read_bytes()
    n,crc = old.wire.FRAME.unpack_from(frame)
    assert n==len(frame)-old.wire.FRAME.size
    start = perf_counter()
    result,_,readback = transcode(model,stream,driver,payload=frame[old.wire.FRAME.size:])
    out = stream.decode(stream.split(result))
    assert zlib.crc32(out)==crc
    np.testing.assert_array_equal(result,ids)
    np.testing.assert_array_equal(out,source)
    np.testing.assert_array_equal(old.pixel.vq.unscan(out),old.pixel.vq.unscan(source))
    assert probe==readback and abs(length-sum(probe['integer_bits']))<3
    return probe|{'actual_arithmetic_bits':length,'payload_bytes':n,'file_bytes':len(frame),'file_sha256':SHA(path),
                  'encoding_s':encoding,'decode_s':perf_counter()-start}


def plan(seed,images,layout):
    book = old.CompleteBudget(old.BUDGET)
    result = []
    for indices in old.batches(seed,len(images)):
        frames = [images[i] for i in indices]
        shapes = old.describe_groups(frames)
        labels = np.concatenate([w for f in frames for w in f])
        group = layout.first[labels]
        paid,parts,base,triangle = old.work(shapes,0)
        roots = 6*WIDTH*BYTE_CLASSES*len(labels)
        child_rows = int(np.where(layout.sizes[group]>1,layout.sizes[group],0).sum())
        members = 6*WIDTH*child_rows
        work = base+roots+members
        if not book.fits_closer(work):
            break
        book.commit(work)
        parts.update(head_root=roots,head_member=members)
        result.append({'indices':indices,'shapes':[list(x) for x in shapes],'paid':paid,'active':len(labels),
                       'parts':parts,'work':work,'triangle':triangle+roots+members,'member_rows':child_rows,
                       'dense_active_only_work':base+6*WIDTH*len(labels)*len(layout.first)})
    return result


def check_head(model,stream,images):
    (x,pos,target),_ = next(iter(old.tensors(stream,images)))
    future = x.clone(); future[:,4:] = (future[:,4:]+17)%(stream.classes+1)
    with torch.no_grad():
        actual = model.states(x,pos)
        assert torch.equal(actual[:,:4],model.states(future,pos)[:,:4])
        states = actual[target>=0][:384].double().requires_grad_()
    states.requires_grad_()
    labels = target[target>=0][:384]
    head = deepcopy(model.factor).double()
    expanded = head.expanded(states)
    torch.testing.assert_close(expanded.logsumexp(-1),torch.zeros(len(states),dtype=torch.float64),rtol=0,atol=1e-12)
    fast,paid = head.target_loss(states,labels)
    exact = -expanded[torch.arange(len(states)),labels].sum()
    bindings = (states,*head.parameters())
    a = torch.autograd.grad(fast,bindings,allow_unused=True)
    b = torch.autograd.grad(exact,bindings)
    error = max(float((z if x is None else x-z).abs().max()) for x,z in zip(a,b,strict=True))
    assert error<1e-10 and abs(float(fast.detach()-exact.detach()))<1e-10
    driver = Endpoint(model.factor)
    oracle = Endpoint(head)
    z = states.detach()[0].float().numpy()
    full = driver.expanded(z,WINDOW)
    full64 = oracle.expanded(z.astype(np.float64),WINDOW)
    fp32_error = 0.
    for remain in range(1,WINDOW+1):
        row = driver.expanded(z,remain)
        other = old.masked_logprobs(full,remain,stream.widths)
        np.testing.assert_allclose(row,other,rtol=0,atol=1e-6)
        row64 = oracle.expanded(z.astype(np.float64),remain)
        reference64 = old.masked_logprobs(full64,remain,stream.widths)
        np.testing.assert_allclose(row64,reference64,rtol=0,atol=1e-12)
        finite = np.isfinite(row)
        fp32_error = max(fp32_error,float(abs(row[finite]-other[finite]).max()))
        assert np.isfinite(row).sum()==sum(stream.widths<=remain)
    return {'positions':len(states),'loss_difference':float(fast.detach()-exact.detach()),'gradient_max_abs':error,
            'supported_width_cases':WINDOW,'fp32_legal_logprob_max_abs':fp32_error,
            'causality_checked':True,'routed_groups':len(paid)}


def train(model,stream,images,rows,folder,seed):
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
    loss_trace = []
    start = perf_counter()
    for i,row in enumerate(rows,1):
        optimizer.zero_grad(set_to_none=True)
        selected = [images[i] for i in row['indices']]
        shapes,active,member_rows,calls = [],0,0,0
        losses = []
        phase = perf_counter()
        for (x,pos,y),_ in old.tensors(stream,selected):
            state = model.states(x,pos)
            assert y.shape==state.shape[:2]
            shapes.append(list(y.shape))
            live = y>=0
            active += int(live.sum())
            total,used = model.factor.target_loss(state[live],y[live])
            member_rows += sum(r*w for _,r,w in used)
            calls += len(used)
            loss = total / row['active']
            loss.backward()
            losses.append(float(loss.detach()))
        assert shapes==row['shapes'] and active==row['active'] and member_rows==row['member_rows']
        optimizer.step()
        loss_trace.append(row|{'ce':sum(losses),'whole_step_s':perf_counter()-phase,'conditional_projection_calls':calls})
        if i in (15,25):
            torch.save(model.state_dict(),folder/f'{seed}-branch-{i}.pt')
    file = folder/f'{seed}-final.pt'
    torch.save(model.state_dict(),file)
    stop = folder/f'{seed}-resume.pt'
    torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),
                'seed':seed,'steps':len(rows),'work':sum(row['work'] for row in rows)},stop)
    result = {'seed':seed,'steps':len(rows),'work':sum(row['work'] for row in rows),'seconds':perf_counter()-start,
        'trace':loss_trace,'weights_sha256':SHA(file),'weights_bytes':file.stat().st_size,'resume_sha256':SHA(stop),
        'parameters':sum(x.numel() for x in model.parameters())}
    SAVE(folder/f'{seed}-training.json',result)
    print('Trained factor',seed,result['steps'],result['work'],flush=True)
    return result


@torch.inference_mode()
def score(model,stream,frame,layout,counts,*,factor):
    output = np.zeros((4,3))
    total = np.zeros(3)
    for (x,p,_),windows in old.tensors(stream,[frame]):
        full = (model.factor.expanded(model.states(x,p)) if factor else model(x,p).squeeze(2)).numpy().astype(np.float64)
        for k,(_,ids) in enumerate(windows):
            row = full[k,:len(ids)]
            remain = WINDOW-p[k,:len(ids)].numpy()%WINDOW
            allowed = stream.widths[None,:]<=remain[:,None]
            z = np.where(allowed,row,-np.inf)
            numerator = z[np.arange(len(ids)),ids]
            mass = np.logaddexp.reduce(z,axis=1)
            group = layout.first[ids]
            group_mass = np.logaddexp.reduce(np.where(layout.first[None,:]==group[:,None],z,-np.inf),axis=1)
            bits = np.column_stack((mass-group_mass,group_mass-numerator,np.ones(len(ids))*np.log(2)))/np.log(2)
            total += bits.sum(0)
            for i,mask in enumerate((layout.sizes[group]==1, (layout.sizes[group]>1)&(layout.sizes[group]<=4),
                                     layout.sizes[group]>4,counts[ids]<=10)):
                output[i] += bits[mask].sum(0)
    return {'root_inner_count':total.tolist(),'by_group_size_and_rare':output.tolist()}


def initialize(stream,layout,seed):
    return FactorAR(old.initialize({'raw':old.Stream('raw'),'bpe':stream},seed)['bpe'],layout)


def run(out):
    assert not READ(PRIOR/'lock.json')['sealed_or_formal_read']
    authority = READ(PRIOR/'lock.json')
    baseline = READ(PRIOR/'report.json')
    assert baseline['lock_sha256']==SHA(PRIOR/'lock.json') and not baseline['failures'] and len(baseline['rows'])==80
    fit,dev,roles = old.sources()
    assert authority['fit']==roles['fit'] and authority['seen_diagnostic']==roles['seen_diagnostic'] and SHA(old.WORDS)==authority['word_sha256']
    stream = old.Stream('bpe'); layout = Layout(stream)
    train_frames = [stream.encode(x) for x in fit]
    test_frames = [stream.encode(x) for x in dev]
    counts = np.bincount(np.concatenate([w for f in train_frames for w in f]),minlength=stream.classes)
    cost = {seed:plan(seed,train_frames,layout) for seed in SEEDS}
    old_rows = {(r['seed'],r['arm'],r['index']):r for r in baseline['rows']}
    reuse = {(s,a):READ(PRIOR/f'{s}-{a}-training.json') for s in SEEDS for a in old.ARMS}
    prereg = {}
    for s in SEEDS:
        nll = reuse[s,'bpe']
        assert SHA(PRIOR/f'{s}-bpe.pt')==nll['weights_sha256'] and len(nll['trace'])==15
        f = cost[s]
        shared = sum(r['work'] for r in f[:15]); full = sum(r['work'] for r in f)
        assert all(a['indices']==b['indices'] for a,b in zip(f,nll['trace']))
        gate = shared<=.8*nll['work'] and abs(full-old.BUDGET)<=.05*old.BUDGET and all(
            abs(full-reuse[s,a]['work'])<=.05*old.BUDGET for a in old.ARMS)
        prereg[s] = {'head_cost_gate':gate,'steps':len(f),'work':full,'same_update_work':shared,'old_dense_work':nll['work']}
    out.mkdir(exist_ok=False)
    SAVE(out/'lock.json',{'protocol_sha256':SHA(ROOT/'protocol.md'),'code_sha256':SHA(Path(__file__)),
        'original_lock_sha256':SHA(PRIOR/'lock.json'),'original_report_sha256':SHA(PRIOR/'report.json'),
        'word_sha256':SHA(old.WORDS),'fit':roles['fit'],'dev':roles['seen_diagnostic'],'pretraining_budget_gate':prereg,
        'groups':[x.tolist() for x in layout.groups],'fit_counts':counts.tolist(),'formal_or_sealed_read':False})
    assert all(x['head_cost_gate'] for x in prereg.values())
    initial = initialize(stream,layout,SEEDS[0]).eval()
    first_check = check_head(initial,stream,[train_frames[i] for i in cost[SEEDS[0]][0]['indices']])
    driver = Endpoint(initial.factor)
    (out/'initial').mkdir()
    torch.save(initial.state_dict(),out/'initial'/f'{SEEDS[0]}.pt')
    preliminary = []
    for i,(image,frame) in enumerate(zip(dev,test_frames,strict=True)):
        md = frame_roundtrip(out/'initial'/f'{i:02}.bin',initial,stream,driver,np.concatenate(frame),image)
        preliminary.append(md)
    SAVE(out/'preflight.json',{'checks':first_check,'files':preliminary,'logit_weights_sha256':SHA(out/'initial'/f'{SEEDS[0]}.pt')})
    print('Preflight passed 20/20 true files and legal probability',flush=True)
    results = []
    (out/'final').mkdir()
    for seed in SEEDS:
        model = initialize(stream,layout,seed)
        trained = train(model,stream,train_frames,cost[seed],out,seed)
        model.eval()
        bridges = {}
        for i in (15,25):
            m = initialize(stream,layout,seed).eval()
            m.load_state_dict(torch.load(out/f'{seed}-branch-{i}.pt',weights_only=True))
            bridges[i] = m
        dense = old.initialize({'raw':old.Stream('raw'),'bpe':stream},seed)['bpe'].eval()
        dense.load_state_dict(torch.load(PRIOR/f'{seed}-bpe.pt',weights_only=True))
        start = perf_counter()
        driver = Endpoint(model.factor)
        setup = perf_counter()-start
        driver_plan_bytes = sum(sum(x.nbytes for x in bundle) for bundle in driver.rules.values())
        rows = []
        for i,(image,frame) in enumerate(zip(dev,test_frames,strict=True)):
            expected = score(model,stream,frame,layout,counts,factor=True)
            across = frame_roundtrip(out/'final'/f'{seed}-{i:02}.bin',model,stream,driver,np.concatenate(frame),image)
            np.testing.assert_allclose(expected['root_inner_count'][:2],across['float_bits'],rtol=0,atol=.003)
            dense_score = score(dense,stream,frame,layout,counts,factor=False)
            a,b = (old_rows[seed,k,i] for k in old.ARMS)
            assert a['identity']==b['identity']==roles['seen_diagnostic'][i]
            np.testing.assert_allclose(sum(dense_score['root_inner_count'][:2]),b['legal_nll_bits'],rtol=0,atol=.003)
            rows.append(across|{'seed':seed,'index':i,'identity':a['identity'],'candidate':expected,'dense':dense_score,
                        'dense_file_bytes':b['file_bytes'],'raw_file_bytes':a['file_bytes'],
                        'raw15_path_bits':a['bridge_legal_bits'],'raw25_path_bits':a['legal_nll_bits'],
                        'bridge':{str(k):score(m,stream,frame,layout,counts,factor=True) for k,m in bridges.items()}})
        SAVE(out/f'{seed}-files.json',{'rows':rows,'endpoint_startup_s':setup,'endpoint_plan_buffer_bytes':driver_plan_bytes,
                'weights_sha256':trained['weights_sha256']})
        results.extend(rows)
        print('Encoded factor',seed,len(rows),flush=True)
    SAVE(out/'report.json',{'lock_sha256':SHA(out/'lock.json'),'rows':results,'dictionary_bytes':old.WORDS.stat().st_size,
                           'preflight_verified':len(preliminary),'formal_or_sealed_read':False})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
