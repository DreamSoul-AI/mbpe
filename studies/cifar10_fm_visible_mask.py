"""CPU-only diagnostic: count masked byte predictions separately from visible tokens."""
import csv
from hashlib import sha256
from itertools import islice
import platform
from time import perf_counter
import numpy as np
import psutil
import tokenizers
import torch
from torch import nn
from torch.nn import functional as F

import cifar10_bpe_discrete_fm as pilot
from cifar10_fm_bit44 import truth
from cifar10_fm_common_vae import archive, guard
from cifar10_fm_cost_ledger import batches
from cifar10_fm_hilbert import setup, save, sha, read, scan, inverse
from cifar10_fm_hole_qualification import locked
from cifar10_fm_med_bpe_budget import WORDS
from rust_bpe_bytes import native_text, pack_text

MASK, PAD, SIZE = 1280, 1281, 3072
ARMS = ('raw','runs','bpe')
STEPS = (0,4,8,12,15,16)
PANELS = ('pixel','prefix')
TRUNK, HEAD = 6*3*(13*24+24*24), 6*24*256


def write_rows(path, rows):
    with path.open('x', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(out):
    receipt, book = locked()
    fit, ref, _, roles = truth()
    assert roles['fit']==receipt['fit'] and roles['seen_diagnostic']==receipt['ref']
    rgb = np.concatenate((fit,ref))
    rows = scan(rgb,'row')
    np.testing.assert_array_equal(inverse(rows,'row'),rgb)
    assert rows.dtype==np.uint8 and rows.shape==(100,SIZE)
    pairs = np.concatenate([np.array(list(islice(batches(291203,n),n//2)))+start
                            for start,n in ((0,80),(80,20))])
    draws = np.stack([np.random.default_rng([131213,i]).random(1024) for i in range(100)])
    archive(out/'inputs.npz',dict(rgb=rgb,rows=rows,pairs=pairs,draws=draws))
    save(out/'binding.json',dict(protocol=sha(out.parent/'protocol.md'),inputs=sha(out/'inputs.npz'),
          fit=receipt['fit'],dev=receipt['ref'],words=str(WORDS),dictionary=sha(WORDS),
          steps=STEPS,panels=PANELS,arms=ARMS,torch=torch.__version__,numpy=np.__version__,
          tokenizers=tokenizers.__version__,python=platform.python_version(),
          threads=torch.get_num_threads(),formal=False,optimizer_steps=0))
    print(WORDS, len(book[1]), rows.shape, pairs.shape)


def load_inputs(out):
    binding = read(out/'binding.json')
    assert binding['protocol']==sha(out.parent/'protocol.md')
    assert binding['inputs']==sha(out/'inputs.npz') and binding['dictionary']==sha(WORDS)
    with np.load(out/'inputs.npz') as data:
        return dict(data)


def visible_mask(draw, step, panel):
    keep = draw < step/16
    if panel=='prefix':
        keep = np.arange(1024) < keep.sum()
    return np.repeat(keep,3)


def runs(mask):
    return np.r_[0, np.flatnonzero(mask[1:]!=mask[:-1])+1, SIZE]


class Codec:
    def __init__(self):
        _, (self.rust, self.words, self.order, _) = locked()
        self.remap = np.argsort(self.order)
        self.length = np.array([len(w) for w in self.words]+[0])
        self.sizes = sorted(set(self.length[:MASK])-{1})
        self.multis = set(self.words[256:])

    def encode(self, payload, seen, arm):
        if (seen.shape!=(SIZE,) or seen.dtype!=np.bool_ or payload.dtype!=np.uint8
                or payload.shape!=(int(seen.sum()),) or arm not in ARMS):
            raise ValueError('Invalid public stream')
        grid = np.full(SIZE,MASK,dtype=np.int64)
        grid[seen] = payload
        if arm=='raw':
            starts = np.arange(SIZE)
        else:
            cut = runs(seen)
            holes = cut[:-1][~seen[cut[:-1]]]
            if arm=='runs' or not len(payload):
                starts = np.sort(np.r_[np.flatnonzero(seen),holes])
            else:
                left = cut[:-1][seen[cut[:-1]]]
                sizes = np.diff(cut)[seen[cut[:-1]]]
                text = pack_text(payload[None],256)[0]
                offsets = np.r_[0,sizes.cumsum()]
                pieces = [text[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
                native = [e.ids for e in self.rust.encode_batch(pieces,add_special_tokens=False)]
                if native_text(self.rust,native)!=pieces:
                    raise ValueError('Rust segment roundtrip')
                counts = np.array(list(map(len,native)))
                ids = self.remap[np.concatenate(native)]
                widths = self.length[ids]
                prior = np.r_[0,widths.cumsum()[:-1]]
                if not np.array_equal(prior[np.r_[0,counts.cumsum()[:-1]]],offsets[:-1]):
                    raise ValueError('Crossed a mask boundary')
                pos = prior + np.repeat(left-offsets[:-1],counts)
                grid[pos] = ids
                starts = np.sort(np.r_[pos,holes])
        return np.column_stack((grid[starts],starts,np.diff(np.r_[starts,SIZE]))).astype(np.int16)

    def unpack(self, state, seen, arm):
        ids, start, width = state.astype(np.int64).T
        if (not len(ids) or start[0]!=0 or min(width)<=0 or np.any((ids<0)|(ids>MASK))
                or not np.array_equal(start+width,np.r_[start[1:],SIZE])):
            raise ValueError('Illegal span or token')
        visible = ids!=MASK
        if not np.array_equal(np.repeat(visible,width),seen):
            raise ValueError('Span disagrees with public mask')
        if (np.any(self.length[ids[visible]]!=width[visible])
                or (arm!='bpe' and np.any(ids[visible]>=256))
                or (arm=='raw' and np.any(width!=1))
                or (arm!='raw' and np.any(~visible[1:] & ~visible[:-1]))):
            raise ValueError('Illegal representation')
        # -1 is never a decoded byte. No target reaches this method.
        x = np.full(SIZE,-1,dtype=np.int16)
        x[seen] = np.frombuffer(b''.join(self.words[w] for w in ids[visible]),np.uint8)
        return x

    def minimum(self, payload, seen):
        # Ignore rank and allow any dictionary segmentation, separately within each span.
        cut = runs(seen)
        total = int((~seen[cut[:-1]]).sum())
        data, pos = payload.tobytes(), 0
        for n in np.diff(cut)[seen[cut[:-1]]]:
            end = pos+int(n)
            d = [0]*(int(n)+1)
            for j in range(1,int(n)+1):
                best = d[j-1]+1
                for size in self.sizes:
                    if size>j:
                        break
                    if d[j-size]+1 < best and data[pos+j-size:pos+j] in self.multis:
                        best = d[j-size]+1
                d[j] = best
            total += d[-1]
            pos = end
        assert pos==len(data)
        return total


def check_counterfactual(a,b):
    if a.dtype!=b.dtype or a.shape!=b.shape or a.tobytes()!=b.tobytes():
        raise ValueError('Future-dependent serialization')


def negative_controls(codec):
    x = np.arange(SIZE,dtype=np.uint8)
    seen = np.arange(SIZE)<3
    state = codec.encode(x[seen],seen,'runs')
    seen2 = seen.copy()
    seen2[2]=False
    bad = state.copy()
    bad[0,0]=PAD
    leaked = state.copy()
    leaked[-1,0]=int(x[3])
    wrong = state.copy()
    wrong[-1,2]-=1
    rejected = {}
    for name,fn in {
        'future_payload':lambda:codec.encode(x,seen,'bpe'),
        'missing_visible':lambda:codec.encode(x[:2],seen,'bpe'),
        'cross_boundary':lambda:codec.unpack(state,seen2,'runs'),
        'pad_inside':lambda:codec.unpack(bad,seen,'runs'),
        'truncated':lambda:codec.unpack(wrong,seen,'runs'),
        'future_in_state':lambda:check_counterfactual(state,leaked),
    }.items():
        try:
            fn()
        except ValueError as exc:
            rejected[name]=str(exc)
        else:
            raise AssertionError(name)
    return rejected


def streams(out):
    data = load_inputs(out)
    codec = Codec()
    rejected = negative_controls(codec)
    offsets = np.empty((2,6,100,3,2),np.int64)
    shortest = np.empty((2,6,100),np.int64)
    parts, records = [], []
    pos = 0
    pair_of = np.argsort(data['pairs'].ravel())//2
    for p,panel in enumerate(PANELS):
        for t,step in enumerate(STEPS):
            guard()
            for i,row in enumerate(data['rows']):
                seen = visible_mask(data['draws'][i],step,panel)
                changed = row.copy()
                changed[~seen] ^= 255
                assert np.all(changed[~seen]!=row[~seen])
                minimum = codec.minimum(row[seen],seen)
                shortest[p,t,i] = minimum
                for a,arm in enumerate(ARMS):
                    start = perf_counter()
                    state = codec.encode(row[seen],seen,arm)
                    encode_s = perf_counter()-start
                    other = codec.encode(changed[seen],seen,arm)
                    check_counterfactual(state,other)
                    public = codec.unpack(state,seen,arm)
                    assert np.all(public[~seen]==-1)
                    public[~seen]=row[~seen]
                    rgb = inverse(public.astype(np.uint8)[None],'row')[0]
                    np.testing.assert_array_equal(rgb,data['rgb'][i],strict=True)
                    offsets[p,t,i,a]=[pos,pos+len(state)]
                    pos += len(state)
                    parts.append(state)
                    assert minimum<=len(state)
                    holes = int((~seen).sum())
                    records.append(dict(panel=panel,step=step,image=i,role='fit' if i<80 else 'dev',
                        pair=int(pair_of[i]),arm=arm,known=SIZE-holes,missing=holes,slots=len(state),
                        mask_slots=int((state[:,0]==MASK).sum()),minimum=minimum,
                        state_sha=sha256(state.tobytes()).hexdigest(),cf_equal=1,source_exact=1,
                        encode_s=encode_s))
            print(panel,step,pos,flush=True)
    sizes = np.diff(offsets,axis=-1)[...,0]
    for rec in records:
        p,t,a = PANELS.index(rec['panel']),STEPS.index(rec['step']),ARMS.index(rec['arm'])
        pair = data['pairs'][rec['pair']]
        paid = int(max(sizes[p,t,pair,a]))
        rec.update(padded=paid,padding=paid-rec['slots'],min_padded=int(max(shortest[p,t,pair])),
                   trunk=paid*TRUNK if rec['step']<16 else 0,head=rec['missing']*HEAD)
    archive(out/'states.npz',dict(states=np.concatenate(parts),offsets=offsets,minimum=shortest))
    write_rows(out/'per-image.csv',records)
    save(out/'streams.json',dict(rejected=rejected,states=len(records),counterfactual=len(records),
        nonempty=sum(r['missing']>0 for r in records),archive=sha(out/'states.npz'),
        image_data=sha(out/'per-image.csv'),failures=0))


def load_states(out):
    assert sha(out/'states.npz')==read(out/'streams.json')['archive']
    with np.load(out/'states.npz') as f:
        return dict(f)


def route(states, grid):
    # No labels. Each row covers the same physical grid, with zero-width PAD.
    length = max(map(len,states))
    table = torch.zeros(2,length,3,dtype=torch.long)
    table[:,:,0] = PAD
    for i,s in enumerate(states):
        table[i,:len(s)] = torch.from_numpy(s)
    ids,start,width = table.unbind(-1)
    active = ids!=PAD
    if (not torch.equal(start,(width.cumsum(1)-width)*active)
            or not torch.all(width.sum(1)==SIZE) or not torch.equal(active,width>0)):
        raise ValueError('Malformed batch')
    owner = torch.repeat_interleave(torch.arange(ids.numel()),width.flatten(),output_size=2*SIZE)
    missing = torch.where(ids.flatten()[owner]==MASK)[0]
    if not len(missing):
        raise ValueError('No targets')
    selected = owner[missing]
    within = missing%SIZE-start.flatten()[selected]
    if (within<0).any() or (within>=width.flatten()[selected]).any():
        raise ValueError('Bad offset')
    # Position table is public. Pointer to mask owner, its length and internal offset suffice.
    slot_pos = torch.cat((grid[start],width.unsqueeze(2).float()/SIZE),dim=2)
    query_pos = torch.cat((grid[missing%SIZE],(within.float()/SIZE).unsqueeze(1)),dim=1)
    return ids,active,owner,missing,selected,slot_pos,query_pos


def hidden(model,r,step):
    ids,active,_,_,_,slot_pos,_ = r
    words = model.embedding(ids)
    words = torch.cat((words[:,:,:4]+slot_pos,words[:,:,4:]),dim=2)
    features = torch.cat((words,words.new_full((*ids.shape,1),step/16)),dim=-1)
    mask = active[:,None,:]
    x = F.silu(model.input(features.transpose(1,2)*mask))*mask
    return x+F.silu(model.body(x))*mask


def query(model,h,r,dense=False):
    _,_,owner,missing,selected,_,query_pos = r
    # Gather only missing columns. The diagnostic dense path projects every byte.
    if dense:
        position = query_pos.new_zeros((owner.numel(),4))
        position[missing] = query_pos
        selected = owner
    else:
        position = query_pos
    x = h.transpose(1,2).reshape(-1,24).index_select(0,selected)
    x = torch.cat((x[:,:4]+position,x[:,4:]),dim=1)
    scores = model.head(x.T.unsqueeze(0))[0].T
    return scores[missing] if dense else scores


def coordinates():
    y,x,c = np.indices((32,32,3))
    return torch.tensor(np.stack([scan(v,'row')[0] for v in (x/31,y/31,c/2)],1),
                        dtype=torch.float32)


def model256():
    torch.manual_seed(291203)
    model = pilot.Endpoint(PAD)
    model.head = nn.Conv1d(24,256,1)
    assert model.embedding.padding_idx==PAD
    return model


def detached(x):
    return x.detach().numpy().copy()


def verify_probe(out,model,codec,arm,step,rows,seen,states,r,grid,scores,targets,loss,grad_h,role):
    keys = ('ids','active','owner','missing','selected','slot_pos','query_pos')
    snap = {k:detached(v) for k,v in zip(keys,r,strict=True)}
    snap.update({'grad_'+k:detached(v.grad) for k,v in model.named_parameters()})
    snap.update(scores=detached(scores),targets=detached(targets),loss=detached(loss),grad_h=detached(grad_h))
    flipped = rows.copy()
    flipped[~seen] ^= 255
    alt = [codec.encode(x[m],m,arm) for x,m in zip(flipped,seen,strict=True)]
    for old,new in zip(states,alt,strict=True):
        check_counterfactual(old,new)
    second = route(alt,grid)
    assert all(torch.equal(a,b) for a,b in zip(r,second,strict=True))
    with torch.no_grad():
        alt_scores = query(model,hidden(model,second,step),second)
        assert torch.equal(scores,alt_scores)
    model.zero_grad(set_to_none=True)
    hx = hidden(model,r,step)
    hx.retain_grad()
    full = query(model,hx,r,dense=True)
    other_loss = F.cross_entropy(full,targets,reduction='sum')/len(targets)
    other_loss.backward()
    errors = {}
    for name,first,second in [('scores',scores,full),('ce',loss,other_loss),('hidden',grad_h,hx.grad)]+[
            (k,torch.from_numpy(snap['grad_'+k]),v.grad) for k,v in model.named_parameters()]:
        torch.testing.assert_close(first,second,rtol=1e-5,atol=2e-6)
        errors[name] = float((first.detach()-second.detach()).abs().max())
    archive(out/f'{role}-{arm}-probe.npz',snap)
    return errors


def probe(out):
    data,cache = load_inputs(out),load_states(out)
    grid, codec, model = coordinates(), Codec(), model256()
    weights = {k:detached(v) for k,v in model.state_dict().items()}
    archive(out/'weights.npz',weights)
    events,check,charges = [],{},[]
    def count(layer,inputs,output):
        events.append((inputs[0].shape,output.shape,layer.weight.numel()))
    hooks = [layer.register_forward_hook(count) for layer in (model.input,model.body,model.head)]
    pred = np.zeros((2,5,100,3,SIZE),np.uint8)
    for p,panel in enumerate(PANELS):
        for t,step in enumerate(STEPS[:-1]):
            for k,pair in enumerate(data['pairs']):
                if k%10==0:
                    guard()
                role = 'fit' if k<40 else 'dev'
                rows = data['rows'][pair]
                seen = np.stack([visible_mask(d,step,panel) for d in data['draws'][pair]])
                for a,arm in enumerate(ARMS):
                    events.clear()
                    model.zero_grad(set_to_none=True)
                    states = [cache['states'][b:e] for b,e in cache['offsets'][p,t,pair,a]]
                    public = np.stack([codec.unpack(s,m,arm) for s,m in zip(states,seen,strict=True)])
                    begin = perf_counter()
                    r = route(states,grid)
                    routed = perf_counter()
                    h = hidden(model,r,step)
                    verify = p==0 and step==8 and k in (0,40)
                    if verify:
                        h.retain_grad()
                    after_trunk = perf_counter()
                    scores = query(model,h,r)
                    after_head = perf_counter()
                    missing = r[3]
                    targets = torch.from_numpy(rows).flatten()[missing].long()
                    loss = F.cross_entropy(scores,targets,reduction='sum')/len(targets)
                    loss.backward()
                    after_backward = perf_counter()
                    fill = torch.from_numpy(public).flatten()
                    fill.index_copy_(0,missing,scores.detach().argmax(1).short())
                    filled = fill.reshape(2,SIZE).numpy()
                    assert filled.min()>=0 and filled.max()<=255
                    written = filled.astype(np.uint8)
                    rgb = inverse(written,'row')
                    end = perf_counter()
                    np.testing.assert_array_equal(scan(rgb,'row'),written)
                    np.testing.assert_array_equal(written[seen],rows[seen])
                    pred[p,t,pair,a] = written
                    H = int((~seen).sum())
                    L = max(map(len,states))
                    assert scores.shape==(H,256) and torch.isfinite(scores).all()
                    assert np.array_equal(missing.numpy(),np.flatnonzero(~seen))
                    assert [tuple(s) for s,_,_ in events]==[(2,13,L),(2,24,L),(1,24,H)]
                    assert [tuple(s) for _,s,_ in events]==[(2,24,L),(2,24,L),(1,256,H)]
                    assert all(torch.isfinite(v.grad).all() for v in model.parameters())
                    assert not torch.count_nonzero(model.embedding.weight.grad[PAD])
                    work = [6*b*n*f for _,(b,_,n),f in events]
                    assert sum(work)==TRUNK*2*L+HEAD*H
                    # Named live storage. Account for all three int64 fields of table behind ids.
                    named = 2*L*(3*8+1+4*4)+2*SIZE*8+H*(2*8+4*4)
                    charges.append(dict(panel=panel,step=step,pair=k,role=role,arm=arm,
                        paid=2*L,H=H,conv_input=work[0],conv_body=work[1],conv_head=work[2],
                        ce=float(loss.detach()),routing_bytes=named,coord_adds=4*(2*L+H),
                        backward_scatter_adds=24*H,hidden_layout_copy_elements=24*2*L,
                        gather_elements=24*H,writeback_elements=H,logit_bytes=4*256*H,
                        route_s=routed-begin,trunk_s=after_trunk-routed,query_s=after_head-after_trunk,
                        ce_backward_s=after_backward-after_head,write_s=end-after_backward))
                    if verify:
                        check[role+'-'+arm]=verify_probe(out,model,codec,arm,step,rows,seen,
                             states,r,grid,scores,targets,loss,h.grad,role)
            print(panel,step,len(charges),flush=True)
    for hook in hooks:
        hook.remove()
    for k,v in model.state_dict().items():
        np.testing.assert_array_equal(detached(v),weights[k])
    archive(out/'writeback.npz',dict(rows=pred,rgb=inverse(pred.reshape(-1,SIZE),'row').reshape(
        2,5,100,3,32,32,3)))
    write_rows(out/'batches.csv',charges)
    save(out/'probe.json',dict(batches=len(charges),weights=sha(out/'weights.npz'),
         args_checked=len(check),errors=check,writeback=sha(out/'writeback.npz'),
         charges=sha(out/'batches.csv'),forward_failures=0,optimizer_steps=0,
         parameters=sum(v.numel() for v in model.parameters())))


def report(out):
    data = load_inputs(out)
    costs = read(out/'probe.json')
    assert sha(out/'batches.csv')==costs['charges']
    assert sha(out/'per-image.csv')==read(out/'streams.json')['image_data']
    with (out/'batches.csv').open() as f:
        bills = list(csv.DictReader(f))
    with (out/'per-image.csv').open() as f:
        images = list(csv.DictReader(f))
    assert len(bills)==1500 and len(images)==3600
    idx = {(r['panel'],int(r['step']),int(r['image']),r['arm']):r for r in images}
    assert len(idx)==3600
    totals,comparison = [],[]
    time_fields = ('route_s','trunk_s','query_s','ce_backward_s','write_s')
    for role,n,base in (('fit',40,0),('dev',10,40)):
        draws = np.random.default_rng(131214).integers(n,size=(4096,n))
        for panel in PANELS:
            for step in (*STEPS[:-1],-1):
                cost = np.zeros((n,4),np.int64)
                paid = {}
                for a,arm in enumerate(ARMS):
                    sub = [b for b in bills if b['role']==role and b['panel']==panel
                           and b['arm']==arm and (step==-1 or int(b['step'])==step)]
                    assert len(sub)==n*(5 if step==-1 else 1)
                    group = []
                    for b in sub:
                        j = int(b['pair'])
                        records = [idx[panel,int(b['step']),int(i),arm] for i in data['pairs'][j]]
                        assert int(b['paid'])==sum(int(z['padded']) for z in records)
                        assert int(b['H'])==sum(int(z['missing']) for z in records)
                        charge = sum(int(b[k]) for k in ('conv_input','conv_body','conv_head'))
                        assert charge==sum(int(z['trunk'])+int(z['head']) for z in records)
                        cost[j-base,a] += charge
                        if arm=='bpe':
                            cost[j-base,3] += 2*int(records[0]['min_padded'])*TRUNK+int(b['H'])*HEAD
                        group += records
                    def total(field):
                        return sum(int(b[field]) for b in sub)
                    paid[arm] = total('paid')
                    conv = int(cost[:,a].sum())
                    totals.append(dict(role=role,panel=panel,step=step,arm=arm,batches=len(sub),
                        effective=sum(int(q['slots']) for q in group),paid=total('paid'),
                        mask_slots=sum(int(q['mask_slots']) for q in group),
                        H=total('H'),trunk=total('paid')*TRUNK,head=total('conv_head'),conv=conv,
                        coord_adds=total('coord_adds'),scatter_adds=total('backward_scatter_adds'),
                        gather_elements=total('gather_elements'),layout_upper=total('hidden_layout_copy_elements'),
                        writeback=total('writeback_elements'),routing_bytes_sum=total('routing_bytes'),
                        routing_bytes_max=max(int(b['routing_bytes']) for b in sub),
                        logit_bytes=total('logit_bytes'),logit_bytes_max=max(int(b['logit_bytes']) for b in sub),
                        encode_s=sum(float(z['encode_s']) for z in group),
                        **{k:sum(float(b[k]) for b in sub) for k in time_fields}))
                full = cost.sum(0)
                boot = cost[draws].sum(1)
                q = np.quantile(1-boot[:,2]/boot[:,1],[.025,.975])
                comparison.append(dict(role=role,panel=panel,step=step,
                    runs_vs_raw=float(1-full[1]/full[0]),bpe_vs_raw=float(1-full[2]/full[0]),
                    trunk_vs_runs=1-paid['bpe']/paid['runs'],bpe_vs_runs=float(1-full[2]/full[1]),
                    lower=float(q[0]),upper=float(q[1]),min_vs_runs=float(1-full[3]/full[1]),
                    min_paid=int(paid['bpe']-(full[2]-full[3])//TRUNK)))
    write_rows(out/'totals.csv',totals)
    write_rows(out/'paired.csv',comparison)
    main = [r for r in comparison if r['panel']=='pixel' and r['step'] in (-1,8)]
    assert len(main)==4
    passed = all(r['bpe_vs_runs']>=0.05 for r in main)
    summary = dict(main=main,conv_gate=passed,grid_bytes=coordinates().nbytes,
        step_all=-1,paired_draws=4096,zero_targets=600,extra_embeddings_vs_byte=1024*12,
        grad_abs=max(max(e.values()) for e in costs['errors'].values()),
        steps=STEPS[:-1],formal=False,optimizer_steps=0)
    print(summary)
    save(out/'report.json',summary)


if __name__=='__main__':
    directory,phase=setup()
    guard()
    {'prepare':prepare,'streams':streams,'probe':probe,'report':report}[phase](directory)
