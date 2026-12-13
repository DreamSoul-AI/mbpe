"""Measured matmul and explicit storage ledger for pixel-token attention. No optimizer."""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
import csv
import gc
import math
import platform

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode

import cifar10_mosaic_codecs as tiles
from cifar10_fm_visible_mask import (load_inputs, locked, WORDS, archive, guard, write_rows,
                                    sha, save, read, setup)

OLD = Path('tmp/2026-12-13-cifar-visible-mask/run-r01')
MOSAIC = tiles.ROOT/'run-r01'
SIDES = (32,64,128)
D, W = 24,256
ARMS = {'raw':256,'bpe':1280}
MODES = ('global','window')
GIB = 1024**3


def digest(x):
    return sha256(x.tobytes()).hexdigest()


def paid(B,L,V,mode):
    width = L if mode=='global' else W
    blocks = math.ceil(L/width)
    vertices = B*L
    edges = B*blocks*width**2
    work = dict(qkv=18*vertices*D**2,project=6*vertices*D**2,
                expand=24*vertices*D**2,contract=24*vertices*D**2,
                qk=6*edges*D,av=6*edges*D,head=6*vertices*D*V)
    return dict(B=B,L=L,V=V,paid=vertices,edges=edges,attn_pad=B*(blocks*width-L),
                matrix_bytes=4*edges,logit_bytes=4*vertices*V,**work,total=sum(work.values()))


def batches(data):
    for k,pair in enumerate(data['pairs']):
        yield ('fit' if k<40 else 'dev')+str(k),list(map(int,pair))
    for j,side in enumerate(SIDES):
        yield 'frame'+str(side),[100+j]


def prepare(out):
    prior = load_inputs(OLD)
    ids,book = locked()
    meta = read(MOSAIC/'manifest.json')
    report = read(MOSAIC/'report.json')
    assert not meta['formal_data_read'] and not report['formal_data_read']
    assert meta['sources'][str(WORDS)]==sha(WORDS)
    assert ids['fit']==read(OLD/'binding.json')['fit'] and ids['ref']==read(OLD/'binding.json')['dev']
    path = MOSAIC/'objects/input-256.npy'
    assert sha(path)==report['original_object_sha256']
    lut = np.asarray(meta['layout'])
    mosaic = np.load(path,allow_pickle=False)
    expected = prior['rgb'][lut].transpose(0,2,1,3,4).reshape(256,256,3)
    np.testing.assert_array_equal(mosaic,expected,strict=True)
    images = list(prior['rgb'])+[mosaic[:n,:n].copy() for n in SIDES]
    streams,records = {'pairs':prior['pairs']},[]
    (out/'wire').mkdir()
    widths = np.array(list(map(len,book[1])))
    for i,x in enumerate(images):
        if i%20==0:
            guard()
        n = len(x)
        raw = tiles.scan(x)
        wire = out/f'wire/{i}.mbp'
        tiles.write_stream(wire,x,book,'frame')
        assert tiles.read_stream(wire,x,book,'frame')==digest(x)
        raw_path = out/f'wire/{i}.rgbscan'
        with raw_path.open('xb') as f:
            f.write(raw.tobytes())
        raw = np.frombuffer(raw_path.read_bytes(),np.uint8)
        assert np.array_equal(tiles.offset_inverse(raw,n,n),x)
        payload = wire.read_bytes()
        count, = tiles.COUNT.unpack_from(payload,tiles.HEADER.size)
        tokens = tiles.unpack(payload[tiles.HEADER.size+tiles.COUNT.size:],count)
        if i>=100:
            old = MOSAIC/f'objects/{n}-frame.mbp'
            proof = report['sizes'][str(n)]
            assert digest(x)==proof['original_sha256']
            assert sha(old)==sha(wire)==proof['bpe']['arms']['frame']['stream_sha256']
        else:
            assert digest(x)==(ids['fit']+ids['ref'])[i]
        identity = i if i<100 else 100+n
        length = widths[tokens]
        start = length.cumsum()-length
        assert length.sum()==len(raw)
        keep = np.random.default_rng([131217,identity]).random(len(raw))[start]<.5
        expanded = np.repeat(keep,length)
        streams[f'keep{i}']=expanded
        for arm,target,mask in [('raw',raw,expanded),('bpe',tokens,keep)]:
            v = ARMS[arm]
            noise = np.random.default_rng([131217,identity,v]).integers(v,size=len(target))
            streams[f'{arm}{i}']=target
            streams[f'{arm}_input{i}']=np.where(mask,target,noise).astype(np.uint16)
        records.append(dict(i=i,role='fit' if i<80 else ('dev' if i<100 else 'frame'),
             side=n,raw=len(raw),bpe=count,keep_bytes=int(expanded.sum()),keep_tokens=int(keep.sum()),
             rgb_sha=digest(x),mask_sha=digest(expanded),raw_sha=sha(raw_path),bpe_sha=sha(wire),
             bpe_file_bytes=len(payload),raw_exact=1,bpe_exact=1))
    archive(out/'inputs.npz',streams)
    write_rows(out/'images.csv',records)
    rows = []
    for name,indices in batches(streams):
        for mode in MODES:
            for arm,v in ARMS.items():
                lens = [len(streams[f'{arm}{i}']) for i in indices]
                rows.append(dict(name=name,images=' '.join(map(str,indices)),mode=mode,
                      arm=arm,active=sum(lens),pad=len(indices)*max(lens)-sum(lens),
                      **paid(len(indices),max(lens),v,mode)))
    write_rows(out/'shapes.csv',rows)
    save(out/'lock.json',dict(protocol=sha(out.parent/'protocol.md'),inputs=sha(out/'inputs.npz'),
        ledger=sha(out/'shapes.csv'),words=sha(WORDS),layout=lut.tolist(),old=sha(OLD/'binding.json'),
        mosaic=sha(path),original=sha(MOSAIC/'report.json'),python=platform.python_version(),
        torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),formal=False,
        training_updates=0))
    print(len(images),len(rows),[(r['side'],r['raw'],r['bpe']) for r in records[-3:]])


def data_for(out):
    lock = read(out/'lock.json')
    assert lock['inputs']==sha(out/'inputs.npz') and lock['ledger']==sha(out/'shapes.csv')
    assert lock['protocol']==sha(out.parent/'protocol.md')
    with np.load(out/'inputs.npz',allow_pickle=False) as z:
        return dict(z)


class Denoiser(nn.Module):
    def __init__(self,v):
        super().__init__()
        torch.manual_seed(291203)
        self.norm1 = nn.LayerNorm(D)
        self.qkv = nn.Linear(D,3*D)
        self.project = nn.Linear(D,D)
        self.norm2 = nn.LayerNorm(D)
        self.expand = nn.Linear(D,4*D)
        self.contract = nn.Linear(4*D,D)
        self.norm3 = nn.LayerNorm(D)
        self.embedding = nn.Embedding(v+1,D,padding_idx=v)
        self.head = nn.Linear(D,v)

    def forward(self,x,active,mode):
        b,n = x.shape
        angle = torch.arange(n)[:,None]*torch.exp(-math.log(10000)*torch.arange(0,D,2)/D)
        pos = torch.cat((angle.sin(),angle.cos()),dim=1)
        # Fixed sinusoidal time input at 1/2. No extra projection.
        h = (self.embedding(x)+pos+torch.cos(torch.arange(D)*.5))*active.unsqueeze(-1)
        qkv = self.qkv(self.norm1(h))
        width = n if mode=='global' else W
        extra = (-n)%width
        if extra:
            qkv = F.pad(qkv,(0,0,0,extra))
        valid = F.pad(active,(0,extra)).reshape(-1,width)
        # Empty padding-only windows are discarded. Give them one harmless valid key.
        valid[:,0] |= ~valid.any(dim=1)
        q,k,value = qkv.reshape(-1,width,3*D).chunk(3,dim=2)
        scores = torch.bmm(q*(D**-.5),k.transpose(1,2))
        scores.masked_fill_(~valid[:,None,:],float('-inf'))
        prob = scores.softmax(-1)
        del scores
        ctx = torch.bmm(prob,value).reshape(b,n+extra,D)[:,:n]
        h = (h+self.project(ctx))*active.unsqueeze(-1)
        h = (h+self.contract(F.gelu(self.expand(self.norm2(h)))))*active.unsqueeze(-1)
        return self.head(self.norm3(h))


def tensors(items):
    for x in items:
        if isinstance(x,torch.Tensor):
            yield x
        elif isinstance(x,(tuple,list)):
            yield from tensors(x)


class Ledger(TorchDispatchMode):
    """Explicit tensor-storage high water at dispatcher boundaries. No retained tensor objects."""
    def __init__(self):
        super().__init__()
        self.phase = 'forward'
        self.live = {}
        self.history = []
        self.peaks = {}
        self.mats = []
        self.memory_min = psutil.virtual_memory().available
        self.proc = psutil.Process()
        self.rss_max = self.proc.memory_info().rss
        self.paths = {
            ('forward',False):iter(['qkv','project','expand','contract','head']),
            ('forward',True):iter(['qk','av']),
            ('backward',False):iter(k for k in ('head','contract','expand','project','qkv') for _ in range(2)),
            ('backward',True):iter(['av','av','qk','qk'])}

    def track(self,op,items):
        self.live = {k:r for k,r in self.live.items() if not k.expired()}
        for x in tensors(items):
            st = x.untyped_storage()
            ref = StorageWeakRef(st)
            if ref not in self.live and st.nbytes():
                self.live[ref]=dict(origin=op,shape=list(x.shape),dtype=str(x.dtype),
                                    size=st.nbytes(),born=len(self.history))
        total = sum(v['size'] for v in self.live.values())
        if total>self.peaks.get(self.phase,{}).get('bytes',0):
            self.peaks[self.phase]=dict(bytes=total,op=op,event=len(self.history),
                         tensors=sorted(self.live.values(),key=lambda v:-v['size']))
        return total

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        name = str(func)
        result = func(*args,**(kwargs or {}))
        total = self.track(name,(args,result))
        self.history.append(dict(op=name,phase=self.phase,live=total,
                                shapes=[list(t.shape) for t in tensors([result])]))
        if name in ('aten.bmm.default','aten.mm.default','aten.addmm.default'):
            batched = name=='aten.bmm.default'
            x,y = args[1:3] if name=='aten.addmm.default' else args[:2]
            assert x.size(-1)==y.size(-2)
            mac = result.numel()*x.size(-1)
            self.mats.append(dict(section=next(self.paths[self.phase,batched]),phase=self.phase,
                op=name,x=list(x.shape),y=list(y.shape),z=list(result.shape),flop=2*mac))
        if len(self.history)%16==0 or any(t.numel()>4_000_000 for t in tensors([result])):
            self.rss_max=max(self.rss_max,self.proc.memory_info().rss)
            self.memory_min=min(self.memory_min,psutil.virtual_memory().available)
            guard()
        return result


def inputs(data,indices,arm):
    x = [torch.tensor(data[f'{arm}_input{i}'],dtype=torch.long) for i in indices]
    y = [torch.tensor(data[f'{arm}{i}'],dtype=torch.long) for i in indices]
    batch = nn.utils.rnn.pad_sequence
    labels = batch(y,batch_first=True,padding_value=-100)
    return batch(x,batch_first=True,padding_value=ARMS[arm]),labels,labels!=-100


def experiment(out,data,name,indices,mode,arm):
    guard()
    x,y,active = inputs(data,indices,arm)
    v = ARMS[arm]
    specs = paid(*x.shape,v,mode)
    available = psutil.virtual_memory().available
    reserve = 4*specs['matrix_bytes']+512*1024**2+5*specs['logit_bytes']
    result = dict(name=name,indices=indices,arm=arm,mode=mode,specs=specs,active=int(active.sum()),
        available_before=available,reserve=reserve,executed=False)
    path = out/f'{name}-{mode}-{arm}.json'
    if available-reserve<4*GIB:
        save(path,result|dict(reason='4 GiB host guard'))
        print('not admitted',name,mode,arm,reserve,available)
        return result
    model = Denoiser(v)
    trunk = sha256(b''.join(t.detach().numpy().tobytes() for n,t in model.named_parameters()
                     if not n.startswith(('head.','embedding.')))).hexdigest()
    log = Ledger()
    resident = log.track('parameters',list(model.parameters()))
    start = log.track('batch',[x,y,active])
    assert resident==4*sum(t.numel() for t in model.parameters())
    rss_before = log.proc.memory_info().rss
    with log:
        z = model(x,active,mode)
        loss = F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=-100,reduction='sum')/active.sum()
        log.phase = 'backward'
        loss.backward()
    guard()
    assert torch.isfinite(loss) and torch.isfinite(z).all()
    assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
    assert not torch.count_nonzero(model.embedding.weight.grad[v])
    sections = ('qkv','project','expand','contract','qk','av','head')
    assert len(log.mats)==21
    for section in sections:
        ms = [m for m in log.mats if m['section']==section]
        assert len(ms)==3 and all(m['flop']*3==specs[section] for m in ms), (section,ms)
    assert sum(m['flop'] for m in log.mats)==specs['total']
    assert any(a['op']=='aten._softmax.default' and
               math.prod(a['shapes'][0])==specs['edges'] for a in log.history)
    result.update(executed=True,params_bytes=resident,initial_bytes=start,loss=float(loss.detach()),
        trunk_hash=trunk,outputs=digest(z.detach().numpy()),peaks=log.peaks,
        rss_start=rss_before,rss_sampled_max=log.rss_max,available_min=log.memory_min,
        ops=log.history,matmul=log.mats)
    save(path,result)
    print(name,mode,arm,'paid',specs['paid'],'flop',specs['total'],
          'peak',max(p['bytes'] for p in log.peaks.values()),flush=True)
    return result


def measure(out,names):
    data = data_for(out)
    for name,indices in batches(data):
        if name not in names:
            continue
        for mode in MODES:
            for arm in ARMS:
                gc.collect()
                experiment(out,data,name,indices,mode,arm)


def small(out):
    measure(out,{'fit0','dev40','frame32'})


def medium(out):
    measure(out,{'frame64'})


def large(out):
    measure(out,{'frame128'})


def remaining(out):
    names = {('fit' if k<40 else 'dev')+str(k) for k in range(50) if k not in (0,40)}
    measure(out,names)


def controls(out):
    data = data_for(out)
    stats = {}
    for arm,v in ARMS.items():
        guard()
        x,y,active = inputs(data,data['pairs'][40],arm)
        model = Denoiser(v)
        def test(xx,yy,aa,mode):
            model.zero_grad(set_to_none=True)
            z = model(xx,aa,mode)
            loss = F.cross_entropy(z.flatten(0,1),yy.flatten(),ignore_index=-100)
            loss.backward()
            assert all(torch.isfinite(t.grad).all() for t in model.parameters())
            return z.detach()[aa],loss.detach(),torch.cat([t.grad.flatten() for t in model.parameters()])
        # Both arms use the same test lengths. The second row ends before any tail window.
        xx,yy = x[:,:513].clone(),y[:,:513].clone()
        aa = torch.ones_like(xx,dtype=torch.bool)
        aa[1,147:] = False
        xx[~aa],yy[~aa]=v,-100
        changed = xx.masked_fill(~aa,17)
        for mode in MODES:
            a = test(xx,yy,aa,mode)
            b = test(changed,yy,aa,mode)
            assert all(torch.equal(r,s) for r,s in zip(a,b))
            stats[f'{arm}-{mode}-pad']=True
        # Full valid row and partly padded row together, window coincides with global.
        small = (xx[:,:W],yy[:,:W],aa[:,:W])
        first = test(*small,'global')
        second = test(*small,'window')
        assert all(torch.equal(r,s) for r,s in zip(first,second))
        stats[arm+'-one-window']=True
        # Alter a real key in the second window; only global may affect the first.
        perturbed = xx.clone()
        perturbed[0,W] = (perturbed[0,W]+1)%v
        with torch.no_grad():
            for mode in MODES:
                delta = float((model(perturbed,aa,mode)[0,:W]-model(xx,aa,mode)[0,:W]).abs().max())
                assert (delta>0)==(mode=='global')
                stats[f'{arm}-{mode}-different-window']=delta
    print(stats)
    save(out/'controls.json',stats)


def crossover(lengths,raw_n,goal):
    # Preserve the empirical second moment of paid lengths rather than squaring a mean.
    ratios = lengths.astype(np.float64)/raw_n
    numer = (12*D+1280)*ratios.mean(-1)-(1-goal)*(12*D+256)
    denom = 2*((1-goal)-np.square(ratios).mean(-1))
    return np.maximum(0,numer)/np.where(denom>0,denom,np.nan)


def crossing_stats(lengths,raw_n):
    out = {}
    rng = np.random.default_rng(131218)
    ids = rng.integers(len(lengths),size=(4096,len(lengths)))
    for goal in (0,.05):
        limit = float(crossover(lengths,raw_n,goal))
        draws = crossover(lengths[ids],raw_n,goal)
        # NaN denotes no finite crossing. Keep it above every finite length in quantiles.
        q = np.sort(np.where(np.isfinite(draws),draws,np.inf))[[102,3993]]
        out['parity' if goal==0 else 'five_pct']=dict(
            root=limit if np.isfinite(limit) else None,
            paired_95=[float(x) if np.isfinite(x) else None for x in q],
            no_root=int((~np.isfinite(draws)).sum()))
    return out


def report(out):
    data = data_for(out)
    assert read(out/'controls.json')['raw-one-window']
    with (out/'shapes.csv').open() as f:
        ledger = list(csv.DictReader(f))
    rows,rollup = [],[]
    trunks = set()
    for r in ledger:
        receipt = out/("{name}-{mode}-{arm}.json".format(**r))
        d = read(receipt)
        for k,v in d['specs'].items():
            assert int(r[k])==v
        assert int(r['active'])==d['active']
        executed = d['executed']
        assert executed==(r['name']!='frame128' or r['mode']=='window')
        mem = {}
        if executed:
            trunks.add(d['trunk_hash'])
            assert sum(op['flop'] for op in d['matmul'])==int(r['total'])
            for phase in ('forward','backward'):
                peak=d['peaks'][phase]
                assert peak['bytes']==sum(t['size'] for t in peak['tensors'])
                mem[phase]=peak['bytes']
            mem.update(op=d['peaks']['backward']['op'],params=d['params_bytes'],
                       rss_max=d['rss_sampled_max'],min_free=d['available_min'])
        else:
            mem=dict.fromkeys(('forward','backward','op','params','rss_max','min_free'),None)
        series = r['name'] if r['name'].startswith('frame') else ('fit' if r['name'].startswith('fit') else 'dev')
        rows.append(dict(series=series,**r,executed=executed,**mem,proof=sha(receipt)))
    assert len(trunks)==1
    write_rows(out/'measured.csv',rows)
    calc = {}
    for series in ('fit','dev','frame32','frame64','frame128'):
        window = {}
        for mode in MODES:
            family = [r for r in rows if r['series']==series and r['mode']==mode]
            groups = {}
            for arm in ARMS:
                entries = [r for r in family if r['arm']==arm]
                totals = {field:sum(int(r[field]) for r in entries) for field in
                         'paid active pad edges attn_pad qkv project expand contract qk av head total'.split()}
                measured = all(z['executed'] for z in entries)
                peak = max(max(z['forward'],z['backward']) for z in entries) if measured else None
                groups[arm] = dict(series=series,mode=mode,arm=arm,measured=measured,
                                     batches=len(entries),max_peak=peak,**totals)
                rollup.append(groups[arm])
            raw,bpe = groups.values()
            changes = dict(saving=1-bpe['total']/raw['total'],position_saving=1-bpe['paid']/raw['paid'],
                attn_saved=raw['qk']+raw['av']-bpe['qk']-bpe['av'],head_added=bpe['head']-raw['head'],
                linear_saved=sum(raw[f]-bpe[f] for f in ('qkv','project','expand','contract')))
            assert changes['attn_saved']+changes['linear_saved']-changes['head_added']==raw['total']-bpe['total']
            window[mode]=changes
            if mode=='global':
                lengths = np.array([int(r['L']) for r in family if r['arm']=='bpe'])
                n = int(family[0]['L'])
                changes.update(crossing=crossing_stats(lengths,n),
                    peak_pass=(bpe['max_peak']<=raw['max_peak'] if bpe['measured'] else None))
                if series in ('fit','dev'):
                    subset = [indices for name,indices in batches(data) if name.startswith(series)]
                    single = [paid(1,len(data[f'bpe{i}']),1280,'global')['total'] for pair in subset for i in pair]
                    changes['no_batch_padding'] = 1-sum(single)/raw['total']
                    work = np.array([int(r['total']) for r in family if r['arm']=='bpe'])
                    res = np.random.default_rng(131218).integers(len(work),size=(4096,len(work)))
                    changes['saving_ci']=np.quantile(1-work[res].sum(1)/raw['total'],[.025,.975]).tolist()
                    changes['passed_5pct']=int((work<=.95*raw['total']/len(work)).sum())
                    changes['peak_over_raw']=sum(max(r['forward'],r['backward'])>raw['max_peak']
                                                for r in family if r['arm']=='bpe')
        calc[series]=window
    write_rows(out/'rollup.csv',rollup)
    proposal=all(calc[s]['global']['saving']>=.05 and calc[s]['global']['peak_pass'] for s in ('fit','dev'))
    save(out/'report.json',dict(groups=calc,propose=proposal,executed=sum(r['executed'] for r in rows),
           matrices=sum(r['executed'] for r in rows)*21,shared_trunk=trunks.pop(),
           cpu_min_available=min(r['min_free'] for r in rows if r['executed'])))
    print(calc['dev'],proposal)


if __name__=='__main__':
    out,phase=setup()
    guard()
    {'prepare':prepare,'small':small,'medium':medium,'large':large,
     'remaining':remaining,'controls':controls,'report':report}[phase](out)
