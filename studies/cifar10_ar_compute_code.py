"""Matched-work original-byte and BPE-80 Transformer file coding on CIFAR-10."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil
import torch
from torch.nn import functional as F

import cifar10_bpe_conditional_code as wire
import cifar10_generation_controls as pixel
from cifar10_bpe_fit_exposure import table
from cifar10_fm_cost_ledger import CompleteBudget, batches, read, sha
from cifar10_generation_cache_check import step
from mnist_ar_bpe_study import DecoderBlock, WIDTH
from rust_bpe_bytes import decode_rows, pack_text


ROOT = Path('tmp/2026-12-10-cifar-ar-compute-code')
WORDS, SIZE, WINDOW = wire.FULL, pixel.SIZE, pixel.CHUNK
ARMS = ('raw','bpe')
SEEDS = (291203,291204)
BUDGET, TOTAL = 2**36, 2**20
BANDS, BLOCKS = 8,SIZE//WINDOW


class Stream:
    patch,arity = False,1

    def __init__(self,kind):
        self.codec = table(WORDS) if kind=='bpe' else None
        self.words = self.codec[1] if self.codec else wire.BYTE_WORDS
        self.widths = np.array(list(map(len,self.words)),dtype=np.int64)
        self.classes = len(self.words)

    def encode(self,raw):
        raw = raw.reshape(-1,WINDOW)
        if self.codec:
            tok,_,native,_ = self.codec
            model_ids = np.argsort(native)
            rows = [model_ids[entry.ids] for entry in tok.encode_batch(pack_text(raw,256),add_special_tokens=False)]
        else:
            rows = [v.astype(np.int64) for v in raw]
        np.testing.assert_array_equal(self.decode(rows),raw.ravel())
        return rows

    def decode(self,rows):
        raw = np.frombuffer(b''.join(self.words[w] for row in rows for w in row),dtype=np.uint8)
        assert len(rows)==BLOCKS and len(raw)==SIZE and all(self.widths[row].sum()==WINDOW for row in rows)
        if self.codec:
            right = decode_rows(self.codec[0],[self.codec[2][row] for row in rows],WINDOW,256)
            np.testing.assert_array_equal(raw,right.ravel())
        return raw

    def split(self,ids):
        ends = self.widths[ids].cumsum()
        boundaries = np.flatnonzero(ends%WINDOW==0)+1
        assert len(boundaries)==BLOCKS and ends[-1]==SIZE
        return np.split(ids,boundaries[:-1])


def sources():
    fit,dev,roles = pixel.image_roles()
    prior = read(WORDS.parent/'protocol.json')
    fitted = read(WORDS.parent/'report.json')
    assert prior['fit_identity']==fitted['fit_identity']==roles['fit'] and sha(WORDS)==fitted['fit80_sha256']
    assert not prior['formal_reference_loaded']
    old = read(pixel.RUN/'protocol.json')
    assert old['roles']['fit']==roles['fit'] and old['roles']['seen_diagnostic']==roles['seen_diagnostic']
    assert old['attention_block']==WINDOW and old['shared_width']==WIDTH
    assert prior['old_sha256']==pixel.vocab_source.DIRECT_SHA and sha(WORDS)!=pixel.vocab_source.DIRECT_SHA
    assert fit.shape==(80,SIZE) and dev.shape==(20,SIZE) and fit.dtype==dev.dtype==np.uint8
    return fit,dev,roles


def describe_groups(frames):
    lengths = np.array([len(seq) for frame in frames for seq in frame])
    padded = (lengths+BANDS-1)//BANDS*BANDS
    return [(int((padded==width).sum()),int(width)) for width in np.unique(padded)]


def work(groups,classes):
    sites = sum(n*width for n,width in groups)
    parts = {name:6*sites*factor for name,factor in (
        ('qkv',3*WIDTH**2),('attention_output',WIDTH**2),('ff',8*WIDTH**2),('head',WIDTH*classes))}
    parts['attention_dense'] = 12*WIDTH*sum(n*width**2 for n,width in groups)
    triangle = 12*WIDTH*sum(n*(width*(width+1)//2) for n,width in groups)
    return sites,parts,sum(parts.values()),sum(parts.values())-parts['attention_dense']+triangle


def schedule(seed,frames,classes):
    book = CompleteBudget(BUDGET)
    receipt = []
    for indices in batches(seed,len(frames)):
        subset = [frames[i] for i in indices]
        groups = describe_groups(subset)
        paid,breakdown,flop,triangle = work(groups,classes)
        if not book.fits_closer(flop):
            break
        book.commit(flop)
        receipt.append({'indices':indices,'groups':[list(x) for x in groups],'paid':paid,'active':sum(len(x) for f in subset for x in f),
                        'work':flop,'triangular_work':triangle,'parts':breakdown})
    assert len(receipt)==book.steps and abs(book.total-BUDGET)<=.05*BUDGET
    return receipt


def tensors(stream,frames):
    groups = {}
    for frame in frames:
        for j,ids in enumerate(frame):
            size = (len(ids)+BANDS-1)//BANDS*BANDS
            groups.setdefault(size,[]).append((j,ids))
    for width in sorted(groups):
        group = groups[width]
        x = np.full((len(group),width,1),stream.classes,dtype=np.int64)
        y = np.full((len(group),width),-100,dtype=np.int64)
        positions = np.zeros((len(group),width),dtype=np.int64)
        for i,(j,ids) in enumerate(group):
            m = len(ids)
            y[i,:m] = ids
            x[i,1:m,0] = ids[:-1]
            positions[i,:m] = j*WINDOW+np.r_[0,stream.widths[ids[:-1]].cumsum()]
        yield tuple(torch.from_numpy(a) for a in (x,positions,y)),group


def initialize(streams,seed):
    torch.manual_seed(seed)
    trunk = DecoderBlock().state_dict()
    models = {}
    for kind,stream in streams.items():
        torch.manual_seed(seed+1)
        models[kind] = pixel.AR(stream,trunk)
    raw,bpe = (models[k] for k in ARMS)
    with torch.no_grad():
        bpe.positions.weight.copy_(raw.positions.weight)
        bpe.embed.weight[:256].copy_(raw.embed.weight[:256])
        for a,b in zip(raw.head[-1].parameters(),bpe.head[-1].parameters(),strict=True):
            b[:256].copy_(a)
    return models


def train(out,streams,fit,plans):
    for seed in SEEDS:
        models = initialize(streams,seed)
        stop = min(len(plans[seed,arm]) for arm in ARMS)
        for arm in (ARMS if seed==SEEDS[0] else ARMS[::-1]):
            stream,model,plan = streams[arm],models[arm],plans[seed,arm]
            optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
            trace = []
            began = perf_counter()
            for i,p in enumerate(plan,1):
                optimizer.zero_grad(set_to_none=True)
                seen = [fit[arm][n] for n in p['indices']]
                shapes, active, losses = [],0,[]
                for (x,pos,y),_ in tensors(stream,seen):
                    z = model(x,pos).squeeze(2)
                    # Operation dimensions are taken from tensors consumed by the actual model.
                    assert z.shape==(*y.shape,stream.classes)
                    shapes.append(list(y.shape))
                    active += int((y>=0).sum())
                    loss = F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum')/p['active']
                    loss.backward()
                    losses.append(float(loss.detach()))
                assert shapes==p['groups'] and active==p['active'] and np.isfinite(losses).all()
                optimizer.step()
                trace.append(p|{'mean_loss':sum(losses)})
                if i==stop and i<len(plan):
                    torch.save(model.state_dict(),out/f'{seed}-{arm}-bridge.pt')
            clock = perf_counter()-began
            weights = out/f'{seed}-{arm}.pt'
            torch.save(model.state_dict(),weights)
            checkpoint = out/f'{seed}-{arm}-resume.pt'
            torch.save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),
                        'seed':seed,'arm':arm,'steps':len(trace),'flops':sum(r['work'] for r in trace)},checkpoint)
            save(out/f'{seed}-{arm}-training.json',{'arm':arm,'seed':seed,'elapsed_s':clock,'trace':trace,
                 'steps':len(trace),'work':sum(r['work'] for r in trace),'triangle_work':sum(r['triangular_work'] for r in trace),
                 'parts':{k:sum(r['parts'][k] for r in trace) for k in trace[0]['parts']},
                 'paid':sum(r['paid'] for r in trace),'effective':sum(r['active'] for r in trace),'images':2*len(trace),
                 'parameters':sum(p.numel() for p in model.parameters()),'head_parameters':sum(p.numel() for p in model.head.parameters()),
                 'weights_sha256':sha(weights),'resume_sha256':sha(checkpoint),'weights_bytes':weights.stat().st_size,
                 'bridge_steps':stop,'bridge_sha256':sha(out/f'{seed}-{arm}-bridge.pt') if stop<len(plan) else sha(weights)})
            print('trained',seed,arm,len(trace),'work',sum(r['work'] for r in trace),'seconds',round(clock,2),flush=True)


def save(path,obj):
    pixel.source.write_result(path,obj)


def masked_logprobs(z,remaining,widths):
    allowed = widths<=remaining
    assert allowed.any() and np.isfinite(z).all()
    masked = np.where(allowed,z,-np.inf)
    return masked-np.logaddexp.reduce(masked)


def integer_row(z,remaining,widths):
    allow = widths<=remaining
    p = np.exp(masked_logprobs(z,remaining,widths))
    counts = np.floor(p*(TOTAL-int(allow.sum()))).astype(np.int64)+allow
    counts[np.argmax(p)] += TOTAL-counts.sum()
    assert counts.sum()==TOTAL and np.all(counts[allow]>0) and not counts[~allow].any()
    return np.r_[0,counts.cumsum()]


class CausalCDF:
    """The old integer coder asks for one row after exposing the previous token."""

    def __init__(self,model,stream,teacher=None):
        self.model,self.stream = model,stream
        self.vocab,self.cdf = stream.classes,self
        self.teacher,self.max_diff = teacher,0.
        self.address,self.calls = 0,0
        self.cache,self.row = None,None
        self.integer_bits = 0.

    def advance(self,previous):
        assert 0<=previous<self.vocab
        count = self.row[previous+1]-self.row[previous]
        assert count>0
        self.integer_bits += float(np.log2(TOTAL/count))
        self.address += int(self.stream.widths[previous])

    def __getitem__(self,previous):
        if self.calls:
            self.advance(previous)
        else:
            assert previous==self.vocab
        remaining = WINDOW-self.address%WINDOW
        assert 0<=self.address<SIZE
        if remaining==WINDOW:
            self.cache = None
            previous = self.vocab
        z,self.cache = step(self.model,torch.tensor([previous]),self.address,self.cache)
        logits = z[0].numpy().astype(np.float64)
        if self.teacher is not None:
            self.max_diff = max(self.max_diff,float(abs(self.teacher[self.calls]-logits).max()))
        self.calls += 1
        self.row = integer_row(logits,remaining,self.stream.widths)
        return self.row

    def finish(self,last):
        self.advance(last)
        assert self.address==SIZE


@torch.inference_mode()
def score(model,stream,frame,validate=False):
    parts = [None]*BLOCKS
    bits = np.zeros(2)
    for (x,p,y),contexts in tensors(stream,[frame]):
        batch = model(x,p).squeeze(2)
        if validate:
            changed = x.clone(); corrupt_pos = p.clone()
            changed[:,4:] = (changed[:,4:]+17)%(stream.classes+1)
            corrupt_pos[:,4:] = (corrupt_pos[:,4:]+17)%(SIZE+1)
            torch.testing.assert_close(batch[:,:4],model(changed,corrupt_pos).squeeze(2)[:,:4],rtol=0,atol=0)
        for i,(j,ids) in enumerate(contexts):
            scores = batch[i,:len(ids)].numpy().astype(np.float64)
            remain = WINDOW-p[i,:len(ids)].numpy()%WINDOW
            assert (stream.widths[ids]<=remain).all()
            raw = scores[np.arange(len(ids)),ids]
            masked = np.where(stream.widths[None,:]<=remain[:,None],scores,-np.inf)
            bits -= np.array([(raw-np.logaddexp.reduce(masked,axis=1)).sum(),
                              (raw-np.logaddexp.reduce(scores,axis=1)).sum()])/np.log(2)
            parts[j] = scores
    return bits,np.concatenate(parts)


@torch.inference_mode()
def decode_file(path,model,stream):
    frame = path.read_bytes()
    size,crc = wire.FRAME.unpack_from(frame)
    if size<=0 or len(frame)!=size+wire.FRAME.size:
        raise ValueError('Corrupt frame length')
    dec = CausalCDF(model,stream)
    raw,ids = wire.arithmetic_decode(frame[wire.FRAME.size:],dec,stream.words,SIZE)
    dec.finish(ids[-1])
    if zlib.crc32(raw)!=crc:
        raise ValueError('Decoded raw RGB8 CRC mismatch')
    return frame,np.frombuffer(raw,dtype=np.uint8),np.asarray(ids,dtype=np.int64),dec.integer_bits


@torch.inference_mode()
def code(path,model,stream,frame,raw,teacher):
    ids = np.concatenate(frame)
    encode = CausalCDF(model,stream,teacher)
    payload,bits = wire.arithmetic_encode(ids,encode)
    encode.finish(ids[-1])
    path.write_bytes(wire.FRAME.pack(len(payload),zlib.crc32(raw))+payload)
    recovered,values,tokens,integer_bits = decode_file(path,model,stream)
    np.testing.assert_array_equal(tokens,ids)
    np.testing.assert_array_equal(values,raw)
    np.testing.assert_array_equal(stream.decode(stream.split(tokens)),raw)
    np.testing.assert_array_equal(pixel.vq.unscan(values),pixel.vq.unscan(raw))
    assert encode.integer_bits==integer_bits and encode.max_diff<3e-5
    assert abs(bits-integer_bits)<3
    repeat = CausalCDF(model,stream)
    if path.name.endswith('-00.bin'):
        assert wire.arithmetic_encode(tokens,repeat)==(recovered[wire.FRAME.size:],bits)
        repeat.finish(tokens[-1])
        assert repeat.integer_bits==integer_bits
    return {'tokens':len(tokens),'arithmetic_bits':bits,'integer_nll_bits':integer_bits,'payload_bytes':len(payload),
            'file_bytes':len(recovered),'dense_kv_max_abs_logit_difference':encode.max_diff,'file_sha256':sha(path)}


def tests():
    words = [b'a',b'b',b'ab']
    p = np.array([.3,.4,.3])
    exact = p[2]+p[0]*(p[1]/p[:2].sum())
    assert np.log(exact)>np.log(p[2]) and words[2]==words[0]+words[1]
    before = np.array([0.,-3.,100.]); row = integer_row(before,1,np.array([1,1,2]))
    assert row[-1]==row[-2]==TOTAL and np.all(np.diff(row)[:2]>0)
    return {'two_legal_paths_same_bytes':True,'canonical_nll_over_exact_pixel_nll':float(-np.log(p[2])+np.log(exact)),
            'illegal_overhang_has_zero_integer_mass':True}


def run(out):
    tick = perf_counter()
    data_fit,data_dev,roles = sources()
    streams = {arm:Stream(arm) for arm in ARMS}
    fit,dev = ({arm:[s.encode(x) for x in images] for arm,s in streams.items()} for images in (data_fit,data_dev))
    tok = streams['bpe'].codec[0]
    full = [len(x.ids) for x in tok.encode_batch(pack_text(np.concatenate([data_fit,data_dev]),256),add_special_tokens=False)]
    plans = {(seed,a):schedule(seed,fit[a],s.classes) for seed in SEEDS for a,s in streams.items()}
    for seed in SEEDS:
        first,second = (plans[seed,a] for a in ARMS)
        assert abs(sum(d['work'] for d in first)-sum(d['work'] for d in second))<=.05*BUDGET
        assert all(a['indices']==b['indices'] for a,b in zip(first,second))
    out.mkdir(exist_ok=False)
    save(out/'lock.json',{'fit':roles['fit'],'seen_diagnostic':roles['seen_diagnostic'],'word_sha256':sha(WORDS),
        'old_ar_protocol_sha256':sha(pixel.RUN/'protocol.json'),'protocol_sha256':sha(ROOT/'protocol.md'),'implementation_sha256':sha(Path(__file__)),
        'plans':{f'{s}-{a}':v for (s,a),v in plans.items()},'fit_instances_window_lengths':{a:[[len(w) for w in x] for x in rows] for a,rows in fit.items()},
        'dev_full_bpe_words':full[80:],'fit_full_bpe_words':full[:80],'budget':BUDGET,'classes':{a:s.classes for a,s in streams.items()},
        'precompute_s':perf_counter()-tick,'fixtures':tests(),'sealed_or_formal_read':False})
    train(out,streams,fit,plans)
    rows,failures = [],[]
    (out/'frames').mkdir()
    for seed in SEEDS:
        for arm in (ARMS if seed==SEEDS[0] else ARMS[::-1]):
            stream = streams[arm]
            report = read(out/f'{seed}-{arm}-training.json')
            weight = out/f'{seed}-{arm}.pt'
            alt = out/f'{seed}-{arm}-bridge.pt' if report['bridge_steps']<report['steps'] else weight
            assert sha(weight)==report['weights_sha256'] and sha(alt)==report['bridge_sha256']
            model = pixel.AR(stream,DecoderBlock().state_dict()).eval()
            model.load_state_dict(torch.load(weight,weights_only=True))
            bridge = pixel.AR(stream,DecoderBlock().state_dict()).eval()
            bridge.load_state_dict(torch.load(alt,weights_only=True))
            section = []
            for i,(raw,frame) in enumerate(zip(data_dev,dev[arm],strict=True)):
                bind = {'seed':seed,'arm':arm,'index':i,'identity':roles['seen_diagnostic'][i],'class':i//2}
                start = perf_counter()
                try:
                    bits,teacher = score(model,stream,frame,validate=i==0)
                    bridge_bits,_ = score(bridge,stream,frame)
                    path = out/'frames'/f'{seed}-{arm}-{i:02}.bin'
                    stats = code(path,model,stream,frame,raw,teacher)
                    assert abs(stats['integer_nll_bits']-bits[0])/SIZE<.01
                    section.append(bind|stats|{'legal_nll_bits':float(bits[0]),'unmasked_nll_bits':float(bits[1]),
                        'bridge_legal_bits':float(bridge_bits[0]),'paid_eval':sum(n*w for n,w in describe_groups([frame])),
                        'elapsed_s':perf_counter()-start,'failure':None})
                except (AssertionError,ValueError,IndexError) as err:
                    row = bind|{'failure':type(err).__name__+': '+str(err)}
                    failures.append(row); section.append(row)
                    print('failed',row,flush=True)
            rows.extend(section)
            save(out/f'{seed}-{arm}-files.json',section)
            print('encoded',seed,arm,sum(r['failure'] is None for r in section),'/',len(section),flush=True)
    save(out/'report.json',{'lock_sha256':sha(out/'lock.json'),'rows':rows,'failures':failures,
        'bpe_dictionary_bytes':WORDS.stat().st_size,'frame_header_bytes':wire.FRAME.size,'elapsed_s':perf_counter()-tick})
    assert len(rows)==80 and not failures


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
