"""MED row-raster literals, fitted BPE and bounded lossless backward references."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import islice
from pathlib import Path
from struct import Struct
from time import perf_counter, process_time
import zlib

import numpy as np
import psutil
import torch

import cifar10_fm_lifting as old
import cifar10_med_residual_codec as med
import cifar10_mosaic_entropy as wire
from cifar10_bpe80_prefix_cost import account
from cifar10_bpe_fit_exposure import table
from cifar10_lossless_vq_bpe import fit_vocab
from rust_bpe_bytes import pack_text


ROOT = Path('tmp/2026-12-11-cifar-med-backref')
SOURCE = old.lifting.SOURCE
read, save = old.read, old.save
ARMS = ('med','bpe','ref')
ROW,WIDTH,VOCAB = 96,3072,512
BOS = 256
SEED,BOOT = 291203,291211961
LITERALS = tuple(bytes([x]) for x in range(256))
DUMMY = LITERALS*2
SID = Struct('<4sBII')
FRAME = Struct('<4sBHHIII32sI')
PAIR = Struct('<HB')
DISTS = np.array([d for d in range(1,2*ROW) for _ in range(2,min(16,d)+1)])
LENS = np.array([n for d in range(1,2*ROW) for n in range(2,min(16,d)+1)])
LOC = np.arange(WIDTH)


def digest(x):
    return sha256(x).hexdigest()


def copy_legal(p,d,n):
    return (2<=n<=16 and n<=d<2*ROW and p>=d and p+n<=WIDTH
            and (p-d)//ROW>=p//ROW-1
            and (p-d)%ROW+n<=ROW and p%ROW+n<=ROW)


def matches(values):
    result = np.zeros((2*ROW,WIDTH),dtype=np.uint8)
    for d in range(2,2*ROW):
        p = LOC[d:]
        source = p-d
        equal = values[p]==values[source]
        next_bad = np.minimum.accumulate(np.where(equal,WIDTH,p)[::-1])[::-1]
        cap = np.minimum(np.minimum(ROW-source%ROW,ROW-p%ROW),min(d,16))
        cap[source//ROW<p//ROW-1] = 0
        result[d,d:] = np.minimum(cap,next_bad-p)
    return result


def lengths_route(values,pairs,match):
    length = pairs[:,1]
    available = (match[pairs[:,0]]>=length[:,None]).T
    order = np.lexsort((np.arange(len(length)),-length))
    best = np.zeros(WIDTH+1,dtype=np.int32)
    decisions = values.astype(np.uint16)
    for p in range(WIDTH-1,-1,-1):
        valid = order[available[p,order]]
        if valid.size:
            costs = best[p+length[valid]]
            k = int(np.argmin(costs))
            if costs[k]<=best[p+1]:
                decisions[p]=256+valid[k]
                best[p]=1+costs[k]
                continue
        best[p]=1+best[p+1]
    result = []
    p=0
    while p<WIDTH:
        token = int(decisions[p])
        result.append(token)
        p += 1 if token<256 else int(length[token-256])
    assert p==WIDTH and len(result)==best[0]
    return np.asarray(result,dtype=np.uint16)


def oracle(match):
    hi = match.max(0)
    best = np.zeros(WIDTH+1,dtype=np.int32)
    for p in range(WIDTH-1,-1,-1):
        best[p] = 1 + min(best[p+1:p+max(1,int(hi[p]))+1])
    return int(best[0])


def bpe_oracle(values,words):
    groups = {}
    for word in words[256:]:
        groups.setdefault(word[:2],[]).append(word)
    best = np.zeros(WIDTH+1,dtype=np.int32)
    data = values.tobytes()
    for p in range(WIDTH-1,-1,-1):
        stop = (p//ROW+1)*ROW
        choices = groups.get(data[p:min(stop,p+2)],())
        best[p] = 1+min(best[p+1],min((best[p+len(w)] for w in choices if data.startswith(w,p,stop)),default=WIDTH))
    return int(best[0])


def bpe_encode(assets,images):
    tok,_,native,_ = assets
    remap=np.argsort(native)
    tokens=tok.encode_batch(pack_text(images.reshape(-1,ROW),256),add_special_tokens=False)
    return [np.concatenate([remap[t.ids] for t in tokens[i:i+32]]).astype(np.uint16)
            for i in range(0,len(tokens),32)]


class Grammar:
    def __init__(self,arm,words=None,pairs=None):
        self.arm = arm
        self.words = LITERALS if words is None else words
        self.pairs = pairs
        self.widths = np.array([len(w) for w in self.words] if pairs is None else [1]*256+pairs[:,1].tolist())
        self.vocab = len(self.widths)
        p = LOC[:,None]
        safe = self.widths[None,:]<=ROW-p%ROW
        if pairs is not None:
            d,n = pairs.T
            src = p-d
            safe[:,256:] &= ((src>=0)&(src//ROW>=p//ROW-1)&(src%ROW+n<=ROW)&(n<=d))
        self.safe = safe

    def append(self,pixels,token):
        p = len(pixels)
        v = int(token)
        if not 0<=v<self.vocab or p>=WIDTH or not self.safe[p,v]:
            raise ValueError(f'Illegal {self.arm} token {v} at {p}')
        if self.pairs is not None and v>=256:
            d,n = map(int,self.pairs[v-256])
            pixels.extend(pixels[p-d:p-d+n])
        else:
            pixels.extend(self.words[v])

    def decode(self,tokens):
        buf = bytearray()
        for v in tokens:
            self.append(buf,v)
        if len(buf)!=WIDTH:
            raise ValueError('Incomplete raster image')
        return bytes(buf)

    def reach(self):
        state = [0]*(WIDTH+1)
        state[WIDTH] = 1
        lengths = [np.unique(self.widths[row]).tolist() for row in self.safe]
        for p in range(WIDTH-1,-1,-1):
            edges = 0
            for n in lengths[p]:
                edges |= state[p+n]
            state[p] = edges<<1
        return state


class Causal:
    """Use previous decoded residual byte, independently reset CDF context each row."""
    def __init__(self,grammar,freq):
        self.grammar,self.freq = grammar,freq
        self.cdf,self.vocab = self,grammar.vocab
        self.prefix = bytearray()
        self.cur = np.zeros(self.vocab+1,dtype=np.int64)
        self.record = []

    def __getitem__(self,previous):
        if self.record:
            self.grammar.append(self.prefix,previous)
        elif previous!=self.vocab:
            raise ValueError('Expected BOS symbol')
        p = len(self.prefix)
        context = self.prefix[-1] if p%ROW else BOS
        np.cumsum(self.freq[context]*self.grammar.safe[p],out=self.cur[1:])
        self.record.append((p,context))
        return self.cur

    def finish(self,tokens):
        if len(tokens)!=len(self.record):
            raise ValueError('Different token count and prefix visits')
        self.grammar.append(self.prefix,tokens[-1])
        if len(self.prefix)!=WIDTH:
            raise ValueError('Frame token count ends before fixed geometry')
        return bytes(self.prefix)


def probability(grammar,tokens):
    counts = np.zeros((257,grammar.vocab),dtype=np.int64)
    for row in tokens:
        buf = bytearray()
        for x in row:
            ctx = buf[-1] if len(buf)%ROW else BOS
            counts[ctx,x] += 1
            grammar.append(buf,x)
        assert len(buf)==WIDTH
    marg = med.Static512.fit(counts.sum(0)).freq.astype(np.int64)
    return np.stack([med.Static512.fit(row*65536+32*marg-1).freq if row.any() else marg
                     for row in counts]).astype('<u2')


def side_packet(grammar,freq,definition):
    block = zlib.compress(freq.astype('<u2').tobytes(),9)
    return SID.pack(b'BRM1',ARMS.index(grammar.arm),len(block),len(definition))+block+definition


def open_side(side):
    magic,tag,f,d = SID.unpack_from(side)
    if magic!=b'BRM1' or tag>=len(ARMS) or len(side)!=SID.size+f+d or not f:
        raise ValueError('Invalid side packet')
    a = ARMS[tag]
    definition = side[SID.size+f:]
    if a=='bpe':
        words,_ = wire.ac.read_dictionary(definition)
        if len(words)!=512:
            raise ValueError('Missing frozen BPE width')
        g = Grammar(a,words=words)
    elif a=='ref':
        if len(definition)!=256*PAIR.size:
            raise ValueError('Missing fixed reference table')
        values = list(PAIR.iter_unpack(definition))
        if len(set(values))!=256 or any(not 2<=n<=min(d,16) or d>=2*ROW for d,n in values):
            raise ValueError('Invalid fixed reference table')
        g = Grammar(a,pairs=np.asarray(values))
    else:
        if definition:
            raise ValueError('Unexpected MED dictionary')
        g = Grammar(a)
    freq = np.frombuffer(zlib.decompress(side[SID.size:SID.size+f]),dtype='<u2').reshape(257,g.vocab)
    if (freq==0).any() or np.any(freq.sum(axis=1)!=65536):
        raise ValueError('Invalid integer frequency model')
    return g,freq


def recover(residue):
    return med.restore(np.frombuffer(residue,dtype=np.uint8).reshape(32,32,3),'med')


def decode_frame(path,external):
    data = path.read_bytes()
    if len(data)<FRAME.size:
        raise ValueError('Missing fixed image header')
    m,a,h,w,n,bits,s,digest_key,crc = FRAME.unpack_from(data)
    body = data[FRAME.size+s:]
    side = data[FRAME.size:FRAME.size+s] if s else external
    if (m!=b'BRF1' or a>=3 or (h,w)!=(32,32) or not 1<=n<=WIDTH or not bits
            or len(body)!=(bits+7)//8 or not side or sha256(side).digest()!=digest_key
            or ((-bits)%8 and body[-1]&((1<<((-bits)%8))-1))):
        raise ValueError('Bad geometry, stream length, padding, or side binding')
    grammar,freq = open_side(side)
    if grammar.arm!=ARMS[a]:
        raise ValueError('Wrong arm in frame')
    model = Causal(grammar,freq)
    _,ids = wire.ac.arithmetic_decode(body,model,DUMMY,n)
    rgb = recover(model.finish(ids))
    if zlib.crc32(rgb.tobytes())!=crc:
        raise ValueError('RGB checksum mismatch')
    return rgb,np.asarray(ids,dtype=np.uint16),model.record


def write_frame(folder,index,grammar,freq,side,tokens,rgb):
    model = Causal(grammar,freq)
    payload,bits = wire.ac.arithmetic_encode(tokens,model)
    expected = med.residual(rgb,'med').tobytes()
    assert model.finish(tokens)==expected
    spatial,contexts = np.asarray(model.record,dtype=np.int64).T
    widths = grammar.widths[tokens]
    np.testing.assert_array_equal(np.r_[0,np.cumsum(widths)[:-1]],spatial)
    mass = freq[contexts,tokens]
    totals = (freq[contexts]*grammar.safe[spatial]).sum(axis=-1)
    nll = float(np.log2(totals/mass).sum())
    sizes = {}
    for label,embed in (('shared',b''),('standalone',side)):
        path = folder/f'{index:02d}-{grammar.arm}.{label}'
        with path.open('xb') as f:
            f.write(FRAME.pack(b'BRF1',ARMS.index(grammar.arm),32,32,len(tokens),bits,len(embed),
                             sha256(side).digest(),zlib.crc32(rgb.tobytes())))
            f.write(embed)
            f.write(payload)
        image,ids,clock = decode_frame(path,None if embed else side)
        np.testing.assert_array_equal(rgb,image)
        np.testing.assert_array_equal(tokens,ids)
        assert clock==model.record
        sizes[label] = {'bytes':path.stat().st_size,'sha256':old.sha(path)}
    return {'rgb_sha256':old.lifting.hash_array(rgb),'tokens':len(tokens),'nll_bits':nll,
            'payload_bytes':len(payload),'arith_bits':bits,'files':sizes}


def split(role):
    with np.load(SOURCE/'inputs.npz',allow_pickle=False) as data:
        if role=='fit':
            return np.stack([old.lifting.decode_layout(x,'raw') for x in data['raw_fit']])
        return data['reference']


def raster(images):
    return np.stack([med.residual(x,'med').reshape(WIDTH) for x in images])


def lock_fit(out):
    old.memory()
    authority = read(SOURCE/'protocol.json')
    assert not authority['formal_data_read'] and len(set(authority['fit']+authority['reference']))==100
    fit = split('fit')
    assert list(map(old.lifting.hash_array,fit))==authority['fit']
    pixels = raster(fit)
    out.mkdir(exist_ok=False)
    (out/'side').mkdir()
    tick,cpu=perf_counter(),process_time()
    fit_vocab(pixels.reshape(-1,ROW),out/'bpe512.json',budget=256)
    assets=table(out/'bpe512.json')
    assert len(assets[1])==512 and len(assets[3])==256 and max(map(len,assets[1]))<=ROW
    bpe=bpe_encode(assets,pixels)
    bpe_time=[perf_counter()-tick,process_time()-cpu]
    tick,cpu=perf_counter(),process_time()
    all_match=[matches(src) for src in pixels]
    counts=np.zeros(len(LENS),dtype=np.int64)
    for m in all_match:
        counts += (m[DISTS]>=LENS[:,None]).sum(axis=1)
    order=np.lexsort((-LENS,DISTS,-counts*(LENS-1)))[:256]
    pairs=np.stack((DISTS[order],LENS[order]),axis=-1)
    refs=[lengths_route(src,pairs,m) for src,m in zip(pixels,all_match,strict=True)]
    global_oracle=[oracle(m) for m in all_match]
    ref_time=[perf_counter()-tick,process_time()-cpu]
    med_rows=[row.astype(np.uint16) for row in pixels]
    grammars={'med':Grammar('med'),'bpe':Grammar('bpe',words=assets[1]),'ref':Grammar('ref',pairs=pairs)}
    streams={'med':med_rows,'bpe':bpe,'ref':refs}
    defn={'med':b'','bpe':wire.ac.dictionary(assets[3],assets[1]),
          'ref':b''.join(PAIR.pack(*map(int,row)) for row in pairs)}
    tables,files = {},{}
    for arm in ARMS:
        g=grammars[arm]
        for img,row,raw in zip(fit,streams[arm],pixels,strict=True):
            data=g.decode(row)
            assert data==raw.tobytes()
            np.testing.assert_array_equal(recover(data),img)
        clock=perf_counter()
        freq=probability(g,streams[arm])
        packet=side_packet(g,freq,defn[arm])
        p=out/'side'/f'{arm}.bin'
        p.write_bytes(packet)
        reopened,rates=open_side(p.read_bytes())
        np.testing.assert_array_equal(rates,freq)
        np.testing.assert_array_equal(reopened.safe,g.safe)
        tables[arm]={'sha256':old.sha(p),'bytes':len(packet),'definition_bytes':len(defn[arm]),
                     'probability_fit_and_store_s':perf_counter()-clock,'cdf_counts_raw_bytes':freq.nbytes}
        files[f'{arm}_ids']=np.concatenate(streams[arm])
        files[f'{arm}_lengths']=np.array([len(row) for row in streams[arm]],dtype=np.int32)
    p=out/'fit-streams.npz'
    np.savez_compressed(p,**files)
    sources=[Path(__file__),ROOT/'protocol.md',Path(med.__file__),Path(wire.ac.__file__),SOURCE/'protocol.json',out/'bpe512.json']
    save(out/'fit-lock.json',{'fit':authority['fit'],'reference':authority['reference'],
        'source':str(SOURCE/'inputs.npz'),'source_sha256':authority['sources'][str(SOURCE/'inputs.npz')],
        'files':{str(p):old.sha(p) for p in sources},'bpe_fit_encode_wall_cpu_s':bpe_time,
        'ref_fit_encode_wall_cpu_s':ref_time,'bpe_rules':256,'pairs':pairs.tolist(),
        'pair_counts':counts[order].tolist(),'oracle_fit_tokens':global_oracle,
        'side':tables,'streams_sha256':old.sha(p),'dev_pixels_read':False,'formal_or_sealed_read':False})
    print('fit frozen', {a:sum(map(len,x)) for a,x in streams.items()}, 'pairs_with_support',int((counts[order]>0).sum()),flush=True)


def fixed_generation(g,freq,fit_lengths):
    reachable=g.reach()
    env = np.random.default_rng(291211971).integers(80,size=8)
    result,arrays=[],{}
    for i,index in enumerate(env):
        n=int(fit_lengths[index])
        assert (reachable[0]>>n)&1
        rng=np.random.default_rng(291211975+i)
        free=[]
        buf=bytearray()
        failure=None
        for k in range(n):
            col=buf[-1] if len(buf)%ROW else BOS
            cdf=np.cumsum(freq[col],dtype=np.int64)
            x=int(np.searchsorted(cdf,rng.integers(cdf[-1]),side='right'))
            free.append(x)
            try:
                g.append(buf,x)
            except ValueError:
                failure='illegal_prefix'
                break
        if failure is None and len(buf)!=WIDTH:
            failure='wrong_total_length'
        rng=np.random.default_rng(291211975+i)
        tokens=np.empty(n,dtype=np.uint16)
        buf=bytearray()
        tick,cpu=perf_counter(),process_time()
        changed=0
        zero_support=0
        for j in range(n):
            p=len(buf)
            ctx=buf[-1] if p%ROW else BOS
            local=g.safe[p]
            candidates=np.flatnonzero(local)
            legal_lengths=np.unique(g.widths[candidates])
            tail_allowed=np.zeros(ROW+1,dtype=bool)
            for k in legal_lengths:
                tail_allowed[k]=bool((reachable[p+k]>>(n-j-1))&1)
            eligible=local&tail_allowed[g.widths]
            cdf=np.cumsum(freq[ctx]*eligible,dtype=np.int64)
            if cdf[-1]<=0:
                zero_support+=1
                raise ValueError('No legal completion at sampled prefix')
            x=int(np.searchsorted(cdf,rng.integers(cdf[-1]),side='right'))
            changed+=g.vocab-int(eligible.sum())
            tokens[j]=x
            g.append(buf,x)
        time=perf_counter()-tick,process_time()-cpu
        assert len(buf)==WIDTH and g.decode(tokens)==bytes(buf)
        decode_tick=perf_counter()
        rgb=recover(bytes(buf))
        np.testing.assert_array_equal(med.residual(rgb,'med').reshape(-1),np.frombuffer(buf,dtype=np.uint8))
        elapsed=perf_counter()-decode_tick
        arrays[f'ids_{i:02d}']=tokens
        arrays[f'rgb_{i:02d}']=rgb
        result.append({'fit_length_index':int(index),'tokens':n,'free_failure':failure,
                       'free_prefix_tokens':len(free),'masked_candidate_visits':changed,'zero_support':zero_support,
                       'constraint_wall_cpu_s':time,'decode_plus_verify_wall_s':elapsed})
    return result,arrays,[int(x.bit_count()) for x in reachable[:2]]


def malformed(out,grammar):
    tests = [(0,2,2,False),(4,2,2,True),(4,1,2,False),(16,16,16,True),
             (95,4,2,False),(100,5,3,False),(96,6,3,True),(192,97,2,False),(3071,4,2,False)]
    assert [copy_legal(p,d,n) for p,d,n,_ in tests]==[v for _,_,_,v in tests]
    ref=grammar['ref']
    rejects=0
    for tokens in (np.array([256]),np.zeros(WIDTH-1,dtype=np.uint16),np.zeros(WIDTH+1,dtype=np.uint16),
                   np.array([512]),np.array([-1])):
        try:
            ref.decode(tokens)
        except ValueError:
            rejects+=1
        else:
            raise AssertionError('Malformed prefix accepted')
    p=out/'frames/00-ref.shared'
    bad=out/'negative'
    bad.mkdir()
    for label,data in (('truncated',p.read_bytes()[:-1]),('trailing',p.read_bytes()+b'\0')):
        file=bad/label
        file.write_bytes(data)
        try:
            decode_frame(file,(out/'side/ref.bin').read_bytes())
        except ValueError:
            rejects+=1
        else:
            raise AssertionError('Malformed arithmetic frame accepted')
    return {'grammar_boundary_cases':tests,'bad_streams_and_frames_rejected':rejects}


def eval_dev(out):
    old.memory()
    lock=read(out/'fit-lock.json')
    assert not lock['dev_pixels_read'] and not lock['formal_or_sealed_read']
    assert all(old.sha(Path(k))==h for k,h in lock['files'].items())
    assert old.sha(Path(lock['source']))==lock['source_sha256'] and old.sha(out/'fit-streams.npz')==lock['streams_sha256']
    dev=split('dev')
    assert list(map(old.lifting.hash_array,dev))==lock['reference']
    raws=raster(dev)
    grammars,freq,side={},{},{}
    for arm in ARMS:
        p=out/'side'/f'{arm}.bin'
        assert old.sha(p)==lock['side'][arm]['sha256']
        side[arm]=p.read_bytes()
        grammars[arm],freq[arm]=open_side(side[arm])
    asset=table(out/'bpe512.json')
    bpe=bpe_encode(asset,raws)
    matching=[matches(src) for src in raws]
    references=[lengths_route(src,grammars['ref'].pairs,m) for src,m in zip(raws,matching,strict=True)]
    streams={'med':[row.astype(np.uint16) for row in raws],'bpe':bpe,'ref':references}
    global_oracle=[oracle(m) for m in matching]
    bpe_shortest=[bpe_oracle(raw,asset[1]) for raw in raws]
    disk=out/'frames'
    disk.mkdir()
    records = {}
    for arm in ARMS:
        records[arm]=[write_frame(disk,i,grammars[arm],freq[arm],side[arm],tokens,img)
                      for i,(tokens,img) in enumerate(zip(streams[arm],dev,strict=True))]
        print(arm,'40 actual dev frames',flush=True)
    save(out/'dev-rows.json',records)
    tests=malformed(out,grammars)
    summary={}
    fresh={}
    scales={}
    paid={}
    noise={}
    fit_assets=np.load(out/'fit-streams.npz',allow_pickle=False)
    schedule=list(islice(old.base.batches(SEED,80),243))
    dev_schedule=list(islice(old.base.batches(SEED,20),10))
    for arm in ARMS:
        fit_lengths=fit_assets[f'{arm}_lengths']
        train=np.split(fit_assets[f'{arm}_ids'],np.cumsum(fit_lengths)[:-1])
        scales[arm]=account(train,0 if arm=='med' else 256)
        assert scales[arm]['probe']['head_shape'][1]==grammars[arm].vocab
        lengths=np.array([len(row) for row in streams[arm]])
        paid[arm]=np.array([2*max(lengths[a],lengths[b]) for a,b in dev_schedule])
        r=records[arm]
        sf=sum(x['files']['shared']['bytes'] for x in r)
        summary[arm]={'dev_active':int(lengths.sum()),'dev_paid':int(paid[arm].sum()),
            'dev_nll_bpb':sum(x['nll_bits'] for x in r)/(20*WIDTH),
            'dev_payload_bytes':sum(x['payload_bytes'] for x in r),'dev_frames_bytes':sf,
            'dev_shared_side_once':sf+len(side[arm]),'dev_standalone':sum(x['files']['standalone']['bytes'] for x in r),
            'lengths':lengths.tolist()}
        output,arrays,reach_heads=fixed_generation(grammars[arm],freq[arm],fit_lengths)
        fresh[arm]={'rows':output,'reachable_cardinality_first_two_offsets':reach_heads}
        p=out/f'generated-{arm}.npz'
        np.savez_compressed(p,**arrays)
        fresh[arm]['sha256']=old.sha(p)
        noise[arm]={}
        for j,t in enumerate((0.,.5,.9375)):
            errors=[]
            for i,row in enumerate(streams[arm]):
                rng=torch.Generator().manual_seed(291211988+1000*j+i)
                state=old.flow.pilot.transition(torch.as_tensor(row,dtype=torch.long).view(1,-1),
                           torch.tensor([t]),grammars[arm].vocab,rng)[0].numpy()
                try:
                    grammars[arm].decode(state)
                except ValueError as exc:
                    errors.append(str(exc))
                else:
                    errors.append(None)
            noise[arm][str(t)]={'attempted':20,'rejected':sum(item is not None for item in errors),'errors':errors}
    fit_assets.close()
    rng=np.random.default_rng(BOOT)
    boot=rng.integers(10,size=(1999,10))
    sampled=1-paid['ref'][boot].sum(1)/paid['bpe'][boot].sum(1)
    point=1-paid['ref'].sum()/paid['bpe'].sum()
    lo,hi=np.quantile(sampled,[.025,.975])
    gain=1-scales['ref']['conv_flop']/scales['med']['conv_flop']
    gate={'b2_paid':bool(point>=.05 and 2*point-hi>0),'natural_med_conv':bool(gain>=.05),
          'shared_integer_frames':summary['ref']['dev_shared_side_once']<=.99*summary['bpe']['dev_shared_side_once']
              and summary['ref']['dev_nll_bpb']<summary['bpe']['dev_nll_bpb'],
          'legal_and_lossless':True}
    save(out/'report.json',{'decision':'candidate' if all(gate.values()) else 'hold','gate':gate,'totals':summary,
         'training_account':scales,'dev_pairs':dev_schedule,'dev_backref_saving_fraction':float(point),
         'dev_backref_saving_basic_95':[float(2*point-hi),float(2*point-lo)],'natural_med_conv_saving':gain,
         'bpe_same_table_exact_min_dev':bpe_shortest,'bpe_same_table_exact_min_fit_not_used':True,
         'geometry_all_pairs_min_dev':global_oracle,'geometry_all_pairs_min_fit':lock['oracle_fit_tokens'],
         'oracle_dev_paid':sum(2*max(global_oracle[a],global_oracle[b]) for a,b in dev_schedule),
         'oracle_fit_paid':sum(2*max(lock['oracle_fit_tokens'][a],lock['oracle_fit_tokens'][b]) for a,b in schedule),
         'generated':fresh,'native_noised_states_validate':noise,'negative_tests':tests,
         'formal_or_sealed_read':False,'fit_lock_sha256':old.sha(out/'fit-lock.json')})
    print(gate, 'B2 saving vs BPE',point,'FLOP saving vs MED',gain,flush=True)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('fit','eval'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    {'fit':lock_fit,'eval':eval_dev}[args.phase](args.out)
