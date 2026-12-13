"""Adapt frozen physical-context CDFs after each resolved integer symbol."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from struct import Struct
from time import perf_counter
from types import SimpleNamespace
import zlib

import numpy as np
import psutil

import cifar10_mosaic_physical_context as context


ROOT = Path('tmp/2026-12-11-cifar-causal-entropy')
DEV = Path('tmp/2026-12-11-cifar-dev512-entropy/run-r01')
FOLDS = Path('tmp/2026-12-11-cifar-entropy-exposure/run-r01')
WORDS = context.mosaic.FIT80
ARMS = context.ARMS
AC, WIRE, MOSAIC = context.ac, context.zero, context.mosaic
read, save, sha = context.read, context.save, context.sha
STATIC, RESET, CARRY = range(3)
MODES = ('static','reset','carry')
HEADER, OFFSET, TAG = Struct('<4sBBH32s'), Struct('<I'), Struct('<H')
RECORD = WIRE.RECORD
PIXELS = 32*32*3
TOTAL_LIMIT = 2**40
INDEXES = (19,0,7,2)
DRAW_SEED, DRAWS = 291211094, 1999
BIT_SCALE = 8/PIXELS


class UpdateRows:
    """Expose old intervals until the preceding symbol is known to the codec."""
    def __init__(self, base, vocab, step, *, record_trace=False):
        self.base, self.vocab, self.step = base, vocab, step
        self.changed = {}
        self.pending = None
        self.updates = self.cdf_points = self.rescales = 0
        self.trace = [] if record_trace else None

    def commit(self, symbol):
        if self.pending is None or not 0<=symbol<self.vocab:
            raise ValueError('Only a resolved symbol in a started interval can update')
        context_id = self.pending
        row = self.changed.get(context_id)
        if row is None:
            row = self.base.array[context_id,:self.vocab+1].copy()
            self.changed[context_id] = row
        row[symbol+1:] += self.step
        self.updates += 1
        self.cdf_points += self.vocab-symbol
        if int(row[-1]) >= TOTAL_LIMIT:
            weights = (np.diff(row)+1)//2
            np.cumsum(weights,out=row[1:])
            self.cdf_points += len(weights)
            self.rescales += 1
            assert 0<int(row[-1])<TOTAL_LIMIT
        self.pending = None

    def __getitem__(self, previous_symbol):
        if self.pending is not None:
            self.commit(previous_symbol)
        elif previous_symbol!=self.vocab:
            raise ValueError('The first query of a block must be BOS')
        self.pending = int(self.base.history[previous_symbol])
        row = self.changed.get(self.pending)
        if row is None:
            row = self.base.array[self.pending,:self.vocab+1]
        if self.trace is not None:
            self.trace.append((self.pending,sha256(row.tobytes()).hexdigest()))
        return row

    def totals(self):
        return {'symbol_updates':self.updates,'cdf_points_written':self.cdf_points,'rescale_events':self.rescales,
                'copied_rows':len(self.changed),'copied_row_bytes':sum(row.nbytes for row in self.changed.values())}

    def digest(self):
        h = sha256()
        for context_id,row in sorted(self.changed.items()):
            h.update(TAG.pack(context_id))
            h.update(row.astype('<i8',copy=False).tobytes())
        return h.hexdigest()


def adaptive(seed,*,trace=False):
    return SimpleNamespace(vocab=seed.vocab,cdf=UpdateRows(seed.cdf,seed.vocab,seed.increment,record_trace=trace))


def make_seed(packet,arm):
    model,words,cost = context.open_conditional(packet,arm)
    increment = int(model.marginal.sum())+model.vocab
    assert model.rows[:,model.vocab].max()<TOTAL_LIMIT and increment>0
    model.rows.flags.writeable=False
    seed = SimpleNamespace(vocab=model.vocab,cdf=model.cdf,increment=increment)
    return seed,words,cost


def encode_block(symbols,model,mode):
    payload,bits=AC.arithmetic_encode(symbols,model)
    if mode!=STATIC:
        model.cdf.commit(int(symbols[-1]))
    return payload,bits


def crc32(pixels,i):
    return zlib.crc32(pixels,zlib.crc32(TAG.pack(i)))


def write_packet(path,arm,mode,records,seed,side):
    offsets, frames = [],[]
    n=len(records)
    started=perf_counter()
    carried=adaptive(seed) if mode==CARRY else None
    with path.open('xb') as f:
        f.write(HEADER.pack(b'MCA1',mode,ARMS.index(arm),n,sha256(side).digest()))
        f.write(bytes(n*OFFSET.size))
        for i,(_,_,raw,symbols) in enumerate(records):
            model=seed if mode==STATIC else (carried if mode==CARRY else adaptive(seed))
            payload,bits=encode_block(symbols,model,mode)
            offsets.append(f.tell())
            f.write(RECORD.pack(len(payload),bits,crc32(raw,i)))
            f.write(payload)
            update=None if mode==STATIC else model.cdf.totals()
            frames.append({'i':i,'payload_bytes':len(payload),'bits':bits,'active_symbols':len(symbols),
                           'offset':offsets[-1],'updates':update,
                           'end_state_sha':None if mode==STATIC else model.cdf.digest()})
        f.seek(HEADER.size)
        for offset in offsets:
            f.write(OFFSET.pack(offset))
    overhead = HEADER.size+n*(OFFSET.size+RECORD.size)
    assert path.stat().st_size==overhead+sum(x['payload_bytes'] for x in frames)
    return {'frames':frames,'container_bytes':path.stat().st_size,'container_sha256':sha(path),
            'overhead_bytes':overhead,'elapsed_encode_s':perf_counter()-started}


class Packet:
    def __init__(self, handle, seed, words, side):
        self.handle,self.seed,self.words = handle,seed,words
        magic,self.mode,arm,self.n,digest = HEADER.unpack(WIRE.read_exact(handle,HEADER.size))
        if magic!=b'MCA1' or self.mode not in (STATIC,RESET,CARRY) or not 0<=arm<2 or not 1<=self.n<=20:
            raise ValueError('Unrecognized adaptive sequence framing')
        if sha256(side).digest()!=digest or seed.vocab!=(256,1280)[arm]:
            raise ValueError('Wrong trained side')
        self.offsets=[OFFSET.unpack(WIRE.read_exact(handle,OFFSET.size))[0] for _ in range(self.n)]
        self.offsets.append(handle.seek(0,2))
        if self.offsets[0]!=HEADER.size+self.n*OFFSET.size or any(
            end-begin<=RECORD.size for begin,end in zip(self.offsets,self.offsets[1:])
        ):
            raise ValueError('Invalid physical block offsets')
        self.next=0
        self.poisoned=False
        self.carried=adaptive(seed) if self.mode==CARRY else None
        self.check_carried=adaptive(seed) if self.mode==CARRY else None

    def block(self,i,*,restart=None):
        if not 0<=i<self.n:
            raise ValueError('Block outside index')
        if self.mode==CARRY and (self.poisoned or i!=self.next):
            raise ValueError('Carried counts require intact replay from block 0')
        begin,end=self.offsets[i:i+2]
        if restart is not None and restart!=begin:
            raise ValueError('Interior byte is not a restart point')
        f=self.handle
        try:
            f.seek(begin)
            length,bits,crc=RECORD.unpack(WIRE.read_exact(f,RECORD.size))
            if not 0<bits<=40*PIXELS or length!=(bits+7)//8 or end-begin!=RECORD.size+length:
                raise ValueError('Bad canonical length or truncated block')
            payload=WIRE.read_exact(f,length)
            model=self.seed if self.mode==STATIC else (self.carried if self.mode==CARRY else adaptive(self.seed))
            raw,symbols=AC.arithmetic_decode(payload,model,self.words,PIXELS)
            if crc32(raw,i)!=crc:
                raise ValueError('Block RGB8 CRC mismatch')
            if self.mode!=STATIC:
                model.cdf.commit(symbols[-1])
            witness=self.seed if self.mode==STATIC else (self.check_carried if self.mode==CARRY else adaptive(self.seed))
            if encode_block(symbols,witness,self.mode)!=(payload,bits):
                raise ValueError('Invalid canonical termination/padding')
            digest=None if self.mode==STATIC else model.cdf.digest()
            if digest is not None and digest!=witness.cdf.digest():
                raise ValueError('Decoder and encoder committed different integer state')
        except ValueError:
            self.poisoned=True
            raise
        if self.mode==CARRY:
            self.next+=1
        return raw,symbols,{'end_state_sha':digest,
                            'updates':None if self.mode==STATIC else model.cdf.totals()}


def open_archived_block(path):
    with path.open('rb') as f:
        WIRE.read_exact(f,WIRE.HEADER.size)
        length,bits,_=RECORD.unpack(WIRE.read_exact(f,RECORD.size))
        payload=WIRE.read_exact(f,length)
        assert not f.read(1)
    return payload,bits


def load_records(role, source, identities, native):
    items=[]
    reverse=None if native is None else np.argsort(native[2])
    for i,identity in identities:
        image=(source/f'{i:02}.rgb').read_bytes()
        assert len(image)==PIXELS and sha256(image).hexdigest()==identity
        canvas=np.frombuffer(image,dtype=np.uint8).reshape(32,32,3)
        row=MOSAIC.scan(canvas)
        ids=row if native is None else WIRE.rust_ids(native,row,reverse)
        arith_words=AC.BYTE_WORDS if native is None else native[1]
        assert b''.join(arith_words[int(t)] for t in ids)==row.tobytes()
        items.append((i,identity,row,ids))
    assert len(items)==20,role
    return items


def load_panels():
    dev=read(DEV/'layout-lock.json')
    folds=read(FOLDS/'lock.json')
    assert dev['fit']==folds['fit'] and not dev['formal_or_sealed_read'] and not folds['external_dev_or_formal_read']
    assert len(set(dev['dev']))==20 and not set(dev['dev'])&set(dev['fit'])
    full_path=WORDS/'fit80-bpe.json'
    assert sha(full_path)==dev['word_table_sha256']
    yield ('dev',DEV/'source-rgb',list(enumerate(dev['dev'])),full_path,
           {'raw':DEV/'raw-prev.side','bpe':DEV/'bpe-prev.side'},
           {arm:dev['side'][arm]['sha256'] for arm in ARMS},None)
    for e,fold in enumerate(folds['folds']):
        vocab=WORDS/f'fold-{e}-bpe.json'
        assert sha(vocab)==fold['vocabulary_sha256']
        target=fold['hold_indices']
        train=fold['fit_indices']
        assert len(target)==20 and len(train)==60 and sorted(target+train)==list(range(80))
        paths={'raw':FOLDS/'raw'/f'p-{e}','bpe':FOLDS/'bpe'/f'v-{e}-p-{e}'}
        receipts={arm:read(path/'receipt.json') for arm,path in paths.items()}
        assert all(r['prob_omit']==e and r['prob_fit_indices']==train for r in receipts.values())
        assert receipts['bpe']['vocab_omit']==e and receipts['bpe']['vocab_fit_indices']==train
        yield (f'fold-{e}',FOLDS/'source-rgb',[(i,folds['fit'][i]) for i in target],vocab,
               {k:v/'table.side' for k,v in paths.items()},{k:v['side_sha256'] for k,v in receipts.items()},paths)


def verify_packet(path,records,seed,words,side,written,mode):
    started=perf_counter()
    random=[]
    with path.open('rb') as f:
        reader=Packet(f,seed,words,side)
        assert reader.mode==mode
        for j,(i,identity,_,ids) in enumerate(records):
            raw,symbols,details=reader.block(j)
            np.testing.assert_array_equal(symbols,ids)
            rgb=MOSAIC.offset_inverse(np.frombuffer(raw,dtype=np.uint8),32,32)
            assert MOSAIC.hash_array(rgb)==identity
            recorded=written['frames'][j]
            assert details['updates']==recorded['updates'] and details['end_state_sha']==recorded['end_state_sha']
            recorded['source_index']=i
            recorded['rgb_sha256']=identity
        if mode==RESET:
            for j in INDEXES:
                _,identity,_,_=records[j]
                raw,_,state=reader.block(j,restart=reader.offsets[j])
                assert MOSAIC.hash_array(MOSAIC.offset_inverse(np.frombuffer(raw,dtype=np.uint8),32,32))==identity
                assert state['end_state_sha']==written['frames'][j]['end_state_sha']
                random.append(j)
    return {'frame_count':len(records),'unordered_reads':random,'elapsed_verify_decode_s':perf_counter()-started}


def run_panels(out):
    controls={}
    for role,src,identities,vocab,sides,sides_sha,baseline in load_panels():
        folder=out/role
        folder.mkdir()
        native=MOSAIC.bpe.table(vocab)
        assert len(native[1])==1280 and len(native[3])==1024
        cells={}
        for arm in ARMS:
            side=sides[arm].read_bytes()
            assert sha256(side).hexdigest()==sides_sha[arm]
            (folder/f'{arm}.side').write_bytes(side)
            seed,words,cost=make_seed(side,arm)
            assert words==(AC.BYTE_WORDS if arm=='raw' else native[1])
            records=load_records(role,src,identities,None if arm=='raw' else native)
            outcomes={}
            modes=(STATIC,RESET,CARRY) if role=='dev' else (STATIC,RESET)
            for mode in modes:
                path=folder/f'{arm}-{MODES[mode]}.mca'
                written=write_packet(path,arm,mode,records,seed,side)
                heard=verify_packet(path,records,seed,words,side,written,mode)
                outcomes[MODES[mode]]=written|heard
            static=folder/f'{arm}-static.mca'
            with static.open('rb') as f:
                for j,row in enumerate(outcomes['static']['frames']):
                    i=row['source_index']
                    path=(DEV/'singles'/f'dev{i:02}-{arm}.shared' if role=='dev' else baseline[arm]/f'img-{i:02}.shared')
                    f.seek(row['offset'])
                    length,bits,_=RECORD.unpack(WIRE.read_exact(f,RECORD.size))
                    assert (WIRE.read_exact(f,length),bits)==open_archived_block(path)
            cells[arm]={'modes':outcomes,'side_parts':cost,'side_bytes':len(side),
                        'starting_cdf_bytes':seed.cdf.array.nbytes,'starting_history_bytes':seed.cdf.history.nbytes,
                        'starting_cdf_sha':sha256(seed.cdf.array.tobytes()).hexdigest(),'one_count_weight':seed.increment}
            if role=='dev':
                controls[arm]=fixtures(folder,arm,seed,words,side)
        save(folder/'receipt.json',{'role':role,'rgb8_ids':identities,'vocabulary_sha256':sha(vocab),'arms':cells})
        print(f'{role}: static, reset and any fixed carry have checked RGB8',flush=True)
    return controls


def fixtures(folder,arm,seed,words,side):
    reset=folder/f'{arm}-reset.mca'
    carry=folder/f'{arm}-carry.mca'
    with reset.open('rb') as f:
        p=Packet(f,seed,words,side)
        first=p.offsets[0]
        stable=p.block(19)[0]
        f.seek(first+8)
        crc=WIRE.read_exact(f,4)
    broken=folder/f'{arm}-fixture-crc.mca'
    copyfile(reset,broken)
    with broken.open('r+b') as f:
        f.seek(first+8)
        f.write(bytes([crc[0]^1])+crc[1:])
    short=folder/f'{arm}-fixture-truncated.mca'
    copyfile(reset,short)
    with short.open('r+b') as f:
        f.truncate(f.seek(-1,2))
    rejects={}
    for name,path,i,offset in (
        ('crc',broken,0,None),('truncation',short,19,None),
        ('interior_byte',reset,0,first+RECORD.size),('carry_random_access',carry,19,None),
    ):
        with path.open('rb') as f:
            try:
                Packet(f,seed,words,side).block(i,restart=offset)
            except ValueError as e:
                rejects[name]=str(e)
            else:
                raise AssertionError(f'Unexpected acceptance {name}')
    with broken.open('rb') as f:
        reader=Packet(f,seed,words,side)
        assert reader.block(19)[0]==stable
        try:
            reader.block(0)
        except ValueError:
            assert reader.block(19)[0]==stable
        else:
            raise AssertionError('Bad preceding block accepted')
    return {'rejections':rejects,'independent_block_read_after_preceding_bad_block':True}


def synthetic():
    n=4
    rows=np.tile(np.arange(n+1,dtype=np.int64),(257,1))
    rows[256,1:]+=TOTAL_LIMIT-n-1
    base=SimpleNamespace(array=rows,history=np.array([0,1,2,3,256],dtype=np.uint16))
    seed=SimpleNamespace(vocab=n,cdf=base,increment=5)
    first=adaptive(seed,trace=True)
    second=adaptive(seed,trace=True)
    tokens=(0,1,0,3,2,3)
    payload,bits=encode_block(tokens,first,RESET)
    encode_block((0,1,0,2,2,2),second,RESET)
    assert first.cdf.trace[:4]==second.cdf.trace[:4]
    assert first.cdf.trace[0]==(256,sha256(rows[256].tobytes()).hexdigest())
    reader=adaptive(seed,trace=True)
    raw,decoded=AC.arithmetic_decode(payload,reader,[bytes([i]) for i in range(n)],len(tokens))
    reader.cdf.commit(decoded[-1])
    assert tuple(decoded)==tokens and raw==bytes(tokens) and first.cdf.digest()==reader.cdf.digest()
    assert first.cdf.trace==reader.cdf.trace and first.cdf.rescales==1 and first.cdf.updates==len(tokens)
    expected=np.diff(rows[256]).copy()
    expected[0]+=seed.increment
    np.testing.assert_array_equal(np.diff(first.cdf.changed[256]),(expected+1)//2)
    assert rows[256,-1]==TOTAL_LIMIT-1
    return {'future_suffix_differs_prefix_tables_equal':True,'matching_encoder_decoder_trace':True,
            'real_rescale_trigger':first.cdf.rescales,'coded_bits':bits,'rule_limit':TOTAL_LIMIT,
            'old_base_row_unchanged':True}


def paired(role_receipt):
    costs={}
    for arm,cell in role_receipt['arms'].items():
        for mode,doc in cell['modes'].items():
            costs[arm,mode]=np.array([r['payload_bytes'] for r in doc['frames']],dtype=np.float64)*BIT_SCALE
    raw,bpe=costs['raw','static'],costs['bpe','static']
    rr,bb=costs['raw','reset'],costs['bpe','reset']
    results={'static_gap':bpe-raw,'reset_gap':bb-rr,'raw_update_minus_static':rr-raw,
             'bpe_update_minus_static':bb-bpe,'relative_update_effect':(bb-rr)-(bpe-raw)}
    if ('raw','carry') in costs:
        rc,bc=costs['raw','carry'],costs['bpe','carry']
        results.update(carry_gap=bc-rc,carry_minus_reset=(bc-rc)-(bb-rr),
                       carry_raw_minus_reset=rc-rr,carry_bpe_minus_reset=bc-bb)
    return results


def aggregate(groups,seed):
    rng=np.random.default_rng(seed)
    keys=list(groups[0])
    values=[np.column_stack([g[k] for k in keys]) for g in groups]
    draws=np.mean([v[rng.integers(20,size=(DRAWS,20))].mean(1) for v in values],axis=0)
    low,high=np.quantile(draws,[.025,.975],axis=0)
    center=np.concatenate(values).mean(0)
    return {k:{'mean':float(center[i]),'interval95':[float(low[i]),float(high[i])],
               'panel_means':[float(v[:,i].mean()) for v in values]} for i,k in enumerate(keys)}


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    save(out/'lock.json',{'protocol_sha256':sha(ROOT/'protocol.md'),'implementation_sha256':sha(Path(__file__)),
         'dev_source_sha256':sha(DEV/'layout-lock.json'),'fold_source_sha256':sha(FOLDS/'lock.json'),
         'integer_count_cap':TOTAL_LIMIT,'opened_formal_or_sealed':False})
    control=synthetic()
    errors=run_panels(out)
    by_role={label:paired(read(out/label/'receipt.json')) for label in ('dev',*(f'fold-{i}' for i in range(4)))}
    development=aggregate([by_role['dev']],DRAW_SEED)
    folds=aggregate([by_role[f'fold-{i}'] for i in range(4)],DRAW_SEED)
    gates={'improves_both_relative':all(p['relative_update_effect']['mean']<0 for p in (development,folds)),
           'fold_gap_negative':folds['reset_gap']['mean']<0}
    save(out/'report.json',{'dev20':development,'heldout80':folds,'bootstrap_seed':DRAW_SEED,'bootstrap_draws':DRAWS,
         'gates':gates,'synthetic':control,'physical_abort_controls':errors,'opened_formal_or_sealed':False})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
