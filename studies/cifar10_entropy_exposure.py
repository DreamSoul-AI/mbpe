"""Cross frozen fold vocabularies and 60-image conditional arithmetic tables."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil

import cifar10_mosaic_physical_context as container
from cifar10_fm_backbone_width import LEDGER


ROOT = Path('tmp/2026-12-11-cifar-entropy-exposure')
VOCABS = container.mosaic.FIT80
DEVELOPMENT = Path('tmp/2026-12-11-cifar-dev512-entropy/run-r01/report.json')
ARITH, WIRE, MOSAIC = container.ac, container.zero, container.mosaic
ARMS = container.ARMS
MODEL = container.physical.PhysicalModel
read, save, sha = container.read, container.save, container.sha
FOLDS = range(4)
PIXELS = 32*32*3
SCALE = 8/PIXELS
BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 291211032, 1999
CELLS = ('00','10','01','11')


def frozen_inputs(out):
    source = read(LEDGER.parent/'protocol.json')
    audit = read(LEDGER.parent.parent/'audit/main-readback.json')
    fold_record = read(VOCABS/'report.json')
    assert not source['formal_data_read'] and not fold_record['formal_reference_loaded']
    assert sha(LEDGER)==audit['sha256']['run/position-ledger.npz']
    identities = fold_record['fit_identity']
    assert identities==source['fit_identities'] and len(set(identities))==80
    folds = fold_record['folds']
    assert len(folds)==4
    assert sorted(i for row in folds for i in row['hold_indices'])==list(range(80))
    paths = [VOCABS/f'fold-{v}-bpe.json' for v in FOLDS]
    for v,row in enumerate(folds):
        train,hold = row['fit_indices'],row['hold_indices']
        assert len(train)==60 and len(hold)==20 and sorted(train+hold)==list(range(80))
        assert sha(paths[v])==row['vocabulary_sha256']
    with np.load(LEDGER,allow_pickle=False) as archive:
        ids,lengths = archive['fit_raw_ids'],archive['fit_raw_lengths']
    assert len(ids)==80*PIXELS and len(lengths)==80 and (lengths==PIXELS).all()
    assert 0<=ids.min()<=ids.max()<256
    raw = ids.astype(np.uint8).reshape(80,PIXELS)
    images = np.stack([MOSAIC.offset_inverse(row,32,32) for row in raw])
    assert [MOSAIC.hash_array(p) for p in images]==identities
    (out/'source-rgb').mkdir()
    for i,image in enumerate(images):
        image.tofile(out/'source-rgb'/f'{i:02}.rgb')
    save(out/'lock.json',{'fit':identities,'folds':folds,'protocol_sha256':sha(ROOT/'protocol.md'),
         'script_sha256':sha(Path(__file__)),'position_ledger_sha256':sha(LEDGER),
         'fold_authority_sha256':sha(VOCABS/'report.json'),'opened_ledger_arrays':['fit_raw_ids','fit_raw_lengths'],
         'vocabulary_files':{str(path):sha(path) for path in paths},'external_dev_or_formal_read':False})
    return raw,images,folds,paths


def encode_vocab(path, raw):
    loaded = MOSAIC.bpe.table(path)
    _,words,order,merges = loaded
    assert len(words)==1280 and len(merges)==1024
    reverse = np.argsort(order)
    tokens = [WIRE.rust_ids(loaded,row,reverse) for row in raw]
    for original,ids in zip(raw,tokens,strict=True):
        assert b''.join(words[int(i)] for i in ids)==original.tobytes()
    return tokens,words,ARITH.dictionary(merges,words)


def make_side(word_sequences, words, dictionary, training, arm):
    model = MODEL.fit([word_sequences[i] for i in training],words)
    packet = model.packet()
    side = WIRE.SIDE.pack(b'MHS1',ARMS.index(arm),len(packet),len(dictionary))+packet+dictionary
    return side


def checked_image(path,header,model,words,source,expected_tokens):
    with path.open('rb') as f:
        if WIRE.read_exact(f,WIRE.HEADER.size)!=header:
            raise ValueError('Wrong physical frame or side')
        length,bits,crc = WIRE.RECORD.unpack(WIRE.read_exact(f,WIRE.RECORD.size))
        if not 0<bits<=40*PIXELS or length!=(bits+7)//8:
            raise ValueError('Malformed arithmetic record')
        payload = WIRE.read_exact(f,length)
        if f.read(1):
            raise ValueError('Trailing frame bytes')
    raw,tokens = ARITH.arithmetic_decode(payload,model,words,PIXELS)
    if zlib.crc32(raw)!=crc or ARITH.arithmetic_encode(tokens,model)!=(payload,bits):
        raise ValueError('RGB8 CRC, finish or padding differed')
    np.testing.assert_array_equal(tokens,expected_tokens)
    container.physical.verify_positions(model,np.asarray(tokens),words,raw)
    restored = MOSAIC.offset_inverse(np.frombuffer(raw,dtype=np.uint8),32,32)
    np.testing.assert_array_equal(restored,source)
    return length,bits


def cell(out,arm,v,p,word_sequences,words,dictionary,folds,raw,images):
    folder = out/arm/(f'p-{p}' if arm=='raw' else f'v-{v}-p-{p}')
    folder.mkdir(parents=True)
    training = folds[p]['fit_indices']
    started = perf_counter()
    side = make_side(word_sequences,words,dictionary,training,arm)
    side_file = folder/'table.side'
    side_file.write_bytes(side)
    model,decoded_dictionary,parts = container.open_conditional(side_file.read_bytes(),arm)
    assert decoded_dictionary==words and sum(parts.values())==side_file.stat().st_size
    fit_seconds = perf_counter()-started
    header = WIRE.HEADER.pack(b'MEH1',32,32,MOSAIC.MODES.index('frame'),ARMS.index(arm),0,sha256(side).digest())
    rows = []
    started = perf_counter()
    for i,(symbols,original,source) in enumerate(zip(word_sequences,raw,images,strict=True)):
        payload,bits = ARITH.arithmetic_encode(symbols,model)
        path = folder/f'img-{i:02}.shared'
        with path.open('xb') as f:
            f.write(header)
            f.write(WIRE.RECORD.pack(len(payload),bits,zlib.crc32(original)))
            f.write(payload)
        length,decoded_bits = checked_image(path,header,model,words,source,symbols)
        assert length==len(payload) and bits==decoded_bits
        assert path.stat().st_size==length+WIRE.HEADER.size+WIRE.RECORD.size
        rows.append({'i':i,'payload_bytes':length,'shared_bytes':path.stat().st_size,'bits_including_finish':bits,
                     'active_tokens':len(symbols),'rgb_sha256':MOSAIC.hash_array(source),'sha256':sha(path)})
    doc={'arm':arm,'vocab_omit':v,'prob_omit':p,'prob_fit_indices':training,
         'vocab_fit_indices':None if v is None else folds[v]['fit_indices'],
         'side_bytes':side_file.stat().st_size,'side_sha256':sha(side_file),'side_parts':parts,
         'memory':{'cdf_allocated_bytes':model.rows.nbytes,
                   'active_cdf_logical_bytes':model.rows[:,:model.vocab+1].nbytes,
                   'history_bytes':model.history.nbytes,'retained_fitted_counts_bytes':model.counts.nbytes,
                   'retained_marginal_bytes':model.marginal.nbytes},
         'fit_seconds':fit_seconds,'encode_and_check_seconds':perf_counter()-started,'rows':rows}
    save(folder/'receipt.json',doc)
    print(f'physical {folder.relative_to(out)} {len(rows)}',flush=True)
    return doc


def nbytes(result):
    return np.array([r['payload_bytes'] for r in result['rows']],dtype=np.float64)


def paired_rows(raw_cells,bpe_cells,folds):
    r = np.stack([nbytes(block) for block in raw_cells])
    b = np.stack([np.stack([nbytes(block) for block in row]) for row in bpe_cells])
    rside = np.array([c['side_bytes'] for c in raw_cells])/20
    bside = np.array([[c['side_bytes'] for c in row] for row in bpe_cells])/20
    rows = []
    for e,fold in enumerate(folds):
        includes = [other for other in FOLDS if other!=e]
        for i in fold['hold_indices']:
            cost,absolute,side_once = {},{},{}
            for label in CELLS:
                vs = includes if label[0]=='1' else [e]
                ps = includes if label[1]=='1' else [e]
                fitted_bpe = b[np.ix_(vs,ps,[i])][:,:,0]
                matched = r[ps,i]
                side_gap = bside[np.ix_(vs,ps)]-rside[ps]
                gap = fitted_bpe-matched
                cost[label] = float(gap.mean()*SCALE)
                absolute[label] = float(fitted_bpe.mean()*SCALE)
                side_once[label] = float((gap+side_gap).mean()*SCALE)
            both = lambda predicate: float(np.mean(
                [b[v,p,i]-r[p,i] for v in includes for p in includes if predicate(v,p)])*SCALE)
            rows.append({'i':i,'eval':e,**{f'D{k}':value for k,value in cost.items()},
                 **{f'B{k}':value for k,value in absolute.items()},
                 **{f'with_side_D{k}':value for k,value in side_once.items()},
                 'vocabulary_at_probability_heldout':cost['10']-cost['00'],
                 'probability_at_vocabulary_heldout':cost['01']-cost['00'],
                 'interaction':cost['11']-cost['10']-cost['01']+cost['00'],
                 'both_minus_neither':cost['11']-cost['00'],
                 'raw_unseen':float(r[e,i]*SCALE),'raw_seen':float(r[includes,i].mean()*SCALE),
                 'raw_seen_minus_unseen':float((r[includes,i].mean()-r[e,i])*SCALE),
                 'bpe_probability_at_vocabulary_heldout':absolute['01']-absolute['00'],
                 'bpe_probability_at_vocabulary_seen':absolute['11']-absolute['10'],
                 'both_same_omit':both(lambda v,p:v==p),'both_different_omit':both(lambda v,p:v!=p)})
    return rows


def intervals(rows):
    terms = [k for k in rows[0] if k not in ('i','eval')]
    by_fold = [[x for x in rows if x['eval']==e] for e in FOLDS]
    assert all(len(records)==20 for records in by_fold)
    values = [np.array([[r[k] for k in terms] for r in records]) for records in by_fold]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sampled = np.stack([x[rng.integers(20,size=(BOOTSTRAP_DRAWS,20))].mean(axis=1) for x in values]).mean(axis=0)
    lo,hi = np.quantile(sampled,[.025,.975],axis=0)
    point = np.concatenate(values).mean(axis=0)
    fold_means = [x.mean(axis=0) for x in values]
    return {term:{'mean':float(point[j]),'interval95':[float(lo[j]),float(hi[j])],
                  'fold_means':[float(x[j]) for x in fold_means]} for j,term in enumerate(terms)}


def side_summary(cells):
    return {key: {'minimum':min(c['side_parts'][key] for c in cells),
                  'maximum':max(c['side_parts'][key] for c in cells),
                  'mean':float(np.mean([c['side_parts'][key] for c in cells]))} for key in cells[0]['side_parts']}


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    raw,images,folds,vocab_paths = frozen_inputs(out)
    raw_codes = raw.astype(np.int64)
    raw_cells = [cell(out,'raw',None,p,raw_codes,ARITH.BYTE_WORDS,b'',folds,raw,images) for p in FOLDS]
    bpe_cells = []
    for v,path in enumerate(vocab_paths):
        if psutil.virtual_memory().available<4*2**30:
            raise RuntimeError('Not enough host headroom for the next full vocabulary grid')
        ids,words,dictionary = encode_vocab(path,raw)
        bpe_cells.append([cell(out,'bpe',v,p,ids,words,dictionary,folds,raw,images) for p in FOLDS])
    all_bpe = [c for row in bpe_cells for c in row]
    assert len({c['side_sha256'] for c in raw_cells+all_bpe})==20
    rows = paired_rows(raw_cells,bpe_cells,folds)
    save(out/'per-image-effects.json',rows)
    old = read(DEVELOPMENT)
    old_comparison = {key:old[key] for key in (
        'bpe_minus_raw_bits_per_byte','unique_paired_interval95','positive_images','unique_count')}
    save(out/'report.json',{'effect':intervals(rows),'source_images':80,'evaluated_cell_files':1600,
         'side_parts_summary':{'raw':side_summary(raw_cells),'bpe':side_summary(all_bpe)},
         'memory':{'raw':raw_cells[0]['memory'],'bpe':all_bpe[0]['memory']},
         'bootstrap_seed':BOOTSTRAP_SEED,'bootstrap_draws':BOOTSTRAP_DRAWS,
         'historical_external_development':old_comparison,'external_report_sha256':sha(DEVELOPMENT),
         'external_dev_or_formal_read':False})


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    assert psutil.virtual_memory().available>=4*2**30
    run(args.out)
