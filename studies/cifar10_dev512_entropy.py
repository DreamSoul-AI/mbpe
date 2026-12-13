"""Test indexed entropy side reuse on the existing disjoint development identities."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import zlib

import numpy as np
import psutil

import cifar10_mosaic512_entropy as indexed
from cifar10_fm_backbone_width import LEDGER


ROOT = Path('tmp/2026-12-11-cifar-dev512-entropy')
ARCHIVE = indexed.previous.ROOT/'run-r02'
OLD_FIT = indexed.ROOT/'report.json'
CONTEXT = indexed.previous
MOSAIC = indexed.mosaic
ARMS = indexed.ARMS
LAYOUT_SEED = 291211512
BOOTSTRAP_SEED = 291210821
BOOTSTRAP_DRAWS = 1999
SIDE = indexed.SIDE
TILE = indexed.TILE
POSITIONS = indexed.BLOCKS
rgb_sha = MOSAIC.hash_array
digest, read, save = indexed.digest, indexed.read, indexed.save


def sources(out):
    lock = read(ARCHIVE/'lock.json')
    earlier = read(LEDGER.parent/'protocol.json')
    audit = read(LEDGER.parent.parent/'audit/main-readback.json')
    assert not lock['formal_data_read'] and not earlier['formal_data_read']
    assert digest(LEDGER)==audit['sha256']['run/position-ledger.npz']
    assert lock['fit']==earlier['fit_identities'] and lock['dev']==earlier['dev_identities']
    assert len(set(lock['fit']))==80 and len(set(lock['dev']))==20 and not set(lock['fit']) & set(lock['dev'])
    word_file=MOSAIC.FIT80/'fit80-bpe.json'
    word_record=read(MOSAIC.FIT80/'report.json')
    assert word_record['fit_identity']==lock['fit']
    assert digest(word_file)==word_record['fit80_sha256']==lock['sources'][str(word_file)]
    native=MOSAIC.bpe.table(word_file)
    reverse=np.argsort(native[2])
    with np.load(LEDGER,allow_pickle=False) as stored:
        raw_ids=stored['dev_raw_ids']
        raw_lengths=stored['dev_raw_lengths']
        bpe_ids=stored['dev_bpe_ids']
        bpe_lengths=stored['dev_bpe_lengths']
    assert len(raw_lengths)==len(bpe_lengths)==20 and (raw_lengths==3072).all()
    assert 0<=raw_ids.min()<=raw_ids.max()<256 and len(raw_ids)==20*3072
    assert 0<=bpe_ids.min()<=bpe_ids.max()<1280 and int(bpe_lengths.sum())==len(bpe_ids)
    raw=raw_ids.reshape(20,3072).astype(np.uint8)
    old_words=np.split(bpe_ids,np.cumsum(bpe_lengths)[:-1])
    images=[MOSAIC.offset_inverse(row,TILE,TILE) for row in raw]
    assert [rgb_sha(pixels) for pixels in images]==lock['dev']
    table_receipt={}
    specs={}
    for arm in ARMS:
        source=ARCHIVE/f'{arm}-prev.side'
        assert digest(source)==lock['sources'][str(source)]
        side=source.read_bytes()
        model,words,parts=CONTEXT.open_conditional(side,arm)
        if arm=='bpe':
            assert words==native[1]
        (out/source.name).write_bytes(side)
        specs[arm]=(model,side,CONTEXT.read_conditional,parts)
        table_receipt[arm]={'sha256':digest(source),'bytes':len(side),**parts}
    (out/'source-rgb').mkdir()
    for i,image in enumerate(images):
        image.tofile(out/'source-rgb'/f'{i:02}.rgb')
    order=np.random.default_rng(LAYOUT_SEED).permutation(20)
    layouts=np.resize(order,8*POSITIONS).reshape(8,POSITIONS)
    for n in (1,4,8):
        count=np.bincount(layouts[:n].ravel(),minlength=20)
        assert int(np.ptp(count))<=1
    save(out/'layout-lock.json',{'position_ledger_sha256':digest(LEDGER),'legacy_lock_sha256':digest(ARCHIVE/'lock.json'),
         'word_table_sha256':digest(word_file),'fit':lock['fit'],'dev':lock['dev'],
         'side':table_receipt,'permutation':order.tolist(),'layouts':layouts.tolist(),
         'protocol_sha256':digest(ROOT/'protocol.md'),'script_sha256':digest(Path(__file__)),
         'formal_or_sealed_read':False,'opened_ledger_arrays':['dev_raw_ids','dev_raw_lengths','dev_bpe_ids','dev_bpe_lengths']})
    return raw,images,old_words,native,reverse,specs,layouts


def singles(out,raw,images,archived,native,reverse,specs):
    root=out/'singles'
    root.mkdir()
    rows=[]
    for i,image in enumerate(images):
        encoded=CONTEXT.zero.rust_ids(native,raw[i],reverse)
        np.testing.assert_array_equal(encoded,archived[i])
        pair={}
        for arm,ids in (('raw',raw[i]),('bpe',encoded)):
            stem=root/f'dev{i:02}-{arm}'
            actual=CONTEXT.write_frames(stem,image,'frame',arm,'prev',(raw[i],),(ids,),specs[arm])
            historical=ARCHIVE/f'dev{i:02}-frame-{arm}-prev'
            assert digest(historical.with_suffix('.shared'))==actual['shared_sha']
            assert digest(historical.with_suffix('.standalone'))==actual['standalone_sha']
            pair[arm]=actual
        rows.append({'index':i,'sha256':rgb_sha(image),'arms':pair,
                     'bpe_minus_raw_payload_bytes':pair['bpe']['payload_bytes']-pair['raw']['payload_bytes']})
    save(out/'singles.json',rows)
    return rows


def read_single_block(path,arm,side_digest,plain):
    h=CONTEXT.zero.HEADER
    with path.open('rb') as f:
        if h.unpack(indexed.exact(f,h.size))!=(b'MEH1',TILE,TILE,MOSAIC.MODES.index('frame'),ARMS.index(arm),0,side_digest):
            raise ValueError('Single image header does not bind selected side and geometry')
        length,bits,crc=indexed.RECORD.unpack(indexed.exact(f,indexed.RECORD.size))
        payload=indexed.exact(f,length)
        if f.read(1) or zlib.crc32(plain)!=crc:
            raise ValueError('Unexpected single image bytes')
    return payload,bits


def write_sequence(out,arm,side,layouts,raw):
    side_digest=sha256(side).digest()
    n=len(layouts)
    path=out/f'{arm}-n{n}.mse'
    starts=[]
    total_payload=0
    with path.open('xb') as f:
        indexed.write_header(f,arm,n,side_digest)
        for i,layout in enumerate(layouts):
            assert len(layout)==POSITIONS
            if np.ptp(np.bincount(layout,minlength=20))>1:
                raise ValueError('Unbalanced frozen sequence')
            start=f.tell()
            starts.append(start)
            f.write(indexed.FRAME.pack(b'MSF1',i,POSITIONS))
            f.write(bytes(POSITIONS*indexed.TILE_OFFSET.size))
            offsets=[]
            for j,identity in enumerate(layout):
                offsets.append(f.tell()-start)
                plain=raw[identity]
                payload,bits=read_single_block(out/'singles'/f'dev{identity:02}-{arm}.shared',arm,side_digest,plain)
                f.write(indexed.RECORD.pack(len(payload),bits,indexed.crc_for(plain,i,j)))
                f.write(payload)
                total_payload+=len(payload)
            end=f.tell()
            f.seek(start+indexed.FRAME.size)
            for offset in offsets:
                f.write(indexed.TILE_OFFSET.pack(offset))
            f.seek(end)
        indexed.fill_frame_directory(f,starts)
    metadata=indexed.SEQ.size+n*(indexed.FRAME_OFFSET.size+indexed.FRAME_META+POSITIONS*indexed.RECORD.size)
    assert path.stat().st_size==metadata+total_payload
    return {'bytes':path.stat().st_size,'sha256':digest(path),'payload_bytes':total_payload,
            'directory_header_bytes':metadata,'bytes_with_side_once':path.stat().st_size+len(side)}


def expected_canvas(images,layout):
    tiles=np.stack([images[int(i)] for i in layout])
    count=SIDE//TILE
    return tiles.reshape(count,count,TILE,TILE,3).transpose(0,2,1,3,4).reshape(SIDE,SIDE,3)


def read_sequence(out,arm,side,layouts,raw,images):
    n=len(layouts)
    path=out/f'{arm}-n{n}.mse'
    folder=out/f'{arm}-n{n}-rgb'
    folder.mkdir()
    frames=[]
    ordinal=n-1
    layout=layouts[ordinal]
    repeat=np.flatnonzero(layout==int(layout[0]))[:2].tolist()
    indices=list(dict.fromkeys([255,127,63,*repeat]))
    with path.open('rb') as stream:
        reader=indexed.Sequence(stream,side)
        for i,row in enumerate(layouts):
            expected=expected_canvas(images,row)
            # Release source reconstruction before exercising the bounded output path.
            expected_sha=rgb_sha(expected)
            del expected
            frames.append(indexed.write_rgb(reader,i,folder/f'{i:02}.rgb',expected_sha))
        assert reader.decoded_blocks==n*POSITIONS
        normal_blocks=reader.decoded_blocks
        samples=[]
        for j in indices:
            payload,stats=reader.read_block(ordinal,j)
            i=int(layout[j])
            np.testing.assert_array_equal(np.frombuffer(payload,dtype=np.uint8),raw[i])
            samples.append({'frame':ordinal,'block':j,'source':i,**stats})
        start,_,offsets=reader.directory(0)
        begin=start+int(offsets[0])
        stream.seek(begin+8)
        old_crc=indexed.exact(stream,4)
        table={'cdf_actual_bytes':reader.model.cdf.array.nbytes,'history_actual_bytes':reader.model.cdf.history.nbytes,
               'active_cdf_logical_bytes':reader.model.cdf.array[:,:reader.model.vocab+1].nbytes,
               'block_directory_bytes':POSITIONS*indexed.TILE_OFFSET.size}
    crc=indexed.mutate_file(path,out/f'{arm}-n{n}-corrupt-crc.mse',begin+8,bytes([old_crc[0]^1])+old_crc[1:])
    short=indexed.mutate_file(path,out/f'{arm}-n{n}-truncated.mse',truncate=True)
    tests=(('wrong_side',path,0,0,side[:-1]+bytes([side[-1]^1]),None),
           ('crc',crc,0,0,side,None),('truncated',short,n-1,255,side,None),
           ('interior_offset',path,0,0,side,begin+indexed.RECORD.size))
    rejected={}
    for label,source,i,j,packet,offset in tests:
        with source.open('rb') as stream:
            try:
                indexed.Sequence(stream,packet).read_block(i,j,offset=offset)
            except ValueError as error:
                rejected[label]=str(error)
            else:
                raise AssertionError(f'Accepted {label}')
    return {'n':n,'frames':frames,'blocks':normal_blocks,'random_reads':samples,'rejections':rejected,'model':table}


def sums(rows,specs):
    totals={}
    for arm in ARMS:
        measured=[r['arms'][arm] for r in rows]
        common={k:sum(row[k] for row in measured) for k in ('shared_bytes','standalone_bytes','payload_bytes','active_tokens')}
        totals[arm]=common|{'bytes_one_side':common['shared_bytes']+len(specs[arm][1]),
                            'expanded_rgb_bytes':20*3072}
    return totals


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    raw,images,archived,native,reverse,specs,layouts=sources(out)
    by_source=singles(out,raw,images,archived,native,reverse,specs)
    print('20 independent source encodes and physical archives match',flush=True)
    delta=np.array([x['bpe_minus_raw_payload_bytes'] for x in by_source],dtype=np.int64)
    draw=np.random.default_rng(BOOTSTRAP_SEED).integers(20,size=(BOOTSTRAP_DRAWS,20))
    interval=np.quantile(delta[draw].mean(1)*8/3072,[.025,.975]).tolist()
    lower=int(12*delta.sum()+sum(sorted(map(int,delta))[:16]))
    prefixes={}
    for n in (1,4,8):
        estimates={}
        for arm in ARMS:
            side=specs[arm][1]
            written=write_sequence(out,arm,side,layouts[:n],raw)
            predicted=sum(by_source[k]['arms'][arm]['payload_bytes'] for k in layouts[:n].ravel())
            assert predicted==written['payload_bytes']
            estimates[arm]=written|{'readback':read_sequence(out,arm,side,layouts[:n],raw,images)}
        prefixes[str(n)]=estimates
        assert estimates['bpe']['payload_bytes']-estimates['raw']['payload_bytes']==int(delta[layouts[:n]].sum())
        print('Actual shared-payload delta for physical prefix',n,int(delta[layouts[:n]].sum()),flush=True)
        if n==1 and delta.sum()>0 and int(delta[layouts[0]].sum())>0 and lower>0:
            break
    fit_source=read(OLD_FIT)
    fit_deltas={n:{'bpe_minus_raw_payload_bytes':value['bpe_minus_raw_payload_bytes'],
                   'bpe_minus_raw_side_once_bytes':value['bpe_minus_raw_once_bytes']}
                for n,value in fit_source['budget_comparisons'].items()}
    side_difference=len(specs['bpe'][1])-len(specs['raw'][1])
    unrun={}
    for n in (4,8):
        if str(n) not in prefixes:
            payload=int(delta[layouts[:n]].sum())
            unrun[str(n)]={'payload_delta_from_frozen_counts':payload,
                           'with_one_side_per_arm_delta':payload+side_difference,
                           'with_side_repurchase_per_frame_delta':payload+n*side_difference}
    save(out/'report.json',{'singles':sums(by_source,specs),'unique_count':20,
         'bpe_minus_raw_bits_per_byte':float(delta.mean()*8/3072),'unique_paired_interval95':interval,
         'positive_images':int((delta>0).sum()),'negative_images':int((delta<0).sum()),
         'observed_single_delta_total_bytes':int(delta.sum()),
         'balanced_512_payload_delta_lower_bound_bytes':lower,'prefixes':prefixes,
         'accounting_only_prefixes_not_written':unrun,
         'fit_baseline_deltas':fit_deltas,'fit_baseline_sha256':digest(OLD_FIT),
         'stop_before_more_frames':set(prefixes)=={'1'} and lower>0})


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    if psutil.virtual_memory().available<4*2**30:
        raise RuntimeError('Not enough available host memory')
    run(args.out)
