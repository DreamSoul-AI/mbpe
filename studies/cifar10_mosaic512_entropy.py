"""Write and seek checked block-reset arithmetic streams for the frozen 512 sequence."""

from argparse import ArgumentParser
from contextlib import contextmanager
from hashlib import sha256
import mmap
from pathlib import Path
from shutil import copyfile
from struct import Struct
import subprocess
import sys
from types import SimpleNamespace
import zlib

import numpy as np
import psutil

import cifar10_mosaic_physical_context as previous
import cifar10_mosaic512_sequence as panel


ROOT = Path('tmp/2026-12-11-cifar-mosaic512-entropy')
SOURCE = panel.ROOT/'run-r01'
SIDE, TILE, RGB_BYTES = panel.SIDE, panel.TILE, panel.BYTES
N = (1,4,8)
ARMS = previous.ARMS
mosaic, arithmetic = previous.mosaic, previous.ac
exact = previous.zero.read_exact
read, save = previous.read, previous.save
SEQ, FRAME = Struct('<4sHHBB32s'), Struct('<4sHH')
FRAME_OFFSET, TILE_OFFSET = Struct('<Q'), Struct('<I')
TAG = Struct('<HH')
RECORD = previous.zero.RECORD
PLACES = mosaic.coords(SIDE)
BLOCKS = len(PLACES)
PLAIN = TILE*TILE*3
FRAME_META = FRAME.size+BLOCKS*TILE_OFFSET.size
RESTARTS = ((5,0),(5,255),(0,83),(1,192),(7,255),(2,17))


def digest(path):
    state = sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda:file.read(65536),b''):
            state.update(chunk)
    return state.hexdigest()


@contextmanager
def image(path):
    if path.stat().st_size != RGB_BYTES:
        raise ValueError('Unexpected raw RGB8 byte count')
    with path.open('rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as mapping:
        domain = np.ndarray((SIDE,SIDE,3),dtype=np.uint8,buffer=mapping)
        try:
            yield domain
        finally:
            del domain


def crc_for(pixels, frame, block):
    return zlib.crc32(pixels,zlib.crc32(TAG.pack(frame,block)))


def reduced_model(side, arm):
    model, words, parts = previous.open_conditional(side,arm)
    # Arithmetic encode/decode needs the existing CDF and history, not the fitted counts.
    return SimpleNamespace(vocab=model.vocab,cdf=model.cdf),tuple(words),parts


def token_rows(arm, directory, source, expected_bpe):
    if arm=='raw':
        for y,x in PLACES:
            row = mosaic.scan(source[y:y+TILE,x:x+TILE])
            yield row,row
        return
    file = directory/'tile-reset.mbp'
    if digest(file)!=expected_bpe:
        raise ValueError('Original BPE frame digest mismatch')
    with file.open('rb') as stream:
        if mosaic.HEADER.unpack(exact(stream,mosaic.HEADER.size)) != (
            b'MBP1',SIDE,SIDE,mosaic.MODES.index('tile-reset'),mosaic.BITS
        ):
            raise ValueError('Original BPE frame geometry mismatch')
        for y,x in PLACES:
            count, = mosaic.COUNT.unpack(exact(stream,mosaic.COUNT.size))
            if not 0<count<=PLAIN:
                raise ValueError('Invalid original BPE token count')
            ids = mosaic.unpack(exact(stream,(count*mosaic.BITS+7)//8),count)
            row = mosaic.scan(source[y:y+TILE,x:x+TILE])
            yield row,ids
        if stream.read(1):
            raise ValueError('Original BPE frame has trailing data')


def write_header(file, arm, n, side_digest):
    file.write(SEQ.pack(b'MSE1',SIDE,TILE,n,ARMS.index(arm),side_digest))
    file.write(bytes(n*FRAME_OFFSET.size))


def fill_frame_directory(file, starts):
    file.seek(SEQ.size)
    for start in starts:
        file.write(FRAME_OFFSET.pack(start))


def prefix_file(source, out, arm, n, side_digest, starts, end):
    new_offsets=[]
    with out.open('xb') as dest, source.open('rb') as src:
        write_header(dest,arm,n,side_digest)
        for i in range(n):
            src.seek(starts[i])
            new_offsets.append(dest.tell())
            left = (starts+[end])[i+1]-starts[i]
            while left:
                chunk = exact(src,min(left,65536))
                dest.write(chunk)
                left -= len(chunk)
        fill_frame_directory(dest,new_offsets)


def encode(out,arm):
    archived=previous.ROOT/'run-r02'/f'{arm}-prev.side'
    side=archived.read_bytes()
    side_digest=sha256(side).digest()
    model,words,parts=reduced_model(side,arm)
    (out/f'{arm}-prev.side').write_bytes(side)
    original=read(SOURCE/'manifest.json')
    assert not original['formal_or_dev_data_read'] and len(original['fit_identities'])==80
    assert len(original['frozen'])==8 and [tuple(f['shift']) for f in original['frozen']]==list(panel.OFFSETS)
    frames=[]
    n8=out/f'{arm}-n8.mse'
    starts=[]
    with n8.open('xb') as file:
        write_header(file,arm,8,side_digest)
        for binding in original['frozen']:
            i=binding['index']
            objects=SOURCE/'inputs'/f'{i:02}'
            source=objects/'source.rgb'
            assert digest(source)==binding['source_rgb_sha256']
            start=file.tell()
            starts.append(start)
            file.write(FRAME.pack(b'MSF1',i,BLOCKS))
            file.write(bytes(BLOCKS*TILE_OFFSET.size))
            dirs=[]
            tokens=payload_bytes=bit_count=0
            max_payload=0
            with image(source) as rgb:
                try:
                    for j,(plain,ids) in enumerate(token_rows(arm,objects,rgb,binding['inputs']['bpe'])):
                        if arm=='bpe' and b''.join(words[int(k)] for k in ids)!=plain.tobytes():
                            raise ValueError('Actual BPE words do not recover the source tile')
                        if i==0 and j==0:
                            previous.physical.verify_positions(model_api(model),ids.astype(np.int64),words,plain.tobytes())
                        payload,bits=arithmetic.arithmetic_encode(ids,model)
                        dirs.append(file.tell()-start)
                        file.write(RECORD.pack(len(payload),bits,crc_for(plain,i,j)))
                        file.write(payload)
                        max_payload=max(max_payload,len(payload))
                        tokens+=len(ids)
                        payload_bytes+=len(payload)
                        bit_count+=bits
                finally:
                    del rgb
            end=file.tell()
            assert len(dirs)==BLOCKS and end-start==FRAME_META+BLOCKS*RECORD.size+payload_bytes
            file.seek(start+FRAME.size)
            for offset in dirs:
                file.write(TILE_OFFSET.pack(offset))
            file.seek(end)
            frames.append({'index':i,'tokens':tokens,'payload_bytes':payload_bytes,'arithmetic_bits':bit_count,
                           'actual_payload_pad_bits':8*payload_bytes-bit_count,'max_block_payload_bytes':max_payload,
                           'frame_extent_bytes':end-start,'crc_blocks':len(dirs)})
            print(arm,'encoded physical frame',i, flush=True)
        end=file.tell()
        fill_frame_directory(file,starts)
    for n in N[:-1]:
        prefix_file(n8,out/f'{arm}-n{n}.mse',arm,n,side_digest,starts,end)
    files = {}
    for n in N:
        file=out/f'{arm}-n{n}.mse'
        payload=sum(f['payload_bytes'] for f in frames[:n])
        metadata={'sequence_header_bytes':SEQ.size,'sequence_frame_directory_bytes':n*FRAME_OFFSET.size,
                  'frame_header_bytes':n*FRAME.size,'block_directory_bytes':n*BLOCKS*TILE_OFFSET.size,
                  'block_record_header_bytes':n*BLOCKS*RECORD.size}
        actual=file.stat().st_size
        assert actual==payload+sum(metadata.values())
        files[str(n)]={'bytes':actual,'sha256':digest(file),'payload_bytes':payload,**metadata}
    save(out/f'{arm}-encode.json',{'arm':arm,'archive_side_sha256':digest(archived),'side_bytes':len(side),
         'side':parts,'frames':frames,'files':files,'source_manifest_sha256':digest(SOURCE/'manifest.json'),
         'implementation_sha256':digest(Path(__file__)),'protocol_sha256':digest(ROOT/'protocol.md')})


def model_api(arith_model):
    return SimpleNamespace(
        contexts=lambda ids: arith_model.cdf.history[np.r_[arith_model.vocab,ids[:-1]]]
    )


class Sequence:
    def __init__(self, handle, side):
        self.handle=handle
        fields=SEQ.unpack(exact(handle,SEQ.size))
        magic, side_px, tile, self.n, kind, expected = fields
        if (magic,side_px,tile)!=(b'MSE1',SIDE,TILE) or self.n not in N or not 0<=kind<len(ARMS):
            raise ValueError('Invalid sequence geometry')
        if sha256(side).digest()!=expected:
            raise ValueError('Missing or mismatched probability side')
        self.arm=ARMS[kind]
        self.model,self.words,self.side_info=reduced_model(side,self.arm)
        self.starts=[FRAME_OFFSET.unpack(exact(handle,FRAME_OFFSET.size))[0] for _ in range(self.n)]
        self.eof=handle.seek(0,2)
        if self.starts[0]!=SEQ.size+self.n*FRAME_OFFSET.size or any(
            right-left <= FRAME_META for left,right in zip(self.starts,self.starts[1:]+[self.eof])
        ):
            raise ValueError('Invalid physical frame directory')
        self.last_opened=None
        self.decoded_blocks=0

    def directory(self,i):
        if not 0<=i<self.n:
            raise ValueError('Frame outside physical index')
        if self.last_opened is not None and self.last_opened[0]==i:
            return self.last_opened[1:]
        start=self.starts[i]
        end=self.starts[i+1] if i+1<self.n else self.eof
        self.handle.seek(start)
        if FRAME.unpack(exact(self.handle,FRAME.size))!=(b'MSF1',i,BLOCKS):
            raise ValueError('Mismatched indexed frame header')
        latest=exact(self.handle,BLOCKS*TILE_OFFSET.size)
        offsets=np.frombuffer(latest,dtype='<u4')
        if int(offsets[0])!=FRAME_META or np.any(offsets[1:]<=offsets[:-1]) or int(offsets[-1])+RECORD.size>=end-start:
            raise ValueError('Invalid indexed block directory')
        self.last_opened=(i,start,end,offsets)
        return start,end,offsets

    def read_block(self,i,j,*,offset=None):
        start,end,offsets=self.directory(i)
        if not 0<=j<BLOCKS:
            raise ValueError('Block outside physical index')
        begin=start+int(offsets[j])
        if offset is not None and offset!=begin:
            raise ValueError('Restart offset is not the indexed block boundary')
        following=start+int(offsets[j+1]) if j+1<BLOCKS else end
        self.handle.seek(begin)
        length,bits,crc=RECORD.unpack(exact(self.handle,RECORD.size))
        if not 0<bits<=40*PLAIN or length!=(bits+7)//8 or following-begin!=RECORD.size+length:
            raise ValueError('Indexed arithmetic length or truncation')
        payload=exact(self.handle,length)
        pixels,ids=arithmetic.arithmetic_decode(payload,self.model,self.words,PLAIN)
        if crc_for(pixels,i,j)!=crc:
            raise ValueError('Position-bound RGB8 CRC mismatch')
        renewed=arithmetic.arithmetic_encode(ids,self.model)
        if renewed!=(payload,bits):
            raise ValueError('Noncanonical arithmetic finish or padding')
        self.decoded_blocks+=1
        return pixels,{'tokens':len(ids),'payload_bytes':length,'rgb_tile_bytes':len(pixels),
                       'python_ids_with_ints_upper_bytes':sys.getsizeof(ids)+sum(map(sys.getsizeof,ids)),
                       'payload_plus_verified_payload_bytes':length+len(renewed[0]),
                       'block_offset':begin,'record_bytes':following-begin}


def write_rgb(reader, i, output, known_hash):
    partial=output.with_suffix('.partial')
    sink=panel.base.PixelSink(partial,'stream')
    maximum={}
    positions=0
    try:
        for j,(y,x) in enumerate(PLACES):
            pixels,storage=reader.read_block(i,j)
            positions+=storage['tokens']
            raw=np.frombuffer(pixels,dtype=np.uint8)
            rgb=mosaic.unscan(raw,TILE,TILE)
            sink.put(y,x,rgb)
            storage['extra_unscan_rgb_bytes']=0 if np.shares_memory(raw,rgb) else rgb.nbytes
            for k,v in storage.items():
                if k not in ('block_offset','tokens'):
                    maximum[k]=max(v,maximum.get(k,0))
        sink.finish()
        if digest(partial)!=known_hash:
            raise ValueError('Tiled frame differs from frozen RGB8')
        partial.replace(output)
    finally:
        if not sink.file.closed:
            sink.file.close()
        if partial.exists():
            partial.unlink()
    return {'index':i,'rgb_sha256':digest(output),'geometry':[SIDE,SIDE,3],
            'tokens':positions,'decode_work_by_buffer':maximum,'output_frame_queue_bytes':sink.canvas_bytes}


def mutate_file(path,out,offset=None,replace=None,truncate=False):
    copyfile(path,out)
    with out.open('r+b') as f:
        if truncate:
            f.seek(-1,2)
            f.truncate()
        else:
            f.seek(offset)
            f.write(replace)
    return out


def verify_restarts(out,arm,side):
    file=out/f'{arm}-n8.mse'
    with file.open('rb') as f:
        reader=Sequence(f,side)
        trials=[]
        for i,j in RESTARTS:
            start,_,offsets=reader.directory(i)
            offset=start+int(offsets[j])
            pixels,stats=reader.read_block(i,j,offset=offset)
            y,x=PLACES[j]
            with image(SOURCE/'inputs'/f'{i:02}'/'source.rgb') as rgb:
                try:
                    expected=mosaic.scan(rgb[y:y+TILE,x:x+TILE]).tobytes()
                finally:
                    del rgb
            assert pixels==expected
            trials.append({'frame':i,'block':j,'offset':offset,'pixels_sha256':sha256(pixels).hexdigest(),
                           'tokens':stats['tokens']})
        frame0=reader.starts[0]
        first=frame0+FRAME_META
        f.seek(first)
        first_length,_,_=RECORD.unpack(exact(f,RECORD.size))
        f.seek(first+8)
        crc0=exact(f,4)
        f.seek(first+RECORD.size)
        first_payload=exact(f,first_length)
    fixtures=out/'fixtures'
    fixtures.mkdir(exist_ok=True)
    bad_crc=mutate_file(file,fixtures/f'{arm}-crc.mse',first+8,bytes([crc0[0]^1])+crc0[1:])
    bad_payload=mutate_file(file,fixtures/f'{arm}-payload.mse',first+RECORD.size,bytes([first_payload[0]^128]))
    bad_dir=mutate_file(file,fixtures/f'{arm}-directory.mse',frame0+FRAME.size+TILE_OFFSET.size,TILE_OFFSET.pack(FRAME_META))
    short=mutate_file(file,fixtures/f'{arm}-short.mse',truncate=True)
    options=[('crc',bad_crc,0,0,side,None),('payload',bad_payload,0,0,side,None),
             ('directory',bad_dir,0,1,side,None),
             ('last_truncated',short,7,255,side,None),('inside_payload',file,0,0,side,first+RECORD.size+1),
             ('altered_side',file,0,0,side[:-1]+bytes([side[-1]^1]),None),('block_past_end',file,0,256,side,None)]
    rejected={}
    for label,path,i,j,packet,offset in options:
        with path.open('rb') as source:
            try:
                Sequence(source,packet).read_block(i,j,offset=offset)
            except ValueError as error:
                rejected[label]=str(error)
            else:
                raise AssertionError(f'Accepted invalid {label}')
    with short.open('rb') as f:
        cut=Sequence(f,side)
        early,_=cut.read_block(0,83)
        target=fixtures/f'{arm}-must-not-publish.rgb'
        try:
            write_rgb(cut,7,target,read(SOURCE/'manifest.json')['frozen'][7]['source_rgb_sha256'])
        except ValueError as error:
            rejected['last_truncated_stream_publication']=str(error)
        else:
            raise AssertionError('Published a physically truncated frame')
        assert not target.exists() and not target.with_suffix('.partial').exists()
    assert sha256(early).hexdigest()==trials[2]['pixels_sha256']
    return {'random_access':trials,'rejected':rejected,'intact_earlier_block_can_be_read_after_later_truncation':True}


def decode(out,arm):
    orig=read(SOURCE/'manifest.json')['frozen']
    side=(out/f'{arm}-prev.side').read_bytes()
    results={}
    for n in N:
        folder=out/f'{arm}-n{n}-rgb'
        folder.mkdir()
        with (out/f'{arm}-n{n}.mse').open('rb') as f:
            reader=Sequence(f,side)
            assert reader.n==n
            array=reader.model.cdf.array
            usage={'cdf_actual_allocated_bytes':array.nbytes,
                   'cdf_active_logical_subarray_bytes':array[:,:reader.model.vocab+1].nbytes,
                   'history_actual_allocated_bytes':reader.model.cdf.history.nbytes,
                   'dictionary_python_bytes':sys.getsizeof(reader.words)+sum(map(sys.getsizeof,reader.words)),
                   'single_frame_block_directory_bytes':BLOCKS*TILE_OFFSET.size,
                   'sequence_frame_offsets_bytes':n*FRAME_OFFSET.size}
            rows=[]
            for binding in orig[:n]:
                i=binding['index']
                rows.append(write_rgb(reader,i,folder/f'{i:02}.rgb',binding['source_rgb_sha256']))
            assert reader.decoded_blocks==n*BLOCKS
            results[str(n)]={'frames':rows,'known_table_storage':usage,'decoded_blocks':reader.decoded_blocks}
        print(arm,'decoded independently open prefix',n, flush=True)
    checks=verify_restarts(out,arm,side)
    save(out/f'{arm}-decode.json',{'prefixes':results,'fixtures':checks,'arm':arm})


def launch(out,phase):
    commands=out/'commands'
    commands.mkdir(exist_ok=True)
    for arm in ARMS:
        headroom=psutil.virtual_memory().available
        if headroom < panel.base.MEMORY_GATE or psutil.disk_usage(str(out)).free < 250*2**20:
            raise RuntimeError('Insufficient host headroom for bounded CPU sequence')
        name=f'{phase}-{arm}'
        command=[sys.executable,'-B','-X','utf8','-u',str(Path(__file__)),'--out',str(out),'--worker',name]
        receipt={'argv':command,'started_utc':panel.base.utc(),'host_available_at_start_bytes':headroom}
        try:
            with (commands/f'{name}.log').open('xb') as log:
                receipt['exit_code']=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
        except subprocess.TimeoutExpired:
            receipt.update({'exit_code':124,'note':'isolated subprocess timed out and was reaped'})
        receipt['finished_utc']=panel.base.utc()
        save(commands/f'{name}.json',receipt)
        print(name,receipt['exit_code'],flush=True)
        if receipt['exit_code']:
            raise RuntimeError(f'Failed {name}; see log and receipt')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    either=parser.add_mutually_exclusive_group(required=True)
    either.add_argument('--phase',choices=('encode','decode'))
    either.add_argument('--worker',choices=[f'{phase}-{arm}' for phase in ('encode','decode') for arm in ARMS])
    args=parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    if args.worker:
        phase,arm=args.worker.split('-')
        (encode if phase=='encode' else decode)(args.out,arm)
    else:
        args.out.mkdir(exist_ok=True)
        launch(args.out,args.phase)
