"""Measure bounded block sources and contrasting RGB8 sinks on 1, 4 and 8 frames."""

from argparse import ArgumentParser
from contextlib import contextmanager
import gc
import mmap
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock, Thread
from time import perf_counter
import weakref

import numpy as np
import psutil
import torch

import cifar10_mosaic512_memory as base


ROOT = Path('tmp/2026-12-11-cifar-mosaic512-sequence')
OLD = base.ROOT/'run-r01'
OFFSETS = ((0,0),(0,32),(32,0),(32,32),(-32,64),(0,0),(64,-32),(-64,-32))
MODES = ('stream','held')
SIDE,TILE,BYTES = base.SIDE,base.TILE,base.BYTES
ARMS = base.ARMS
prior = base.prior
read,save,sha = base.read,base.save,base.sha


@torch.inference_mode()
def prepare(out):
    source = OLD/'objects/input.npy'
    old = read(OLD/'manifest.json')
    assert not old['formal_or_dev_data_read'] and sha(source)==old['input_sha256']
    image = np.load(source,allow_pickle=False)
    assert image.shape==(SIDE,SIDE,3) and image.dtype==np.uint8
    codecs = {arm:prior.prior.codec_model(arm) for arm in ('vae','vq')}
    table = prior.bpe.table(base.TABLE)
    source_hashes = old['sources']
    for p in (base.TABLE,*prior.prior.CODECS.values()):
        assert sha(p)==source_hashes[str(p)]
    frozen = []
    for index,shift in enumerate(OFFSETS):
        obj = out/'inputs'/f'{index:02}'
        obj.mkdir(parents=True)
        rgb = np.roll(image,shift,axis=(0,1))
        raw_path = obj/'source.rgb'
        rgb.tofile(raw_path)
        bitstream = obj/'tile-reset.mbp'
        if shift==(0,0):
            bitstream.write_bytes((OLD/'objects/tile-reset.mbp').read_bytes())
        else:
            prior.write_stream(bitstream,rgb,table,'tile-reset')
        bindings = {'bpe':sha(bitstream)}
        native = {}
        for arm,model in codecs.items():
            latent_file = obj/f'{arm}.npy'
            whole = obj/f'{arm}-whole.rgb'
            if shift==(0,0):
                latent_file.write_bytes((OLD/'objects'/f'{arm}.npy').read_bytes())
                whole.write_bytes((OLD/f'{arm}-frame-r1/rgb8.rgb').read_bytes())
            else:
                codes = prior.encode_latent(model,arm,rgb)
                np.save(latent_file,codes.numpy(),allow_pickle=False)
                pixels = prior.prior.vq.codec.rgb8(prior.decode(model,arm,codes))[0].numpy()
                assert pixels.shape==(SIDE,SIDE,3)
                pixels.tofile(whole)
            bindings[arm] = sha(latent_file)
            native[arm] = sha(whole)
        frozen.append({'index':index,'shift':list(shift),'source_rgb_sha256':sha(raw_path),
                       'inputs':bindings,'whole_rgb_sha256':native})
    assert frozen[0]['inputs']==frozen[5]['inputs'] and frozen[0]['source_rgb_sha256']==frozen[5]['source_rgb_sha256']
    assert len({r['source_rgb_sha256'] for r in frozen})==7
    save(out/'manifest.json',{'protocol_sha256':sha(ROOT/'protocol.md'),'script_sha256':sha(Path(__file__)),
         'old_manifest_sha256':sha(OLD/'manifest.json'),'source_sha256':sha(source),'frozen':frozen,
         'assets':{str(p):sha(p) for p in (base.TABLE,*prior.prior.CODECS.values())},
         'old_tiled_rgb_sha256':{k:sha(OLD/f'{k}-stream-r1/rgb8.rgb') for k in ARMS},
         'fit_identities':old['fit_identities'],'formal_or_dev_data_read':False})


class Peak:
    """Keep online high-water marks, with no time-series buffer in the decoder."""
    def __init__(self):
        self.process = psutil.Process()
        self.stop = Event()
        self.thread = Thread(target=self.poll,daemon=True)
        self.ready = base.memory(self.process)
        self.high = (self.ready['rss'],self.ready['private'])
        self.samples = 0
        self.lock = Lock()

    def snapshot(self):
        point = base.memory(self.process)
        with self.lock:
            self.high = max(self.high[0],point['rss']),max(self.high[1],point['private'])
        return point

    def poll(self):
        while not self.stop.wait(.003):
            self.snapshot()
            self.samples += 1

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()
        self.final = self.snapshot()

    def report(self):
        return {'pid':self.process.pid,'codec_ready':self.ready,'at_sequence_end':self.final,
                'decode_sample_count':self.samples,'phase_rss_high_bytes':self.high[0],
                'phase_private_high_bytes':self.high[1]}


class Injected(Exception):
    pass


class Outputs:
    def __init__(self,path,mode):
        self.path,self.mode = path,mode
        self.queue = []
        self.refs = []
        self.open_stream_files = 0
        self.closed_stream_files = 0
        self.frame_peaks = []
        self.placements = prior.coords(SIDE)

    @contextmanager
    def frame(self,index,fail):
        final = self.path/f'{index:02}.rgb'
        temp = final.with_suffix('.part')
        if self.mode=='stream':
            buffer = base.PixelSink(temp,'stream')
            self.open_stream_files += 1
        else:
            image = np.empty((SIDE,SIDE,3),dtype=np.uint8)
            self.refs.append(weakref.ref(image))
        touched = []
        pending = sum(a.nbytes for _,a in self.queue)
        self.frame_peaks.append(pending+(BYTES if self.mode=='held' else 0))

        def put(y,x,rgb):
            assert rgb.shape==(TILE,TILE,3) and rgb.dtype==np.uint8
            touched.append((y,x))
            if self.mode=='stream':
                buffer.put(y,x,rgb)
            else:
                image[y:y+TILE,x:x+TILE] = rgb
            if fail and len(touched)==1:
                raise Injected('after first actual block of frame 1')

        try:
            yield put
            assert touched==self.placements
            if self.mode=='stream':
                buffer.finish()
                temp.replace(final)
            else:
                self.queue.append((final,image))
        finally:
            if self.mode=='stream':
                if not buffer.file.closed:
                    buffer.file.close()
                assert buffer.file.closed
                self.open_stream_files -= 1
                self.closed_stream_files += 1
                if temp.exists():
                    temp.unlink()

    def flush(self):
        spans = sorted((a.ctypes.data,a.ctypes.data+a.nbytes) for _,a in self.queue)
        assert all(end <= next_start for (_,end),(next_start,_) in zip(spans,spans[1:]))
        for path,image in self.queue:
            temp = path.with_suffix('.part')
            try:
                with temp.open('xb') as handle:
                    image.tofile(handle)
                temp.replace(path)
            finally:
                if temp.exists():
                    temp.unlink()
        return spans

    def close(self):
        self.queue.clear()


class Codec:
    def __init__(self,arm):
        self.arm = arm
        self.resource = prior.bpe.table(base.TABLE) if arm=='bpe' else base.load_codec(arm)
        self.closed_inputs = 0
        self.live_inputs = 0
        self.closed_mappings = 0
        self.live_mappings = 0
        self.decoder_calls = 0
        self.reference = None if arm=='bpe' else weakref.ref(self.resource)
        self.original_parameters = self.parameters()

    def parameters(self):
        if self.arm=='bpe':
            return {'tokenizer_object':id(self.resource[0]),'remap_bytes':self.resource[2].nbytes}
        return {'locations':[p.data_ptr() for p in self.resource.parameters()],
                'bytes':prior.unique_bytes(*self.resource.parameters())}

    @contextmanager
    def opening(self,path):
        handle = path.open('rb')
        self.live_inputs += 1
        try:
            with handle:
                yield handle
        finally:
            assert handle.closed
            self.live_inputs -= 1
            self.closed_inputs += 1

    @contextmanager
    def latent(self,path):
        expected = ((1,16,128,128),np.dtype('<f4')) if self.arm=='vae' else ((1,128,128),np.dtype('<i8'))
        with self.opening(path) as handle:
            if np.lib.format.read_magic(handle)!=(1,0):
                raise ValueError('Unsupported NPY input')
            shape,order,dtype = np.lib.format.read_array_header_1_0(handle)
            offset = handle.tell()
            if (shape,dtype)!=expected or order or path.stat().st_size!=offset+int(np.prod(shape))*dtype.itemsize:
                raise ValueError('Unexpected 512 latent layout')
            mapping = mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ)
            self.live_mappings += 1
            try:
                with mapping:
                    array = np.ndarray(shape,dtype=dtype,buffer=mapping,offset=offset)
                    try:
                        yield array
                    finally:
                        del array
            finally:
                assert mapping.closed
                self.live_mappings -= 1
                self.closed_mappings += 1

    def bpe(self,path,put):
        tokenizer,_,remap,_ = self.resource
        peak = 0
        positions = 0
        with self.opening(path) as handle:
            header = prior.HEADER.unpack(handle.read(prior.HEADER.size))
            if header != (b'MBP1',SIDE,SIDE,prior.MODES.index('tile-reset'),prior.BITS):
                raise ValueError('Not the 512 tiled MBP1')
            for y,x in prior.coords(SIDE):
                count, = prior.COUNT.unpack(handle.read(prior.COUNT.size))
                if not 0 < count <= TILE*TILE*3:
                    raise ValueError('Invalid chunk count')
                payload = handle.read((count*prior.BITS+7)//8)
                ids = prior.unpack(payload,count)
                peak = max(peak,len(payload)+ids.nbytes)
                del payload
                if ids.max() >= len(remap):
                    raise ValueError('Invalid BPE ID')
                mapped = remap[ids]
                native = mapped.tolist()
                text, = base.native_text(tokenizer,[native])
                peak = max(peak,ids.nbytes+mapped.nbytes+sys.getsizeof(native)+sys.getsizeof(text))
                del native
                raw = base.unpack_text([text],TILE*TILE*3,256)[0]
                rgb = prior.unscan(raw,TILE,TILE)
                peak = max(peak,ids.nbytes+mapped.nbytes+sys.getsizeof(text)+raw.nbytes
                           +(0 if np.shares_memory(raw,rgb) else rgb.nbytes))
                positions += count
                self.decoder_calls += 1
                put(y,x,rgb)
                del rgb,raw,text,mapped,ids
            if handle.read(1):
                raise ValueError('Trailing BPE stream data')
        return {'codec_visible_bytes':peak,'positions':positions}

    def learned(self,path,put):
        stages = base.LiveStages(self.resource,EmptyCanvas())
        paid = 0
        try:
            with self.latent(path) as codes:
                try:
                    for y,x in prior.coords(SIDE):
                        a,b=y//4,x//4
                        t,l=max(a-2,0),max(b-2,0)
                        q,r=min(a+10,128),min(b+10,128)
                        part = torch.from_numpy(codes[...,t:q,l:r].copy())
                        stages.retained = (part,)
                        pixels = prior.decode(self.resource,self.arm,part)
                        assert pixels.shape==(1,3,4*(q-t),4*(r-l))
                        rgb = prior.prior.vq.codec.rgb8(pixels)[0].numpy()
                        yy,xx=(a-t)*4,(b-l)*4
                        self.decoder_calls += 1
                        paid += (q-t)*(r-l)
                        put(y,x,rgb[yy:yy+TILE,xx:xx+TILE])
                        stages.retained = ()
                        del pixels,rgb,part
                finally:
                    del codes
        finally:
            stages.retained = ()
            stages.close()
        high = max(stages.rows.values(), key=lambda x:x['known_cpu_tensor_bytes'])
        return {'codec_visible_bytes':high['known_cpu_tensor_bytes'],'positions':paid,'peak_layer':high}

    def frame(self,objects,put):
        assert self.parameters()==self.original_parameters
        begin = self.decoder_calls
        method = self.bpe if self.arm=='bpe' else self.learned
        name = 'tile-reset.mbp' if self.arm=='bpe' else f'{self.arm}.npy'
        stats = method(objects/name,put)
        assert self.parameters()==self.original_parameters
        return stats|{'decoder_calls':self.decoder_calls-begin}

    def close(self):
        self.resource = None


class EmptyCanvas:
    canvas_bytes = 0


@torch.inference_mode()
def run(out,job):
    arm,mode,frames,_ = job.split('-')
    failure = frames=='fault'
    frames = 2 if failure else int(frames[1:])
    target = out/job
    files = target/'frames'
    files.mkdir(parents=True)
    manifest = read(out/'manifest.json')
    codec = Codec(arm)
    output = Outputs(files,mode)
    rows = []
    spans = None
    observed_failure = False
    observer = Peak()

    def decode(binding):
        i = binding['index']
        with output.frame(i,fail=failure and i==1) as store:
            return codec.frame(out/'inputs'/f'{i:02}',store)

    with observer:
        try:
            for binding in manifest['frozen'][:frames]:
                i = binding['index']
                start = observer.snapshot()
                stats = decode(binding)
                stop = observer.snapshot()
                rows.append(stats|{'index':i,'queue_max_bytes_at_frame':output.frame_peaks[-1],
                                   'start_process':start,'end_process':stop})
            spans = output.flush()
        except Injected:
            if not failure:
                raise
            observed_failure = True
        finally:
            queue_before_release = len(output.queue)
            output.close()
            codec.close()
    gc.collect()
    paths = sorted(files.glob('*.rgb'))
    assert failure==observed_failure and not list(files.glob('*.part'))
    assert len(paths)==((1 if mode=='stream' else 0) if failure else frames)
    for row,path in zip(rows,paths):
        assert path.stat().st_size==BYTES
        row['rgb_sha256'] = sha(path)
    if paths:
        assert rows[0]['rgb_sha256']==manifest['old_tiled_rgb_sha256'][arm]
    assert not any(ref() is not None for ref in output.refs)
    assert codec.resource is None and (codec.reference is None or codec.reference() is None)
    assert codec.live_inputs==codec.live_mappings==output.open_stream_files==0
    assert codec.decoder_calls==(257 if failure else frames*256)
    if failure:
        assert codec.closed_inputs==2 and queue_before_release==(1 if mode=='held' else 0)
    save(target/'result.json',{'arm':arm,'sink':mode,'frames_requested':frames,'frames':rows,
         'process':observer.report(),'frame_count':len(paths),'total_decoder_calls':codec.decoder_calls,
         'max_explicit_output_queue_bytes':max(output.frame_peaks),'output_live_spans_at_publication':spans,
         'resource':codec.original_parameters,'assets_loaded_once':True,'fail_injected_seen':observed_failure,
         'injected_after_decoder_call':257 if failure else None,'closed_inputs':codec.closed_inputs,
         'input_handles_remaining':codec.live_inputs,'closed_stream_file_count':output.closed_stream_files,
         'closed_mappings':codec.closed_mappings,'live_mappings':codec.live_mappings,
         'outputs_queued_before_release':queue_before_release,'alive_output_arrays_after_release':0,
         'weights_or_table_released':True,'after_release_process':base.memory(observer.process)})


def launch(out,phase):
    receipts=out/'commands'
    receipts.mkdir(exist_ok=True)
    if psutil.disk_usage(str(out)).free < 512*2**20:
        raise RuntimeError('Less than 512 MiB available for independent retained RGB8 artifacts')
    if phase=='prepare':
        jobs=['prepare']
    elif phase=='measure':
        jobs = [f'{a}-{m}-n{n}-r{r}' for r in (1,2) for n in (1,4,8)
                for a in ARMS for m in (MODES if r==1 else MODES[::-1])]
    else:
        jobs=[f'{a}-{m}-fault-r1' for a in ARMS for m in MODES]
    for job in jobs:
        before=psutil.virtual_memory().available
        if before < base.MEMORY_GATE:
            raise RuntimeError(f'Protected host headroom exhausted before {job}: {before}')
        command=[sys.executable,'-B','-X','utf8','-u',str(Path(__file__)),'--out',str(out),'--worker',job]
        receipt={'command':command,'started_utc':base.utc(),'available_start_bytes':before}
        try:
            with (receipts/f'{job}.log').open('xb') as log:
                receipt['exit_code']=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=120).returncode
        except subprocess.TimeoutExpired:
            receipt.update({'exit_code':124,'reason':'host killed and reaped this child on timeout'})
        receipt['finished_utc']=base.utc()
        save(receipts/f'{job}.json',receipt)
        print(job,receipt['exit_code'],flush=True)
        if receipt['exit_code']:
            raise RuntimeError(f'Failed {job}; keep initial artifacts and inspect receipt')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--out',type=Path,required=True)
    sub=cli.add_mutually_exclusive_group(required=True)
    sub.add_argument('--phase',choices=('prepare','measure','fault'))
    sub.add_argument('--worker')
    args=cli.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.worker=='prepare':
        prepare(args.out)
    elif args.worker:
        run(args.out,args.worker)
    else:
        args.out.mkdir(exist_ok=True)
        launch(args.out,args.phase)
