"""Measure end-to-end decode storage on the single frozen 512-pixel mosaic."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
import subprocess
import sys
import weakref

import numpy as np
import psutil
import torch
from torch import nn

import cifar10_mosaic_codecs as prior
from rust_bpe_bytes import native_text, unpack_text


ROOT = Path('tmp/2026-12-11-cifar-mosaic512-memory')
PREVIOUS = prior.ROOT / 'run-r01'
SIDE, TILE = 512, prior.TILE
ARMS = ('bpe', 'vae', 'vq')
TABLE = prior.FIT80 / 'fit80-bpe.json'
BYTES = SIDE * SIDE * 3
MEMORY_GATE = 4 * 2**30
read, save, sha = prior.read, prior.save_json, prior.sha


def utc():
    return datetime.now(timezone.utc).isoformat()


def memory(process):
    data = process.memory_info()
    return {k: int(getattr(data, k)) for k in ('rss', 'private', 'peak_wset', 'peak_pagefile')}


class ProcessTrace:
    def __init__(self):
        self.process = psutil.Process()
        self.process.nice(psutil.IDLE_PRIORITY_CLASS)
        self.stopped = Event()
        self.samples = []
        self.events = {}
        self.thread = Thread(target=self.poll, daemon=True)

    def poll(self):
        while not self.stopped.wait(.003):
            record = memory(self.process)
            self.samples.append([perf_counter(), record['rss'], record['private']])

    def mark(self, name):
        self.events[name] = memory(self.process) | {'counter': perf_counter()}

    def start(self):
        self.mark('start_decode')
        self.thread.start()

    def finish(self):
        self.mark('final_rgb8_written')
        self.stopped.set()
        self.thread.join()
        start = self.events['start_decode']
        end = self.events['final_rgb8_written']
        rows = [[a, b, c] for a, b, c in self.samples if start['counter'] <= a <= end['counter']]
        return {'pid': self.process.pid, 'phase_marks': self.events, 'sample_period_requested_s': .003,
                'decode_sample_count': len(rows),
                'sampled_decode_rss_high_bytes': max([start['rss'], end['rss'], *(r[1] for r in rows)]),
                'sampled_decode_private_high_bytes': max([start['private'], end['private'], *(r[2] for r in rows)]),
                'samples': rows}


class PixelSink:
    def __init__(self, path, mode):
        self.canvas = np.empty((SIDE, SIDE, 3), dtype=np.uint8) if mode in ('tile', 'halo0') else None
        self.file = path.open('xb')
        self.coverage = set()
        if mode == 'stream':
            self.file.truncate(BYTES)

    @property
    def canvas_bytes(self):
        return 0 if self.canvas is None else self.canvas.nbytes

    def put(self, y, x, rgb):
        h, w = rgb.shape[:2]
        assert rgb.dtype == np.uint8 and rgb.shape[2] == 3 and h == w and h in (TILE, SIDE)
        tiles = {(v, u) for v in range(y, y+h, TILE) for u in range(x, x+w, TILE)}
        assert not self.coverage & tiles
        self.coverage |= tiles
        if self.canvas is not None:
            self.canvas[y:y+h, x:x+w] = rgb
        elif h == SIDE:
            rgb.tofile(self.file)
        else:
            for offset, row in enumerate(rgb):
                self.file.seek(((y+offset)*SIDE+x)*3)
                self.file.write(row.tobytes())

    def finish(self):
        assert self.coverage == set(prior.coords(SIDE))
        if self.canvas is not None:
            self.canvas.tofile(self.file)
        assert self.file.tell() <= BYTES
        self.file.close()


def load_codec(arm):
    model = prior.prior.codec_model(arm)
    # Model loading may transiently include encoder tensors. The steady decoder never retains them.
    model.encoder = nn.Identity()
    return model


@torch.inference_mode()
def prepare(out):
    objects = out / 'objects'
    objects.mkdir()
    frozen = read(prior.FROZEN)['roles']
    fit, diagnostic, role = prior.prior.vae.roles.image_roles(load_diagnostic=False)
    assert diagnostic is None and role['fit'] == frozen['fit'] and fit.shape == (80, 3072)
    old = read(PREVIOUS / 'manifest.json')
    old_report = read(PREVIOUS / 'report.json')
    permutation = np.random.default_rng(prior.LAYOUT_SEED).permutation(80)
    layout = np.full((SIDE//TILE, SIDE//TILE), -1, dtype=np.int32)
    layout[:8, :8] = np.array(old['layout'])
    np.testing.assert_array_equal(layout[:8, :8].ravel(), permutation[:64])
    layout[layout < 0] = np.resize(permutation, layout.size-64)
    tiles = np.stack([prior.prior.vae.roles.vq.unscan(fit[i]).transpose(1,2,0) for i in layout.ravel()])
    for image, index in zip(tiles, layout.ravel(), strict=True):
        assert prior.hash_array(image) == role['fit'][index]
        np.testing.assert_array_equal(prior.scan(image), fit[index])
    image = tiles.reshape(16,16,32,32,3).transpose(0,2,1,3,4).reshape(SIDE,SIDE,3)
    previous_image = np.load(PREVIOUS / 'objects/input-256.npy', allow_pickle=False)
    for side in (128, 256):
        np.testing.assert_array_equal(image[:side,:side], previous_image[:side,:side])
        assert prior.hash_array(image[:side,:side]) == old_report['sizes'][str(side)]['original_sha256']
    np.save(objects / 'input.npy', image, allow_pickle=False)
    table_receipt = read(prior.FIT80 / 'report.json')
    assert table_receipt['fit_identity'] == role['fit'] and sha(TABLE) == table_receipt['fit80_sha256']
    table = prior.bpe.table(TABLE)
    sources = {str(p): sha(p) for p in (Path(__file__), ROOT/'protocol.md', TABLE,
                                       PREVIOUS/'manifest.json', PREVIOUS/'report.json', prior.FROZEN)}
    assert sources[str(TABLE)] == old['sources'][str(TABLE)]
    payloads = {}
    for mode in ('frame', 'tile-reset'):
        path = objects / f'{mode}.mbp'
        chunks = prior.write_stream(path, image, table, mode)
        count = sum(c['token_count'] for c in chunks)
        meta = prior.HEADER.size + prior.COUNT.size*len(chunks)
        assert path.stat().st_size == meta+sum(c['payload_bytes'] for c in chunks)
        payloads[mode] = {'sha256': sha(path), 'file_bytes': path.stat().st_size, 'positions': count,
                          'metadata_bytes': meta, 'chunks': chunks}
    for arm, path in prior.prior.CODECS.items():
        assert sha(path) == old['sources'][str(path)]
        assert read(path.parent/'codec-protocol.json')['fit'] == role['fit']
        assert read(path.parent/'codec-report.json')['gate']
        model = prior.prior.codec_model(arm)
        codes = prior.encode_latent(model, arm, image)
        assert codes.shape == ((1,16,128,128) if arm == 'vae' else (1,128,128))
        assert torch.isfinite(codes).all()
        if arm == 'vq':
            assert codes.dtype == torch.int64 and int(codes.min()) >= 0 and int(codes.max()) < len(model.book)
        output = objects / f'{arm}.npy'
        np.save(output, codes.numpy(), allow_pickle=False)
        payloads[arm] = {'sha256': sha(output), 'file_bytes': output.stat().st_size, 'checkpoint_bytes': path.stat().st_size,
                         'raw_grid_storage_bytes': prior.storage_bytes(codes), 'shape': list(codes.shape),
                         'dtype': str(codes.dtype)}
        sources[str(path)] = sha(path)
    save(out/'manifest.json', {'layout': layout.tolist(), 'seed': prior.LAYOUT_SEED,
         'fit_identities': role['fit'], 'multiplicity': dict(Counter(map(int, layout.ravel()))),
         'sources': sources, 'payloads': payloads, 'dictionary_file_bytes': TABLE.stat().st_size,
         'input_sha256': sha(objects/'input.npy'), 'input_rgb_sha256': prior.hash_array(image),
         'formal_or_dev_data_read': False})


def decode_bpe(objects, mode, sink):
    tokenizer, _, remap, _ = prior.bpe.table(TABLE)
    path = objects / ('frame.mbp' if mode == 'frame' else 'tile-reset.mbp')
    trace = ProcessTrace()
    trace.mark('table_ready')
    edge = SIDE if mode == 'frame' else TILE
    trace.start()
    chunks = []
    with path.open('rb') as raw:
        expected = (b'MBP1', SIDE, SIDE, prior.MODES.index('frame' if edge == SIDE else 'tile-reset'), prior.BITS)
        if prior.HEADER.unpack(raw.read(prior.HEADER.size)) != expected:
            raise ValueError('Frame/header mismatch')
        for y,x in ([(0,0)] if edge == SIDE else prior.coords(SIDE)):
            count, = prior.COUNT.unpack(raw.read(prior.COUNT.size))
            if not 0 < count <= edge*edge*3:
                raise ValueError('Invalid token count for scheduled region')
            payload = raw.read((count*prior.BITS+7)//8)
            ids = prior.unpack(payload, count)
            unpack_live = len(payload) + ids.nbytes
            del payload
            if ids.max() >= len(remap):
                raise ValueError('Invalid dictionary ID')
            mapped = remap[ids]
            native_ids = mapped.tolist()
            python_list_bytes = sys.getsizeof(native_ids)
            text, = native_text(tokenizer, [native_ids])
            del native_ids
            decoded = unpack_text([text], edge*edge*3, 256)[0]
            rgb = prior.unscan(decoded, edge, edge)
            chunks.append({'yx': [y,x], 'positions': count, 'id_payload_plus_unpacked_bytes': unpack_live,
                           'unpacked_u16_bytes': ids.nbytes, 'native_index_numpy_bytes': mapped.nbytes,
                           'native_python_list_shallow_bytes': python_list_bytes,
                           'rust_fused_text_python_bytes': sys.getsizeof(text), 'decoded_u8_bytes': decoded.nbytes,
                           'rgb_u8_bytes': rgb.nbytes, 'rgb_separate_storage': not np.shares_memory(decoded,rgb)})
            sink.put(y, x, rgb)
            del rgb, decoded, text, mapped, ids
        if raw.read(1):
            raise ValueError('Trailing bytes')
    sink.finish()
    return {'chunks': chunks, 'remap_bytes': remap.nbytes, 'file_bytes': path.stat().st_size,
            'process': trace.finish(), 'output_canvas_bytes': sink.canvas_bytes}


class LiveStages:
    def __init__(self, module, sink):
        self.module, self.sink = module, sink
        self.weights = tuple(module.parameters())
        self.decoder_input = None
        self.retained = ()
        self.rows = {}
        self.handles = [module.decoder.register_forward_pre_hook(self.enter)]
        self.handles.extend(layer.register_forward_hook(self.hook(str(i))) for i, layer in enumerate(module.decoder))

    def enter(self, layer, inputs):
        self.decoder_input = weakref.ref(inputs[0])

    def hook(self, name):
        def capture(layer, inputs, output):
            inp, = inputs
            decoded_input = self.decoder_input()
            assert decoded_input is not None
            weights = prior.unique_bytes(*self.weights)
            local = prior.unique_bytes(inp, output)
            known = prior.unique_bytes(*self.retained, decoded_input, inp, output, *self.weights)
            row = {'layer': name, 'op': type(layer).__name__, 'input': list(inp.shape), 'output': list(output.shape),
                   'input_bytes': prior.storage_bytes(inp), 'output_bytes': prior.storage_bytes(output),
                   'local_live_bytes': local, 'decoder_input_bytes': prior.storage_bytes(decoded_input),
                   'params_bytes': weights, 'canvas_bytes': self.sink.canvas_bytes,
                   'known_cpu_tensor_bytes': known, 'known_host_bytes_at_hook': known+self.sink.canvas_bytes}
            if name not in self.rows or known > self.rows[name]['known_cpu_tensor_bytes']:
                self.rows[name] = row
        return capture

    def close(self):
        for handle in self.handles:
            handle.remove()


@torch.inference_mode()
def decode_learned(objects, arm, mode, sink):
    trace = ProcessTrace()
    trace.mark('before_weights')
    model = load_codec(arm)
    trace.mark('weights_ready')
    mapped = mode == 'stream'
    codes = np.load(objects/f'{arm}.npy', allow_pickle=False, mmap_mode='r' if mapped else None)
    entire = None if mapped else torch.from_numpy(codes)
    tracker = LiveStages(model, sink)
    geom = []
    trace.start()
    locations = [(0,0)] if mode == 'frame' else prior.coords(SIDE)
    halo = 0 if mode in ('frame','halo0') else 2
    tile_bytes = 0
    for y,x in locations:
        edge = SIDE if mode == 'frame' else TILE
        a,b = y//4,x//4
        top,left = max(a-halo,0),max(b-halo,0)
        bottom,right = min(a+edge//4+halo,SIDE//4),min(b+edge//4+halo,SIDE//4)
        window = (...,slice(top,bottom),slice(left,right))
        part = torch.from_numpy(codes[window].copy()) if mapped else entire[window].contiguous()
        tracker.retained = (part,) if mapped else (entire, part)
        pixels = prior.decode(model,arm,part)
        assert tuple(pixels.shape) == (1,3,4*(bottom-top),4*(right-left))
        rgb = prior.prior.vq.codec.rgb8(pixels)[0].numpy()
        v,u = (a-top)*4,(b-left)*4
        sink.put(y,x,rgb[v:v+edge,u:u+edge])
        geom.append({'yx':[y,x], 'latent_box':[top,left,bottom,right], 'latent_shape':list(part.shape),
                     'native_rgb_shape':list(rgb.shape)})
        tile_bytes = max(tile_bytes, prior.storage_bytes(part))
        del pixels, rgb, part
        tracker.retained = ()
    sink.finish()
    final = trace.finish()
    tracker.close()
    params = {'decoder': prior.unique_bytes(*model.decoder.parameters()), 'book': 0 if arm=='vae' else model.book.numel()*model.book.element_size()}
    return {'layers': tracker.rows, 'tiles': geom, 'process': final, 'parameter_bytes': params,
            'native_input_file_bytes': (objects/f'{arm}.npy').stat().st_size,
            'full_latent_tensor_bytes': 0 if mapped else prior.storage_bytes(entire), 'max_tile_input_tensor_bytes': tile_bytes,
            'mapped_input_bytes_logical': codes.nbytes if mapped else 0, 'output_canvas_bytes': sink.canvas_bytes}


@torch.inference_mode()
def allocator(out, arm, objects):
    from torch.profiler._memory_profiler import Action, MemoryProfileTimeline, _ACTION_TO_INDEX
    model = load_codec(arm)
    codes = torch.from_numpy(np.load(objects/f'{arm}.npy', allow_pickle=False))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True,
                                record_shapes=True, with_stack=True) as profile:
        pixels = prior.decode(model,arm,codes)
    trace_file = out/'allocator.raw.json'
    MemoryProfileTimeline(profile._memory_profile()).export_memory_timeline_raw(str(trace_file),'cpu')
    delta = peak = 0
    stamp = None
    active_actions = {_ACTION_TO_INDEX[Action.CREATE], _ACTION_TO_INDEX[Action.DESTROY]}
    for timestamp, action, bytes_changed, _ in read(trace_file):
        if action in active_actions:
            delta += bytes_changed
            if delta > peak:
                stamp, peak = timestamp, delta
    active = sorted({event.name() for event in profile.profiler.kineto_results.events()
                     if stamp is not None and event.start_ns() <= stamp <= event.end_ns()})
    rgb = prior.prior.vq.codec.rgb8(pixels)[0].numpy()
    assert rgb.shape == (SIDE,SIDE,3)
    return {'decode_incremental_peak_bytes': peak, 'peak_timestamp_ns': stamp, 'timeline_sha256': sha(trace_file),
            'operators_at_peak': active, 'rgb_sha256': prior.hash_array(rgb)}


def worker(out, name):
    arm, mode, _ = name.split('-')
    objects = out/'objects'
    work = out/name
    work.mkdir()
    if mode == 'allocator':
        result = allocator(work,arm,objects)
    else:
        path = work/'rgb8.rgb'
        sink = PixelSink(path,mode)
        result = decode_bpe(objects,mode,sink) if arm=='bpe' else decode_learned(objects,arm,mode,sink)
        assert path.stat().st_size == BYTES
        result.update({'rgb_geometry':[SIDE,SIDE,3], 'rgb_file_bytes':BYTES, 'rgb_sha256':sha(path)})
    save(work/'result.json', result|{'arm':arm,'mode':mode})


def launch(out, phase):
    logs = out/'commands'
    logs.mkdir(exist_ok=True)
    if phase == 'prepare':
        names = ['prepare']
    elif phase == 'measure':
        names = [f'{arm}-{mode}-r{r}' for r in (1,2) for arm in ARMS for mode in
                 (('frame','tile') if r==1 else ('tile','frame'))]
        names += [f'{arm}-halo0-r1' for arm in ('vae','vq')]
    else:
        names = [f'{arm}-stream-r1' for arm in ARMS]+[f'{arm}-allocator-r1' for arm in ('vae','vq')]
    for name in names:
        available = psutil.virtual_memory().available
        if available < MEMORY_GATE:
            raise RuntimeError(f'Insufficient available host memory: {available}')
        command = [sys.executable,'-B','-X','utf8','-u',str(Path(__file__)),'--out',str(out),'--worker',name]
        receipt = {'argv': command, 'started_utc': utc(), 'available_at_start_bytes':available}
        try:
            with (logs/f'{name}.log').open('xb') as log:
                receipt['exit_code'] = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=120).returncode
        except subprocess.TimeoutExpired:
            receipt.update({'exit_code':124,'reason':'timeout; subprocess.run killed and reaped child'})
        receipt['finished_utc'] = utc()
        save(logs/f'{name}.json',receipt)
        print(name, receipt['exit_code'], flush=True)
        if receipt['exit_code']:
            raise RuntimeError(f'Failed {name}; see receipt and log')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--phase',choices=('prepare','measure','supplement'))
    group.add_argument('--worker')
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.worker == 'prepare':
        prepare(args.out)
    elif args.worker:
        worker(args.out,args.worker)
    else:
        args.out.mkdir(exist_ok=True)
        launch(args.out,args.phase)
