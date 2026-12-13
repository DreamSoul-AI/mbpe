"""Compare frozen MED representations with a decoder-visible spatial context."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter
import zlib

import numpy as np
import psutil

import cifar10_med_residual_codec as med
import cifar10_mosaic_entropy as wire
from cifar10_mosaic_codecs import hash_array, offset_inverse, save_json


ROOT = Path('tmp/2026-12-10-cifar-med-spatial-context')
OLD = med.ROOT / 'run-r01'
ARMS = ('raw', 'med', 'med_bpe')
BANDS = {'main': (8, 24, 64), 'coarse': (24,)}
ALPHA = 32


def now():
    return datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=8)
def pixel_order(h, w):
    if h % 2 or w % 2:
        raise ValueError('Scan requires even region sides')
    return tuple((y + dy) * w + x + dx for y in range(0, h, 2) for x in range(0, w, 2)
                 for dy in range(2) for dx in range(2))


class Clock:
    def __init__(self, h, w, transform, bands):
        self.order = pixel_order(h, w)
        self.width, self.transform, self.bands = w, transform, bands
        self.rgb = bytearray(3 * h * w)
        self.grid = None if transform == 'raw' else bytearray(len(self.rgb))
        self.cursor = 0

    def context(self):
        if self.cursor >= len(self.rgb):
            raise ValueError('Read after region end')
        pixel = self.order[self.cursor // 3]
        if pixel < self.width or not pixel % self.width:
            return 0
        left = self.rgb[3 * (pixel - 1) + 1]
        up = self.rgb[3 * (pixel - self.width) + 1]
        gap = abs(left - up)
        return 1 + sum(gap >= band for band in self.bands)

    def advance(self, word):
        if not word or self.cursor + len(word) > len(self.rgb):
            raise ValueError('Word crosses region end')
        w = self.width
        for value in word:
            step, channel = divmod(self.cursor, 3)
            pixel = self.order[step]
            start = 3 * pixel
            at = start + channel
            if self.grid is None:
                self.rgb[at] = value
            else:
                grid = self.grid
                if pixel % w:
                    left = grid[at - 3]
                    prediction = left
                    if pixel >= w:
                        up = grid[at - 3 * w]
                        plane = left + up - grid[at - 3 * (w + 1)]
                        prediction = max(min(left, up), min(max(left, up), plane))
                    value = (value + prediction) & 255
                grid[at] = value
                if channel == 2:
                    g = grid[start]
                    self.rgb[start:start+3] = bytes(((g + grid[start+1]) & 255, g, (g + value) & 255))
            self.cursor += 1

    def finish(self):
        if self.cursor != len(self.rgb):
            raise ValueError('Incomplete region')
        return bytes(self.rgb)


class ClockCDF:
    """Adapt the existing integer coder, which signals the previously committed ID."""

    def __init__(self, rows, words, shape, arm, bands):
        self.rows, self.words = rows, words
        self.vocab = len(words)
        self.clock = Clock(*shape, arm.split('_')[0], bands)
        self.contexts = []
        self.cdf = self

    def __getitem__(self, previous):
        if self.contexts:
            if not 0 <= previous < self.vocab:
                raise ValueError('Unexpected reset inside a region')
            self.clock.advance(self.words[previous])
        elif previous != self.vocab:
            raise ValueError('Missing initial reset')
        context = self.clock.context()
        self.contexts.append(context)
        return self.rows[context]

    def finish(self, tokens):
        if not len(tokens) or len(tokens) != len(self.contexts):
            raise ValueError('Incomplete token/context trace')
        self.clock.advance(self.words[int(tokens[-1])])
        return self.clock.finish()


def contexts(ids, words, image, arm, bands):
    clock = Clock(*image.shape[:2], arm.split('_')[0], bands)
    values = []
    for token in ids:
        values.append(clock.context())
        clock.advance(words[token])
    assert clock.finish() == image.tobytes()
    return np.asarray(values, dtype=np.int64)


def fit_rows(counts):
    marginal = med.Static512.fit(counts.sum(axis=0)).freq.astype(np.int64)
    return np.stack([med.Static512.fit(row * wire.TOTAL + ALPHA*marginal-1).freq if row.any() else marginal
                     for row in counts]).astype('<u2')


def open_side(packet, arm):
    if len(packet) < wire.SIDE.size:
        raise ValueError('Missing side header')
    magic, kind, frequency, dictionary = wire.SIDE.unpack_from(packet)
    if (magic != b'MSC1' or kind != med.ARMS.index(arm) or not frequency
            or wire.SIDE.size + frequency + dictionary != len(packet) or bool(dictionary) != arm.endswith('_bpe')):
        raise ValueError('Invalid spatial side framing')
    limit = wire.SIDE.size + frequency
    try:
        freqs = zlib.decompress(packet[wire.SIDE.size:limit])
    except zlib.error as exc:
        raise ValueError('Invalid frequency payload') from exc
    words, _ = wire.ac.read_dictionary(packet[limit:])
    vocab = 512 if dictionary else 256
    if not freqs or freqs[0] not in (3, 5) or len(words) != vocab or len(freqs) != 1 + 2 * freqs[0] * vocab:
        raise ValueError('Invalid context capacity')
    counts = np.frombuffer(freqs, dtype='<u2', offset=1).reshape(freqs[0], vocab)
    if np.any(counts == 0) or np.any(counts.sum(axis=1) != wire.TOTAL):
        raise ValueError('Invalid context frequency')
    cdf = np.pad(np.cumsum(counts, axis=1, dtype=np.int64), ((0, 0), (1, 0)))
    bands = BANDS['main' if freqs[0] == 5 else 'coarse']
    return cdf, words, bands, frequency, dictionary


def file_records(packet, side, arm, magic):
    stream = BytesIO(packet)
    sign, h, w, mode, kind, count, digest = wire.HEADER.unpack(wire.read_exact(stream, wire.HEADER.size))
    if sign != magic or h != w or h not in med.SIDES or mode >= len(med.MODES) or kind != med.ARMS.index(arm):
        raise ValueError('Invalid frame header')
    selected = wire.read_exact(stream, count) if count else side
    if selected is None or sha256(selected).digest() != digest:
        raise ValueError('Missing or altered side')
    for y, x, rh, rw in med.frame_regions(h, w, med.MODES[mode]):
        size, bits, crc = wire.RECORD.unpack(wire.read_exact(stream, wire.RECORD.size))
        if not 0 < bits <= 24 * rh * rw * 3 or size != (bits + 7) // 8:
            raise ValueError('Invalid arithmetic record length')
        blob = wire.read_exact(stream, size)
        if blob[-1] & ((1 << (size*8-bits)) - 1):
            raise ValueError('Nonzero arithmetic padding')
        yield (y, x, rh, rw), selected, (blob, bits, crc)
    if stream.read(1):
        raise ValueError('Trailing frame bytes')


def original(stem, side, arm, receipt):
    paths = [OLD / 'objects' / (stem + '-' + arm + '.' + ext) for ext in ('shared', 'standalone')]
    blob, embedded = (p.read_bytes() for p in paths)
    for packet, name in zip((blob, embedded), ('shared', 'standalone'), strict=True):
        info = receipt['files'][name]
        assert sha256(packet).hexdigest() == info['sha256'] and len(packet) == info['bytes']
    assert embedded[wire.HEADER.size:] == side + blob[wire.HEADER.size:]
    model, words = med.open_side(side, med.ARMS.index(arm))
    regions, details = [], []
    for (y, x, h, w), _, (payload, bits, crc) in file_records(blob, side, arm, b'MED1'):
        expanded, ids = wire.ac.arithmetic_decode(payload, model, words, h*w*3)
        rgb = med.restore(offset_inverse(np.frombuffer(expanded, dtype=np.uint8), h, w), arm.split('_')[0])
        assert zlib.crc32(rgb.tobytes()) == crc
        rows = np.asarray(ids, dtype=np.int64)
        regions.append(((y, x), rgb, rows, expanded))
        details.append({'payload_bytes':len(payload), 'arithmetic_bits':bits, 'tokens':len(rows), 'bytes':len(expanded)})
    assert [{k: d[k] for k in details[0]} for d in receipt['records']] == details
    size = sum(r['payload_bytes'] + wire.RECORD.size for r in details)
    assert len(blob) == wire.HEADER.size + size
    return regions, {'shared_bytes':len(blob), 'standalone_bytes':len(embedded), 'side_bytes':len(side), 'records':details}


def load_case(stem, role, index, reports, sides, vocabulary):
    records, zero = {}, {}
    for arm in ARMS:
        output = reports['outputs'][arm]
        receipt = output[role][index] if role != 'mosaic' else output[role][str(index)][stem.split('-')[-1]]
        records[arm], zero[arm] = original(stem, sides[arm], arm, receipt)
    size = index if role == 'mosaic' else 32
    image = np.empty((size, size, 3), dtype=np.uint8)
    for raw, single, bpe in zip(*(records[arm] for arm in ARMS), strict=True):
        (y, x), rgb, _, _ = raw
        assert (y, x) == single[0] == bpe[0]
        assert rgb.tobytes() == single[1].tobytes() == bpe[1].tobytes() and single[3] == bpe[3]
        h, w, _ = rgb.shape
        image[y:y+h, x:x+w] = rgb
        native = med.normal_ids([np.frombuffer(bpe[3], dtype=np.uint8)], vocabulary)[0]
        np.testing.assert_array_equal(native, bpe[2])
    for arm in ARMS:
        output = reports['outputs'][arm][role]
        receipt = output[index] if role != 'mosaic' else output[str(index)][stem.split('-')[-1]]
        assert receipt['image_sha256'] == hash_array(image)
    return records, zero, hash_array(image)


def encode_case(out, stem, regions, arm, mode, side, cdf, words, bands):
    size = int(stem.split('-')[1]) if stem.startswith('mosaic') else 32
    body, details = bytearray(), []
    for _, rgb, ids, _ in regions:
        encoder = ClockCDF(cdf, words, rgb.shape[:2], arm, bands)
        payload, bits = wire.ac.arithmetic_encode(ids, encoder)
        assert encoder.finish(ids) == rgb.tobytes()
        contexts = np.asarray(encoder.contexts)
        p = cdf[contexts, ids+1] - cdf[contexts, ids]
        body.extend(wire.RECORD.pack(len(payload), bits, zlib.crc32(rgb.tobytes())))
        body.extend(payload)
        details.append({'tokens':len(ids), 'bytes':rgb.size, 'nll_bits':float(np.log2(wire.TOTAL/p).sum()), 'arithmetic_bits':bits,
                        'payload_bytes':len(payload), 'context_counts':np.bincount(contexts, minlength=len(cdf)).tolist()})
    files = {}
    for name, carried in (('shared', b''), ('standalone', side)):
        path = out / (stem + '-' + arm + '.' + name)
        with path.open('xb') as fd:
            fd.write(wire.HEADER.pack(b'MDC1', size, size, med.MODES.index(mode), med.ARMS.index(arm),
                                      len(carried), sha256(side).digest()))
            fd.write(carried)
            fd.write(body)
        wire_regions = file_records(path.read_bytes(), None if carried else side, arm, b'MDC1')
        for expected, detail, ((y, x, h, w), chosen, (payload, bits, crc)) in zip(regions, details, wire_regions, strict=True):
            input_cdf, input_words, input_bands, _, _ = open_side(chosen, arm)
            decoder = ClockCDF(input_cdf, input_words, (h, w), arm, input_bands)
            expanded, tokens = wire.ac.arithmetic_decode(payload, decoder, input_words, h*w*3)
            restored = decoder.finish(tokens)
            assert (y, x) == expected[0] and restored == expected[1].tobytes()
            assert tokens == expected[2].tolist() and expanded == expected[3]
            assert zlib.crc32(restored) == crc and bits == detail['arithmetic_bits']
            assert np.bincount(decoder.contexts, minlength=len(cdf)).tolist() == detail['context_counts']
        files[name] = {'bytes':path.stat().st_size, 'sha256':wire.sha(path)}
    assert files['standalone']['bytes'] - files['shared']['bytes'] == len(side)
    return {'shared_bytes':files['shared']['bytes'], 'standalone_bytes':files['standalone']['bytes'],
            'side_bytes':len(side), 'files':files, 'records':details}


def fit_models(out, fit, context_name, old_sides):
    spec, counts_receipt = {}, {}
    bands = BANDS[context_name]
    (out / 'objects').mkdir(parents=True)
    for arm in ARMS:
        old_model, words = med.open_side(old_sides[arm], med.ARMS.index(arm))
        counts = np.zeros((len(bands)+2, len(words)), dtype=np.int64)
        for records, _, _ in fit:
            _, rgb, ids, _ = records[arm][0]
            np.add.at(counts, (contexts(ids, words, rgb, arm, bands), ids), 1)
        np.testing.assert_array_equal(med.Static512.fit(counts.sum(0)).freq, old_model.freq)
        _, _, old_frequency, old_dictionary = wire.SIDE.unpack_from(old_sides[arm])
        dictionary = old_sides[arm][wire.SIDE.size + old_frequency:]
        assert len(dictionary) == old_dictionary
        rows = fit_rows(counts)
        encoded = zlib.compress(bytes([len(rows)]) + rows.tobytes(), 9)
        side = wire.SIDE.pack(b'MSC1', med.ARMS.index(arm), len(encoded), len(dictionary)) + encoded + dictionary
        path = out / (arm + '.side')
        path.write_bytes(side)
        cdf, decoded, labels, _, _ = open_side(path.read_bytes(), arm)
        assert decoded == words and labels == bands
        np.testing.assert_array_equal(np.diff(cdf, axis=1), rows)
        spec[arm] = (side, cdf, words, bands)
        counts_receipt[arm] = {'side_sha256':wire.sha(path), 'row_counts':counts.sum(1).tolist(),
                               'counts_sha256':sha256(counts.astype('<i8').tobytes()).hexdigest(),
                               'table_bytes':len(encoded), 'dictionary_bytes':len(dictionary)}
    return spec, counts_receipt


def positions(items, schedule):
    widths = np.asarray([sum(r['tokens'] for r in o['records']) for o in items])
    paid = int(2*widths[schedule].max(axis=1).sum())
    active = int(widths[schedule].sum())
    return {'paid':paid, 'active':active, 'padding':paid-active, 'unique_image_positions':int(widths.sum())}


def totals(items, arm):
    panel = [row[arm] for row in items]
    records = [r for p in panel for r in p['records']]
    result = {key:sum(p[key] for p in panel) for key in ('shared_bytes','standalone_bytes')}
    side = panel[0]['side_bytes']
    lengths = [r['tokens'] for r in records]
    batch = [sum(r['tokens'] for r in p['records']) for p in panel] if len(panel)>1 else lengths
    paid = sum(2*max(batch[i:i+2]) if i+1<len(batch) else batch[i] for i in range(0,len(batch),2))
    result.update({'payload_bytes':sum(r['payload_bytes'] for r in records),
        'arithmetic_bits':sum(r['arithmetic_bits'] for r in records), 'side_bytes':side,
        'shared_plus_side_bytes':result['shared_bytes']+side, 'tokens':sum(lengths), 'paid_b2':paid,
        'record_count':len(records), 'original_rgb8_bytes':sum(r['bytes'] for r in records)})
    result['frame_and_record_header_bytes'] = result['shared_bytes']-result['payload_bytes']
    return result


def report_panel(panels):
    return {name:{arm:totals(cases, arm) for arm in ARMS} for name,cases in panels.items()}


def controls():
    rng = np.random.default_rng(291210146)
    image = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    order = pixel_order(8, 8)
    bands = BANDS['main']
    oracle = []
    rank = {int(p):i for i,p in enumerate(order)}
    for p in order:
        y, x = divmod(p, 8)
        if y and x:
            assert max(rank[p-1], rank[p-8], rank[p-9]) < rank[p]
            d = abs(int(image[y,x-1,1])-int(image[y-1,x,1]))
            oracle.append(1 + sum(d >= b for b in bands))
        else:
            oracle.append(0)
    mixed_width = [2, 5, 7, 1] * 12 + [12]
    assert sum(mixed_width) == image.size
    starts = np.r_[0,np.cumsum(mixed_width)[:-1]]
    for arm in ('raw','med'):
        expanded = med.scan(med.residual(image, arm)).tobytes()
        for widths in ([1]*image.size, mixed_width):
            clock = Clock(8, 8, arm, bands)
            for width in widths:
                at = clock.cursor
                assert clock.context() == oracle[at//3]
                clock.advance(expanded[at:at+width])
            assert clock.finish() == image.tobytes()
        changed = bytearray(expanded)
        cut = int(starts[len(starts)//2])
        changed[cut:] = bytes(v ^ 255 for v in changed[cut:])
        a,b = (Clock(8,8,arm,bands) for _ in range(2))
        a.advance(expanded[:cut])
        b.advance(changed[:cut])
        assert a.context() == b.context()
    a, b = image.copy(), image.copy()
    b[:, :4] ^= 255
    for br in (a[:4,4:], b[:4,4:]):
        clock = Clock(4,4,'med',bands)
        assert clock.context() == 0
        clock.advance(med.scan(med.residual(br, 'med')).tobytes())
        assert clock.finish() == a[:4,4:].tobytes()
    return {'causal_topology':True, 'word_crossings':len(mixed_width), 'suffix_invariance':True, 'region_reset':True}


def run(out):
    start, started = perf_counter(), now()
    out.mkdir(exist_ok=False)
    report = wire.read(OLD / 'report.json')
    roles = wire.read(OLD / 'locked-inputs.json')
    assert not report['formal_data_read'] and not roles['formal_data_read']
    assert len(set(roles['fit']+roles['dev'])) == 100 and len(roles['fit']) == 80 and len(roles['dev']) == 20
    old_sides = {arm:(OLD / (arm + '.side')).read_bytes() for arm in ARMS}
    for arm in ARMS:
        assert report['occurrences'][arm]['side_sha256'] == sha256(old_sides[arm]).hexdigest()
    v = OLD / 'med-bpe.json'
    assert len([digest for key,digest in roles['sources'].items() if key.endswith('med-bpe.json') and digest==wire.sha(v)]) == 1
    table = med.baseline.table(v)
    assert table[1] == med.open_side(old_sides['med_bpe'], med.ARMS.index('med_bpe'))[1]
    checked = controls()
    fit = [load_case(f'fit-{i:02d}-frame', 'fit', i, report, old_sides, table) for i in range(80)]
    assert [digest for _,_,digest in fit] == roles['fit']
    schedule = np.asarray(wire.read(med.OLD / 'protocol.json')['schedule'])
    fit_cost = {arm:positions([a[1][arm] for a in fit],schedule) for arm in ARMS}
    for arm, work in fit_cost.items():
        assert all(report['fit_b2'][arm][k] == work[k] for k in ('active','paid','padding'))
    models, model_receipts = {}, {}
    for name in BANDS:
        models[name], model_receipts[name] = fit_models(out / name, fit, name, old_sides)
    del fit
    lock = out / 'fit-lock.json'
    source = [Path(__file__), ROOT/'protocol.md', OLD/'report.json', OLD/'locked-inputs.json', v, med.OLD/'protocol.json']
    save_json(lock, {'created_utc':now(), 'fit':roles['fit'], 'expected_dev':roles['dev'], 'fit_b2':fit_cost,
                      'models':model_receipts, 'sources':{str(p):wire.sha(p) for p in source}, 'dev_pixels_open':False})
    print('Frozen fit-only side packets', wire.sha(lock), flush=True)
    panels = {n:{} for n in ('zero',*BANDS)}
    main_panels = {'dev':[(f'dev-{i:02d}-frame','dev',i,'frame') for i in range(20)]}
    main_panels.update({f'{size}-{mode}':[(f'mosaic-{size}-{mode}','mosaic',size,mode)]
                        for size in med.SIDES for mode in med.MODES})
    for label, cases in main_panels.items():
        for name in ('zero',*BANDS):
            if name == 'coarse' and label not in ('dev','256-frame','256-tile'):
                continue
            panels[name][label] = []
        for stem, role, i, mode in cases:
            records, old, image_sha = load_case(stem, role, i, report, old_sides, table)
            if role == 'dev':
                assert image_sha == roles['dev'][i]
            panels['zero'][label].append(old | {'image_sha256':image_sha})
            for name, model in models.items():
                if label not in panels[name]:
                    continue
                item = {arm:encode_case(out / name / 'objects', stem, records[arm], arm, mode, *model[arm]) for arm in ARMS}
                panels[name][label].append(item | {'image_sha256':image_sha})
        print('Verified panel', label, flush=True)
    summaries = {n:report_panel(sets) for n,sets in panels.items()}
    old, new = (panels[x]['dev'] for x in ('zero','main'))
    delta = np.array([(b['med']['shared_bytes']-b['med_bpe']['shared_bytes']) -
                      (a['med']['shared_bytes']-a['med_bpe']['shared_bytes']) for a,b in zip(old,new,strict=True)])
    boot = np.random.default_rng(291210146).integers(len(delta),size=(3999,len(delta)))
    ci = np.quantile(delta[boot].mean(1)*8/3072, (.025,.975)).tolist()
    dev = summaries['main']['dev']
    tile = summaries['main']['256-tile']
    file_gate = (dev['med_bpe']['shared_plus_side_bytes'] <= .95*dev['med']['shared_plus_side_bytes']
                 and tile['med_bpe']['standalone_bytes'] <= .95*tile['med']['standalone_bytes'])
    save_json(out/'report.json', {'started_utc':started, 'finished_utc':now(), 'seconds':perf_counter()-start,
             'fit_lock_sha256':wire.sha(lock), 'panels':panels, 'totals':summaries, 'controls':checked,
             'frame_interaction':{'sum_bytes':int(delta.sum()), 'bits_per_original_byte':float(delta.mean()*8/3072),
                                  'image_pair_ci95':ci, 'per_image_bytes':delta.tolist()},
             'file_gate':bool(file_gate), 'formal_or_sealed_accessed':False})
    print('DEV FRAME interaction',int(delta.sum()),'CI',ci,'file gate',bool(file_gate),flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    run(args.out)
