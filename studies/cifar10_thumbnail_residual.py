"""Exact 2x2 integer-mean decomposition and signed residual codec evidence."""
from itertools import islice
from pathlib import Path
from struct import Struct
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer, models, trainers

import cifar10_bpe_conditional_code as ac
import cifar10_fm_thumbnail as coarse
from cifar10_fm_cost_ledger import batches, read, sha
from cifar10_fm_length_template import save
from cifar10_mosaic_entropy import StaticModel
from rust_bpe_bytes import native_text, pack_text


ROOT = Path('tmp/2026-12-12-cifar-thumbnail-detail')
OLD = coarse.ROOT / 'run-r02'
SEED = 291203
BASE = 511
MERGES = 1024
COARSE_WORK = 212 * coarse.WORK
REMAINING = 2**36 - COARSE_WORK
HEADER = Struct('<4sHH')


def split(images):
    means = coarse.pool(images)
    cells = np.stack([coarse.scan(images[:, y::2, x::2]) for y in range(2) for x in range(2)], axis=-1)
    cells = cells.astype(np.int32)
    return means, cells[..., 1:] - cells[..., :1] + 255


def pixels(means, ids):
    if ids.shape != (len(means), 768, 3) or ids.dtype.kind not in 'iu' or ids.min() < 0 or ids.max() >= BASE:
        raise ValueError('Expected three signed difference symbols per channel and block')
    delta = ids.astype(np.int32) - 255
    anchor = coarse.scan(means).astype(np.int32) - (delta.sum(-1) + 2) // 4
    return np.concatenate([anchor[..., None], anchor[..., None] + delta], -1)


def restore(means, ids):
    values = pixels(means, ids)
    if values.min() < 0 or values.max() > 255:
        raise ValueError('Residual exceeds RGB8 support')
    out = np.empty((len(means), 32, 32, 3), np.uint8)
    for j in range(4):
        out[:, j // 2::2, j % 2::2] = coarse.unscan(values[..., j])
    np.testing.assert_array_equal(coarse.pool(out), means)
    return out


def allowed(mean, prefix):
    """Test possible anchors after appending each candidate difference."""
    delta = np.arange(-255, 256, dtype=np.int32)[None]
    used = 2 + prefix.shape[1]
    target = 4 * mean.astype(np.int32)[:, None] - prefix.sum(1)[:, None] - delta
    low = np.maximum(-prefix.min(1, initial=0)[:, None], -delta)
    high = 255 - np.maximum(prefix.max(1, initial=0)[:, None], delta)
    # Unfilled pixels can supply every integer from zero through 255*(4-used).
    return (low <= high) & (used * low <= target + 1) & (used * high + 255 * (4 - used) >= target - 2)


class Table(StaticModel):
    """Use the existing integer add-one fit with variable alphabets."""
    def __init__(self, freq):
        self.freq = np.asarray(freq, dtype='<u2')
        self.vocab = len(freq)
        if self.vocab not in (256, BASE, BASE + MERGES) or not self.freq.all() or self.freq.sum() != 65536:
            raise ValueError('Invalid integer frequencies')
        row = np.r_[0, np.cumsum(self.freq, dtype=np.int64)]
        self.cdf = np.broadcast_to(row, (self.vocab + 1, len(row)))


def fit_book(out, flat):
    book = Tokenizer(models.BPE())
    alphabet = [chr(i + 256) for i in range(BASE)]
    trainer = trainers.BpeTrainer(vocab_size=BASE + MERGES, min_frequency=2,
                                  initial_alphabet=alphabet, show_progress=False)
    book.train_from_iterator(pack_text(flat[:80], BASE), trainer=trainer, length=80)
    path = out / 'book.json'
    book.save(str(path))
    book = Tokenizer.from_file(str(path))
    assert book.get_vocab_size() == BASE + MERGES
    assert all(book.id_to_token(i) == c for i, c in enumerate(alphabet))
    text = pack_text(flat, BASE)
    tokens = [row.ids for row in book.encode_batch(text, add_special_tokens=False)]
    # The byte helper's uint8 conversion would truncate values above 255.
    assert native_text(book, tokens) == text
    pairs = np.array([[book.token_to_id(s) for s in pair] for pair in read(path)['model']['merges']], dtype='<u2')
    assert pairs.shape == (MERGES, 2)
    return tokens, pairs.tobytes()


def load_side(path):
    data = path.read_bytes()
    magic, base, vocab = HEADER.unpack_from(data)
    if magic != b'TDR1' or base not in (256, BASE) or len(data) != HEADER.size + 2*vocab + 4*(vocab-base):
        raise ValueError('Malformed side asset')
    table = Table(np.frombuffer(data, '<u2', vocab, HEADER.size))
    words = [int(i).to_bytes(1 if base == 256 else 2, 'little') for i in range(base)]
    for left, right in np.frombuffer(data, '<u2', offset=HEADER.size + 2*vocab).reshape(-1, 2):
        if max(left, right) >= len(words):
            raise ValueError('Forward merge dependency')
        words.append(words[left] + words[right])
    return table, words


def charge(width, vocab):
    return 12 * int(width) * (14*24*3 + 24*24*3 + vocab*24)


def account(lengths, vocab):
    paid, total, count = 0, 0, 0
    for a, b in batches(SEED, 80):
        width = max(lengths[a], lengths[b])
        bill = charge(width, vocab)
        if abs(total + bill - REMAINING) >= abs(total - REMAINING):
            break
        paid += 2 * width
        total += bill
        count += 1
    return dict(updates=count, detail_training=total, combined_training=total+COARSE_WORK,
                paid_positions=paid, head_training=paid*6*24*vocab)


def write_stream(out, name, tokens, raw, base, pairs):
    vocab = base + len(pairs)//4
    model = Table.fit(np.bincount(np.concatenate(tokens[:80]), minlength=vocab))
    side = out / (name + '.table')
    side.write_bytes(HEADER.pack(b'TDR1', base, vocab) + model.freq.tobytes() + pairs)
    model, words = load_side(side)
    frames = []
    path = out / (name + '.frames')
    with path.open('xb') as fp:
        for i, row in enumerate(tokens):
            packet, bits = ac.frame_encode(row, model, raw[i].tobytes())
            frames.append(dict(index=i, tokens=len(row), bytes=len(packet), bits=bits, offset=fp.tell()))
            fp.write(packet)
    decoded = []
    for i, (data, ids) in enumerate(ac.frame_decode(path.read_bytes(), model, words, raw[0].nbytes)):
        np.testing.assert_array_equal(ids, tokens[i])
        decoded.append(np.frombuffer(data, raw.dtype))
    np.testing.assert_array_equal(decoded, raw)
    lengths = [len(t) for t in tokens]
    summary = dict(rows=frames, vocab=vocab, side_bytes=side.stat().st_size, dictionary_bytes=len(pairs),
                   header_bytes=ac.FRAME.size, sha256=sha(path), side_sha256=sha(side),
                   dev_bytes=sum(f['bytes'] for f in frames[80:]), dev_valid=sum(lengths[80:]),
                   dev_paid=sum(2*max(lengths[i], lengths[i+1]) for i in range(80, 100, 2)))
    if base == BASE:
        summary.update(account(lengths, vocab))
        summary['dev_train_flop'] = charge(summary['dev_paid']//2, vocab)
    return np.stack(decoded), summary


def prepare(out):
    start = perf_counter()
    meta = coarse.lock(OLD)
    images, reference, _, roles = coarse.truth()
    assert meta['fit'] == roles['fit'] and meta['reference'] == roles['seen_diagnostic']
    original = np.concatenate((images, reference))
    means, residual = split(original)
    np.testing.assert_array_equal(restore(means, residual), original)
    with np.load(OLD / 'truth.npz') as old:
        np.testing.assert_array_equal(means, np.concatenate([old['fit_small'], old['reference_small']]))
    samples, _ = coarse.source_samples(OLD, 212, meta['roster'])
    assert read(OLD/'train-212.json')['generator_training_flop'] == COARSE_WORK
    flat = residual.reshape(100, -1).astype('<u2')
    tokens, dictionary = fit_book(out, flat)
    small = coarse.scan(means)
    main, small_cost = write_stream(out, 'coarse', small, small, 256, b'')
    result = {'coarse': small_cost}
    for name, paths, pairs in [('atoms', flat, b''), ('bpe', tokens, dictionary)]:
        restored, result[name] = write_stream(out, name, paths, flat, BASE, pairs)
        np.testing.assert_array_equal(restore(coarse.unscan(main), restored.reshape(residual.shape)), original)
    for i in range(3):
        assert allowed(np.array([0, 255]), np.zeros((2, i), np.int32))[:, 255].all()
    try:
        restore(samples['small'], np.full((12, 768, 3), 510))
    except ValueError:
        pass
    else:
        raise AssertionError('Out-of-range block accepted')
    assert result['atoms']['updates'] >= 40
    assert abs(result['atoms']['combined_training'] / 2**36 - 1) <= .05
    np.savez_compressed(out/'inputs.npz', means=means, ids=residual, coarse=samples['small'])
    save(out/'lock.json', dict(protocol=sha(ROOT/'protocol.md'), ancestor=sha(OLD/'state-212.pt'),
        roster=meta['roster'], inputs=sha(out/'inputs.npz'), fit=roles['fit'], reference=roles['seen_diagnostic'],
        streams=result, seconds=perf_counter()-start))
    for key, value in result.items():
        print(key, {k:v for k,v in value.items() if k != 'rows'})
