"""Reversible input atoms for a finite, partially observed two-dimensional integer domain."""

from dataclasses import dataclass
from itertools import groupby
import json

from tokenizers import Tokenizer, models, trainers

from cifar10_bpe_usage_study import minimum_parser


HOLE, UNKNOWN, OBSERVED = range(3)
RUNS, TRITS, SPARSE = range(3)
MAX_AXIS = 96
MIN_VALUE, MAX_VALUE = -2**31, 2**31 - 1
MAX_DELTA = MAX_VALUE - MIN_VALUE
SMALL = 255
BASE = 2 * SMALL + 1
BUDGET = 256
PAD = -2**63
TILE = 4
GEOMETRY_HEADER = 4
LAYOUTS = ("row", "column", "tile-linear", "tile-local")
AXIS_LAYOUTS = ("column-left", "row-up")
BOUNDED_LAYOUT = "tile-local-reset"
AXIS_CAP = 16
AXIS_CAP_SUFFIX = "-cap16"
CAPPED_AXES = tuple(layout + AXIS_CAP_SUFFIX for layout in (*AXIS_LAYOUTS, "column", "row"))
ALPHABET = tuple(chr(0x4000 + offset) for offset in range(BASE))


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def area(height, width):
    if not integer(height, 0, MAX_AXIS) or not integer(width, 0, MAX_AXIS):
        raise ValueError("invalid two-dimensional bounds")
    return height * width


@dataclass(frozen=True)
class Grid:
    height: int
    width: int
    states: bytes
    values: tuple

    def __post_init__(self):
        if (type(self.states) is not bytes or len(self.states) != area(self.height, self.width)
                or any(state > OBSERVED for state in self.states)):
            raise ValueError("invalid three-state grid")
        if (type(self.values) is not tuple or len(self.values) != self.states.count(OBSERVED)
                or any(not integer(value, MIN_VALUE, MAX_VALUE) for value in self.values)):
            raise ValueError("the observed coordinates require exact signed 32-bit integers")


def geometry(states):
    runs = [(sum(1 for _ in run) - 1) * 3 + state for state, run in groupby(states)]
    packed = [sum(state * 3**offset for offset, state in enumerate(states[start:start + 5]))
              for start in range(0, len(states), 5)]
    sparse = [index * 2 + state - 1 for index, state in enumerate(states) if state != HOLE]
    options = (runs, packed, sparse)
    mode = min(range(len(options)), key=lambda option: len(options[option]))
    return mode, options[mode]


def read_geometry(size, mode, atoms):
    if not integer(mode, RUNS, SPARSE):
        raise ValueError("invalid geometry mode")
    states = bytearray()
    if mode == RUNS:
        previous = -1
        for value in atoms:
            if not integer(value, 0, 3 * size - 1):
                raise ValueError("invalid run atom")
            width, state = divmod(value, 3)
            if state == previous or len(states) + width + 1 > size:
                raise ValueError("run does not canonically cover the grid")
            states.extend([state] * (width + 1))
            previous = state
    elif mode == TRITS:
        if len(atoms) != (size + 4) // 5:
            raise ValueError("wrong packed mask size")
        for value in atoms:
            if not integer(value, 0, 3**5 - 1):
                raise ValueError("invalid packed mask atom")
            for _ in range(5):
                value, state = divmod(value, 3)
                states.append(state)
        if any(states[size:]):
            raise ValueError("nonzero mask padding")
        del states[size:]
    else:
        states = bytearray(size)
        previous = -1
        for value in atoms:
            if not integer(value, 0, 2 * size - 1):
                raise ValueError("out-of-bounds sparse coordinate")
            index, flag = divmod(value, 2)
            if index <= previous:
                raise ValueError("sparse mask coordinates must be unique and increasing")
            states[index] = flag + 1
            previous = index
    if len(states) != size or geometry(states) != (mode, list(atoms)):
        raise ValueError("noncanonical geometry or incomplete coverage")
    return bytes(states)


def routes(width, states, layout):
    if layout in CAPPED_AXES:
        ordered, depth = [], {}
        for index, parents in routes(width, states, layout.removesuffix(AXIS_CAP_SUFFIX)):
            if parents and depth[parents[0]] == AXIS_CAP:
                parents = ()
            depth[index] = 1 + (depth[parents[0]] if parents else 0)
            ordered.append((index, parents))
        return ordered
    if layout not in LAYOUTS + AXIS_LAYOUTS + (BOUNDED_LAYOUT,):
        raise ValueError("unknown layout")
    points = [index for index, state in enumerate(states) if state == OBSERVED]
    if layout in ("column", "column-left"):
        points.sort(key=lambda index: (index % width, index // width))
    elif layout.startswith("tile"):
        def tile_order(index):
            row, column = divmod(index, width)
            return row // TILE, column // TILE, row % TILE, column % TILE

        points.sort(key=tile_order)
    if layout in AXIS_LAYOUTS:
        ordered = []
        previous, seen = None, set()
        for index in points:
            row, column = divmod(index, width)
            if layout == "column-left":
                neighbor = index - 1 if column else -1
            else:
                neighbor = index - width if row else -1
            source = neighbor if neighbor in seen else previous
            ordered.append((index, () if source is None else (source,)))
            seen.add(index)
            previous = index
        return ordered
    if layout not in ("tile-local", BOUNDED_LAYOUT):
        return [(index, () if i == 0 else (points[i - 1],)) for i, index in enumerate(points)]
    bounded = layout == BOUNDED_LAYOUT
    ordered = []
    seen = set()
    for index in points:
        row, column = divmod(index, width)
        can_left = column > 0 and (not bounded or column % TILE != 0)
        can_up = row > 0 and (not bounded or row % TILE != 0)
        left = index - 1 if can_left else -1
        up = index - width if can_up else -1
        diagonal = up - 1 if can_left and can_up else -1
        if left in seen and up in seen and diagonal in seen:
            sources = left, up, diagonal
        else:
            sources = (left,) if left in seen else (up,) if up in seen else ()
        ordered.append((index, sources))
        seen.add(index)
    return ordered


def predict(sources, values):
    if len(sources) == 1:
        return values[sources[0]]
    left, up, diagonal = (values[index] for index in sources)
    return min(max(left, up), max(min(left, up), left + up - diagonal))


def differences(grid, order):
    values = dict(zip((i for i, state in enumerate(grid.states) if state == OBSERVED), grid.values, strict=True))
    anchors, deltas = [], []
    for index, sources in order:
        if sources:
            deltas.append(values[index] - predict(sources, values))
        else:
            anchors.append(values[index])
    return anchors, deltas


def residual_fragments(values):
    for is_base, run in groupby(values, key=lambda value: -SMALL <= value <= SMALL):
        if is_base:
            yield "".join(ALPHABET[value + SMALL] for value in run)
        else:
            yield from run


class Vocabulary:
    def __init__(self, rules):
        self.rules = tuple(tuple(pair) for pair in rules)
        if len(self.rules) > BUDGET:
            raise ValueError("vocabulary exceeds the fixed rule limit")
        words = list(ALPHABET)
        spellings = set(words)
        merges = []
        for token, pair in enumerate(self.rules, BASE):
            if len(pair) != 2 or any(not integer(index, 0, token - 1) for index in pair):
                raise ValueError("rules must reference two earlier vocabulary entries")
            left, right = (words[index] for index in pair)
            result = left + right
            if result in spellings or len(result) > MAX_AXIS**2:
                raise ValueError("duplicate or oversized vocabulary entry")
            words.append(result)
            spellings.add(result)
            merges.append((left, right))
        self.expansions = tuple(tuple(ord(char) - ord(ALPHABET[0]) - SMALL for char in word) for word in words)
        self.escape = len(words)
        self.minimum = minimum_parser(words)
        self.frequency = Tokenizer(models.BPE(dict(zip(words, range(len(words)), strict=True)), merges))

    @classmethod
    def fit(cls, grids, layout):
        def training():
            for grid in grids:
                _, values = differences(grid, routes(grid.width, grid.states, layout))
                yield from (fragment for fragment in residual_fragments(values) if type(fragment) is str)

        tokenizer = Tokenizer(models.BPE())
        tokenizer.train_from_iterator(training(), trainer=trainers.BpeTrainer(
            vocab_size=BASE + BUDGET, min_frequency=1, initial_alphabet=list(ALPHABET), show_progress=False))
        word_ids = dict(zip(ALPHABET, range(BASE), strict=True))
        fitted = json.loads(tokenizer.to_str())["model"]
        rules = []
        for left, right in fitted["merges"]:
            if left + right not in word_ids:
                rules.append((word_ids[left], word_ids[right]))
                word_ids[left + right] = len(word_ids)
        if len(rules) != BUDGET or word_ids.keys() != fitted["vocab"].keys():
            raise ValueError(f"frequency fitting reached {len(rules)} distinct merges of {BUDGET}")
        return cls(rules)

    def parse(self, deltas, kind):
        if kind not in ("minimum", "frequency"):
            raise ValueError("unknown token parser")
        parser = self.minimum if kind == "minimum" else self.frequency
        tokens, escapes = [], 0
        for fragment in residual_fragments(deltas):
            if type(fragment) is str:
                tokens.extend(parser.encode(fragment, add_special_tokens=False).ids)
            else:
                tokens.extend((self.escape, fragment))
                escapes += 1
        return tokens, escapes

    def expand(self, tokens, count):
        values = []
        source = iter(tokens)
        for token in source:
            if not integer(token, 0, self.escape):
                raise ValueError("invalid token atom")
            if token == self.escape:
                literal = next(source, None)
                if not integer(literal, -MAX_DELTA, MAX_DELTA) or abs(literal) <= SMALL:
                    raise ValueError("missing or noncanonical escaped residual")
                values.append(literal)
            else:
                values.extend(self.expansions[token])
            if len(values) > count:
                raise ValueError("tokens overfill observed residual coordinates")
        if len(values) != count:
            raise ValueError("tokens underfill observed residual coordinates")
        return values


def encode(grid, layout, vocabulary=None, *, parser="minimum"):
    mode, mask = geometry(grid.states)
    header = [grid.height, grid.width, mode, len(mask)]
    if layout == "raw":
        anchors, content, escapes = [], list(grid.values), 0
    else:
        anchors, deltas = differences(grid, routes(grid.width, grid.states, layout))
        content, escapes = vocabulary.parse(deltas, parser)
    counts = dict(shape=2, geometry_control=2, geometry=len(mask), anchors=len(anchors),
                  content=len(content) - 2 * escapes, escape_markers=escapes, escaped_values=escapes)
    return header + mask + anchors + content, counts


def read_header(atoms):
    if len(atoms) < GEOMETRY_HEADER:
        raise ValueError("truncated geometry header")
    height, width, mode, count = atoms[:GEOMETRY_HEADER]
    size = area(height, width)
    if not integer(count, 0, size) or len(atoms) < GEOMETRY_HEADER + count:
        raise ValueError("invalid geometry atom count")
    states = read_geometry(size, mode, atoms[GEOMETRY_HEADER:GEOMETRY_HEADER + count])
    return height, width, states, GEOMETRY_HEADER + count


def decode(atoms, layout, vocabulary=None):
    height, width, states, offset = read_header(atoms)
    if layout == "raw":
        return Grid(height, width, states, tuple(atoms[offset:]))
    order = routes(width, states, layout)
    anchor_count = sum(not sources for _, sources in order)
    anchors = atoms[offset:offset + anchor_count]
    if len(anchors) != anchor_count or any(not integer(value, MIN_VALUE, MAX_VALUE) for value in anchors):
        raise ValueError("missing or out-of-range original anchor")
    original = iter(anchors)
    residuals = iter(vocabulary.expand(atoms[offset + anchor_count:], len(order) - anchor_count))
    values = {}
    for index, sources in order:
        value = predict(sources, values) + next(residuals) if sources else next(original)
        if not integer(value, MIN_VALUE, MAX_VALUE):
            raise ValueError("reconstructed integer lies outside the domain")
        values[index] = value
    return Grid(height, width, states, tuple(values[index] for index in sorted(values)))
