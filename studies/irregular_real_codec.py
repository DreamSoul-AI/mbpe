"""A shared-geometry input packet and bounded original-value reads for image planes."""

import irregular_domain_codec as codec
from irregular_domain_reads import AddressedPacket


READ_CAP = codec.AXIS_CAP
COUNTS = ("shape", "geometry_control", "mask", "channel_lengths", "target_coordinate",
          "anchors", "content", "escape_markers", "escaped_values")


def pack(planes, layout, vocabulary, target):
    if not planes:
        raise ValueError("an input needs at least one observed plane layout")
    first = planes[0]
    if target is not None and (not codec.integer(target, 0, len(first.states)-1) or first.states[target] != codec.UNKNOWN):
        raise ValueError("a target must be publicly supported and not observed")
    mode, mask = codec.geometry(first.states)
    header = [first.height, first.width, mode, len(mask)]
    coords = [] if target is None else list(divmod(target, first.width))
    order = None if layout == "raw" else codec.routes(first.width, first.states, layout)
    parts, anchors, words, escapes = [], 0, 0, 0
    for plane in planes:
        if (plane.height, plane.width, plane.states) != (first.height, first.width, first.states):
            raise ValueError("each color plane requires exactly the shared geometry")
        if layout == "raw":
            parts.append(list(plane.values))
            words += len(plane.values)
        else:
            original, residual = codec.differences(plane, order)
            tokens, escaped = vocabulary.parse(residual, "minimum")
            parts.append(original + tokens)
            anchors += len(original)
            escapes += escaped
            words += len(tokens) - 2 * escaped
    boundaries = [len(part) for part in parts[:-1]]
    atoms = header + mask + boundaries + coords + [atom for part in parts for atom in part]
    counts = dict(zip(COUNTS, (2, 2, len(mask), len(boundaries), len(coords), anchors, words, escapes, escapes), strict=True))
    bit_width = ((3*first.height*first.width-1).bit_length(), 8, (2*first.height*first.width-1).bit_length())[mode]
    geometry_bits = 2*codec.MAX_AXIS.bit_length() + 2 + (first.height*first.width).bit_length() + len(mask)*bit_width
    return atoms, counts, geometry_bits


def split(atoms, channels, prefix):
    if not codec.integer(channels, 1, len(atoms)+1):
        raise ValueError("invalid channel count")
    height, width, states, offset = codec.read_header(atoms)
    start = offset + channels - 1
    target = None
    if prefix:
        if len(atoms) < start + 2:
            raise ValueError("missing shared target coordinate")
        y, x = atoms[start:start+2]
        if not (codec.integer(y, 0, height-1) and codec.integer(x, 0, width-1)):
            raise ValueError("target coordinate is outside the shared shape")
        target = y*width + x
        if states[target] != codec.UNKNOWN:
            raise ValueError("a target must be publicly supported and not observed")
        start += 2
    if len(atoms) < start:
        raise ValueError("missing shared channel boundaries")
    remaining = len(atoms) - start
    bounds = atoms[offset:offset+channels-1]
    if any(not codec.integer(size, 0, remaining) for size in bounds) or sum(bounds) > remaining:
        raise ValueError("invalid channel boundary")
    packets = []
    for size in [*bounds, remaining - sum(bounds)]:
        packets.append(atoms[:offset] + atoms[start:start+size])
        start += size
    return height, width, states, target, packets, offset


def decode(atoms, channels, prefix, layout, vocabulary):
    _, _, _, target, packets, _ = split(atoms, channels, prefix)
    return target, tuple(codec.decode(packet, layout, vocabulary) for packet in packets)


def closures(order):
    masks = {}
    for i, (index, parents) in enumerate(order):
        mask = 1 << i
        for parent in parents:
            mask |= masks[parent]
        masks[index] = mask
    return {index: mask.bit_count() for index, mask in masks.items()}


def points_at(target, width):
    y, x = divmod(target, width)
    return (target-1 if x else None, target-width if y else None, target-width-1 if x and y else None)


class Readable:
    def __init__(self, atoms, channels, layout, vocabulary):
        _, self.width, self.states, self.target, self.packets, self.offset = split(atoms, channels, True)
        self.addressed = None if layout == "raw" else [AddressedPacket(packet, layout, vocabulary) for packet in self.packets]
        self.sizes = None

    def dependency_sizes(self):
        if self.addressed is None:
            return {index: 1 for index, state in enumerate(self.states) if state == codec.OBSERVED}
        if self.sizes is None:
            self.sizes = closures(self.addressed[0].order)
        return self.sizes

    def read(self, point):
        if not codec.integer(point, 0, len(self.states)-1) or self.states[point] != codec.OBSERVED:
            raise ValueError("cannot read unavailable original integer")
        if self.addressed is None:
            slot = self.offset + self.states[:point].count(codec.OBSERVED)
            values = tuple(packet[slot] for packet in self.packets)
            return values, len(values), len(values)
        expected = self.dependency_sizes()[point]
        if expected > READ_CAP:
            raise ValueError("a query exceeds the bounded read contract")
        values, original_counts, atom_counts = [], 0, 0
        for packet in self.addressed:
            original, count, touched = packet.lookup((point,))
            if count != expected:
                raise ValueError("the shared channel dependency size changed")
            values.append(original[point])
            original_counts += count
            atom_counts += touched
        return tuple(values), original_counts, atom_counts
