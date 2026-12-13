from gzip import compress
from hashlib import sha256
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import independent_window_source as source


class SourceAdmissionTests(unittest.TestCase):
    def test_selection_excludes_entire_duplicate_groups_and_history(self):
        images = np.stack([np.full(source.SHAPE, value, dtype=np.uint8) for value in (1, 2, 3, 4, 4, 5, 6)])
        labels = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.uint8)
        historical = sha256(images[2].tobytes()).hexdigest()
        roles, counts = source.deterministic_roles(images, labels, {historical}, fit=1, dev=1, classes=(0, 1))
        selected = {row["index"] for group in roles.values() for row in group}
        self.assertEqual(selected, {0, 1, 5, 6})
        self.assertEqual(counts["source_duplicate_rows"], 2)
        self.assertEqual(counts["original_history_overlap"], 1)
        self.assertTrue({row["sha256"] for row in roles["train"]}.isdisjoint(row["sha256"] for row in roles["dev"]))

    def test_class_selection_is_independent_of_input_order(self):
        images = np.stack([np.full(source.SHAPE, value, dtype=np.uint8) for value in range(9)])
        labels = np.zeros(len(images), dtype=np.uint8)
        first, _ = source.deterministic_roles(images, labels, set(), fit=3, dev=2, classes=(0,))
        second, _ = source.deterministic_roles(images[::-1], labels[::-1], set(), fit=3, dev=2, classes=(0,))
        self.assertEqual({r: [e["sha256"] for e in v] for r, v in first.items()},
                         {r: [e["sha256"] for e in v] for r, v in second.items()})

    def test_insufficient_images_and_unregistered_classes_are_rejected(self):
        images = np.zeros((2, *source.SHAPE), dtype=np.uint8)
        labels = np.array([0, 0], dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            source.deterministic_roles(images, labels, set(), fit=1, dev=1, classes=(0,))
        with self.assertRaisesRegex(ValueError, "Unexpected class"):
            source.deterministic_roles(images, labels, set(), fit=1, dev=1, classes=(1,))

    def test_pinned_idx_requires_compressed_identity_exact_header_and_length(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "synthetic-train-labels.gz"
            body = struct.pack(">2I", 2049, 2) + b"\x02\x09"
            compressed = compress(body)
            path.write_bytes(compressed)
            fingerprint = sha256(compressed).hexdigest()
            np.testing.assert_array_equal(source.strict_idx(path, len(compressed), fingerprint, (2049, 2)), [2, 9])
            with self.assertRaisesRegex(ValueError, "does not match"):
                source.strict_idx(path, len(compressed), "0" * 64, (2049, 2))
            with self.assertRaisesRegex(ValueError, "Unexpected IDX"):
                source.strict_idx(path, len(compressed), fingerprint, (2051, 2))
            extended = compress(body + b"\x20")
            path.write_bytes(extended)
            with self.assertRaisesRegex(ValueError, "Unexpected IDX"):
                source.strict_idx(path, len(extended), sha256(extended).hexdigest(), (2049, 2))
