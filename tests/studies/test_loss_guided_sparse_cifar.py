from itertools import product
import unittest
from unittest.mock import mock_open, patch

import torch

import loss_guided_pretrained_study as byte_study
from loss_guided_pretrained_study import model_inputs
from loss_guided_full_prefix import prefix_totals, target_partition
from loss_guided_sparse_cifar import BLOCK, SparseCifar, attention, original_attention_masks


class SparseCifarTopologyTests(unittest.TestCase):
    def test_development_only_scores_without_a_test_split(self):
        args = ["study", "--development-only", "--fit", "fit.npz", "--score", "dev.npz",
                "--checkpoint", "weights.npz", "--output", "score.json"]
        with (
            patch("sys.argv", args),
            patch("psutil.Process"),
            patch.object(byte_study, "prepare", return_value=({}, {})) as prepare,
            patch.object(byte_study, "score") as score,
            patch("pathlib.Path.open", mock_open()),
        ):
            byte_study.main()
        self.assertEqual(set(prepare.call_args.args[0]), {"fit", "score"})
        self.assertEqual(score.call_args.kwargs["only_split"], "score")

    def test_coordinate_pair_does_not_add_input_rows(self):
        model = SparseCifar.__new__(SparseCifar)
        torch.nn.Module.__init__(model)
        embeddings = torch.zeros(1, 4, 256)
        endpoints = torch.tensor([[0, 2, 3, 5]])
        with patch.object(model, "positions", side_effect=lambda x: x[..., None].expand(*x.shape, 256)):
            with patch.object(model, "backbone", side_effect=lambda h, **kwargs: h) as backbone:
                shifted = model(embeddings, endpoints, "original-coordinate-pair")
                merged, delta = backbone.call_args.kwargs["coordinate_shift"]
                self.assertEqual(merged.tolist(), [1, 3])
                torch.testing.assert_close(delta, torch.full((2, 256), -1))
                normal = model(embeddings, endpoints, "original")
                self.assertIsNone(backbone.call_args.kwargs["coordinate_shift"])
                torch.testing.assert_close(shifted, normal)
                self.assertEqual(shifted.shape, embeddings.shape)
                model(embeddings, torch.arange(4)[None], "original-coordinate-pair")
                self.assertIsNone(backbone.call_args.kwargs["coordinate_shift"])

    def test_masks_match_native_edges_over_observed_key_spans(self):
        endpoints = [0, 1, 3, *range(4, 95), 96, *range(97, 192), 193, 194]
        coordinates = torch.tensor([endpoints])
        starts = [0, *(value + 1 for value in endpoints[:-1])]
        for include_first in (False, True):
            local, strided = original_attention_masks(coordinates, include_first)
            for index, query in enumerate(endpoints):
                for mask, edge in (
                    (local, lambda delta: 0 <= delta < BLOCK),
                    (strided, lambda delta: delta >= 0 and delta % BLOCK == 0),
                ):
                    expected = []
                    for start, end in zip(starts, endpoints):
                        keys = range(start, end + 1) if include_first else [end]
                        expected.append(end <= query and any(edge(query - key) for key in keys))
                    self.assertEqual(mask[index].tolist(), expected)
                    self.assertTrue(mask[index, index])

    def test_unmerged_masks_match_inference_and_slice_causally(self):
        rng = torch.Generator().manual_seed(31)
        q, k = (torch.randn(1, 2, 107, 64, generator=rng) for _ in range(2))
        v = torch.randn(1, 2, 107, 128, generator=rng)
        for strided, mask in enumerate(original_attention_masks(torch.arange(107)[None])):
            actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, mask)
            torch.testing.assert_close(actual, attention(q, k, v, strided, reference=False))
            prefix = torch.nn.functional.scaled_dot_product_attention(
                q[:, :, :97], k[:, :, :97], v[:, :, :97], mask[:97, :97])
            torch.testing.assert_close(prefix, actual[:, :, :97])

    def test_target_cannot_close_merge_at_prefix_boundary(self):
        raw = bytes([7, 7, 7, 3])
        altered = bytes([7, 7, 255, 3])
        self.assertEqual(model_inputs(raw, 2, (7, 7)), model_inputs(altered, 2, (7, 7)))
        ids, endpoints = model_inputs(raw, 2, (7, 7))
        self.assertEqual(len(ids), 2)
        self.assertEqual(endpoints, [0, 2])

    def test_count_weighted_attention_matches_duplicated_tied_keys(self):
        endpoints = torch.tensor([[0, 2, *range(3, 100)]])
        generator = torch.Generator().manual_seed(53)
        q, k, v = (torch.randn(1, 2, endpoints.numel(), 8, generator=generator) for _ in range(3))
        native = torch.arange(100)
        delta = endpoints[0, :, None] - native
        native_mask = (delta >= 0) & (delta < BLOCK)
        mapping = torch.searchsorted(endpoints[0], native)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q, k[:, :, mapping], v[:, :, mapping], native_mask)
        local, _ = original_attention_masks(endpoints, preserve_key_count=True)
        actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, local)
        torch.testing.assert_close(actual, expected)

    def test_boundary_reuse_equals_explicit_greedy_prefix_partition(self):
        for values in product(range(2), repeat=7):
            raw = bytes(values)
            for pair in product(range(2), repeat=2):
                ids, endpoints = model_inputs(raw, len(raw), pair)
                boundaries, interiors = target_partition(ids, endpoints)
                self.assertEqual(sorted(boundaries + interiors), list(range(len(raw))))
                prefixes = [model_inputs(raw, index, pair)[0] for index in range(len(raw))]
                self.assertEqual(prefix_totals(ids, endpoints),
                                 (sum(map(len, prefixes)), sum(256 in prefix for prefix in prefixes)))
                for offset, target in enumerate(boundaries):
                    self.assertEqual(model_inputs(raw, target, pair),
                                     (ids[:offset + 1], endpoints[:offset + 1]))
                for target in interiors:
                    partial, partial_ends = model_inputs(raw, target, pair)
                    self.assertEqual(partial[-1], raw[target - 1])
                    self.assertEqual(partial_ends[-1], target)
