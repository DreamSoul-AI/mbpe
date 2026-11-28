from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from loss_guided_candidate_support import reasons, run_stage, selection, support, write_json


class CandidateSupportTests(unittest.TestCase):
    def test_terminal_merge_saves_a_position_without_affected_targets(self):
        rows = [("early", bytes([7, 7, 7, 4])), ("terminal", bytes([4, 7, 7]))]
        result = support(rows, (7, 7))
        self.assertEqual(result["positions_saved"], 2)
        self.assertEqual(result["affected_images"], 1)
        self.assertEqual(result["affected_targets"], 2)

    def test_two_sided_position_band_and_support_are_separate(self):
        reference = {"score": {"positions_saved": 100}}
        candidate = {"score": {"positions_saved": 125, "affected_images": 6, "affected_targets": 2048}}
        self.assertEqual(reasons(candidate, reference, 6, 2048), [])
        candidate["score"].update(positions_saved=126, affected_images=5)
        self.assertEqual(reasons(candidate, reference, 6, 2048),
                         ["insufficient_affected_images", "above_position_band"])

    def test_select_matches_scored_support_and_uses_frequency_tie_break(self):
        pairs = [[7, 7], [8, 8]]
        offline = {"positions_saved": 2, "images": [{}, {}], "affected_targets": 6}
        screening = {"eligible_pairs": pairs, "frequency_choice": pairs[0],
                     "candidates": [{"pair": pair, "score": offline} for pair in pairs]}
        metrics = {"nats_per_sampled_byte": 2.0, "mean_positions": 3071, "affected_targets": 6}
        scored = {"candidates": [{}, *[{"pair": tuple(pair), "score": dict(metrics)} for pair in pairs]]}
        self.assertEqual(selection(scored, screening), {"frequency": pairs[0], "loss": pairs[0]})
        scored["candidates"][2]["score"]["nats_per_sampled_byte"] = 1.9
        self.assertEqual(selection(scored, screening)["loss"], pairs[1])
        scored["candidates"][2]["score"]["affected_targets"] -= 1
        with self.assertRaisesRegex(ValueError, "support do not agree"):
            selection(scored, screening)

    def test_test_phase_needs_a_seal_before_opening_test_input(self):
        with TemporaryDirectory() as location:
            directory = Path(location)
            write_json(directory / "frozen-data.json", {})
            write_json(directory / "screen.json", {"stop_reason": None})
            with self.assertRaisesRegex(FileNotFoundError, "selection.json"):
                run_stage(directory, Path("unused-checkpoint"), "cpu", "test")
            self.assertFalse((directory / "test-result.json").exists())
