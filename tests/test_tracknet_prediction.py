import unittest

import numpy as np

from src.shuttlecock_tracker import postprocess_trajectory
from src.shuttlecock_tracker.predict import _make_model_input


class TrackNetPreprocessingTests(unittest.TestCase):
    def test_attention_input_stacks_three_bgr_frames(self):
        frames = [
            np.full((2, 2, 3), (10, 20, 30), dtype=np.uint8),
            np.full((2, 2, 3), (40, 50, 60), dtype=np.uint8),
            np.full((2, 2, 3), (70, 80, 90), dtype=np.uint8),
        ]

        model_input = _make_model_input(frames, "attention", "", None)

        self.assertEqual(model_input.shape, (9, 2, 2))
        np.testing.assert_allclose(
            model_input[:, 0, 0],
            np.array((10, 20, 30, 40, 50, 60, 70, 80, 90)) / 255.0
        )

    def test_tracknet_concat_places_background_before_rgb_frames(self):
        background = np.full((2, 2, 3), (1, 2, 3), dtype=np.uint8)
        frames = [
            np.full((2, 2, 3), (10, 20, 30), dtype=np.uint8)
            for _ in range(8)
        ]

        model_input = _make_model_input(frames, "tracknetv3", "concat", background)

        self.assertEqual(model_input.shape, (27, 2, 2))
        np.testing.assert_allclose(
            model_input[:6, 0, 0],
            np.array((1, 2, 3, 10, 20, 30)) / 255.0
        )


class TrajectoryPostprocessTests(unittest.TestCase):
    def test_interpolates_short_missing_gaps_and_skips_long_gaps(self):
        records = [
            {"Frame": 0, "Visibility": 1, "X": 100, "Y": 200},
            {"Frame": 1, "Visibility": 0, "X": 0, "Y": 0},
            {"Frame": 2, "Visibility": 0, "X": 0, "Y": 0},
            {"Frame": 3, "Visibility": 1, "X": 130, "Y": 230},
            {"Frame": 4, "Visibility": 0, "X": 0, "Y": 0},
            {"Frame": 5, "Visibility": 0, "X": 0, "Y": 0},
            {"Frame": 6, "Visibility": 0, "X": 0, "Y": 0},
            {"Frame": 7, "Visibility": 1, "X": 200, "Y": 300},
        ]

        out = postprocess_trajectory(records, max_interp_gap=2, smooth_window=1)

        self.assertEqual(out[1]["Visibility"], 1)
        self.assertTrue(out[1]["Interpolated"])
        self.assertEqual((out[1]["X"], out[1]["Y"]), (110, 210))
        self.assertEqual((out[2]["X"], out[2]["Y"]), (120, 220))
        self.assertEqual(out[4]["Visibility"], 0)
        self.assertEqual(out[5]["Visibility"], 0)
        self.assertEqual(out[6]["Visibility"], 0)

    def test_smooths_jitter_without_bleeding_across_missing_gaps(self):
        records = [
            {"Frame": 0, "Visibility": 1, "X": 100, "Y": 100},
            {"Frame": 1, "Visibility": 1, "X": 110, "Y": 120},
            {"Frame": 2, "Visibility": 1, "X": 120, "Y": 100},
            {"Frame": 3, "Visibility": 1, "X": 130, "Y": 100},
            {"Frame": 4, "Visibility": 0, "X": 0, "Y": 0},
            {"Frame": 5, "Visibility": 1, "X": 500, "Y": 500},
        ]

        out = postprocess_trajectory(records, max_interp_gap=0, smooth_window=3)

        self.assertLess(out[1]["Y"], 120)
        self.assertEqual(out[4]["Visibility"], 0)
        self.assertEqual((out[5]["X"], out[5]["Y"]), (500, 500))

    def test_drops_isolated_jump_outlier_and_interpolates(self):
        records = [
            {"Frame": 0, "Visibility": 1, "X": 100, "Y": 100},
            {"Frame": 1, "Visibility": 1, "X": 600, "Y": 600},
            {"Frame": 2, "Visibility": 1, "X": 120, "Y": 100},
        ]

        out = postprocess_trajectory(
            records,
            max_interp_gap=2,
            smooth_window=1,
            max_jump_px=80.0,
        )

        self.assertEqual(out[1]["Visibility"], 1)
        self.assertTrue(out[1]["Interpolated"])
        self.assertEqual((out[1]["X"], out[1]["Y"]), (110, 100))


if __name__ == "__main__":
    unittest.main()
