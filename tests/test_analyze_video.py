import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.analyze_video import build_player_heatmap, draw_player_foot_circle


class UnifiedAnalyzeVideoTests(unittest.TestCase):
    def test_draw_player_foot_circle_only_draws_near_feet(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        player = {"feet_pos": [320.0, 280.0], "bbox": [300, 150, 340, 280]}

        draw_player_foot_circle(frame, player, (255, 215, 0), "P1")

        # Vùng thân trên (y < 230) không bị vẽ khung xương hay bbox
        self.assertEqual(np.count_nonzero(frame[:230, :]), 0)
        # Vùng quanh chân (y >= 240) có nét vẽ vòng tròn & nhãn
        self.assertGreater(np.count_nonzero(frame[240:310, 280:360]), 0)

    def test_build_player_heatmap_with_and_without_homography(self):
        feet = {
            "top": [(320.0, 120.0), (325.0, 125.0)],
            "bottom": [(300.0, 300.0), (305.0, 295.0)],
        }
        homography = np.array(
            [[0.01, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            out_2d = build_player_heatmap(
                feet,
                root / "heatmap_2d.jpg",
                court_homography=homography,
            )
            self.assertTrue(out_2d.is_file())
            img_2d = cv2.imread(str(out_2d))
            self.assertIsNotNone(img_2d)

            fallback_frame = np.full((360, 640, 3), 30, dtype=np.uint8)
            out_fallback = build_player_heatmap(
                feet,
                root / "heatmap_fallback.jpg",
                court_homography=None,
                reference_frame=fallback_frame,
            )
            self.assertTrue(out_fallback.is_file())
            img_fb = cv2.imread(str(out_fallback))
            self.assertEqual(img_fb.shape, fallback_frame.shape)


if __name__ == "__main__":
    unittest.main()
