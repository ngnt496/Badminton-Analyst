import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.analyze_video import (
    _transcode_to_h264,
    build_player_heatmap,
    draw_player_foot_circle,
    draw_shuttle_contact_effect,
)
from src.app import build_events_table, build_shot_distribution, summarize_events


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

    def test_streamlit_dashboard_helpers(self):
        events = [
            {
                "contact_frame": 30,
                "time_seconds": 1.0,
                "player_side": "top",
                "player_area": 8,
                "opponent_area": 8,
                "landing_area": 5,
                "speed_kmh": 140.0,
                "shot": "smash",
                "shot_confidence": 0.85,
            },
            {
                "contact_frame": 60,
                "time_seconds": 2.0,
                "player_side": "bottom",
                "player_area": 5,
                "opponent_area": 8,
                "landing_area": 9,
                "speed_kmh": 80.0,
                "shot": "clear",
                "shot_confidence": 0.75,
            },
        ]
        summary = summarize_events(events)
        self.assertEqual(summary["total_events"], 2)
        self.assertEqual(summary["p1_events"], 1)
        self.assertEqual(summary["p2_events"], 1)
        self.assertAlmostEqual(summary["max_speed_kmh"], 140.0)
        self.assertAlmostEqual(summary["avg_speed_kmh"], 110.0)

        dist = build_shot_distribution(events)
        self.assertEqual(int(dist.loc["smash", "P1 (Sân trên)"]), 1)
        self.assertEqual(int(dist.loc["clear", "P2 (Sân dưới)"]), 1)

        table = build_events_table(events)
        self.assertEqual(len(table), 2)
        self.assertEqual(table.iloc[0]["Cú đánh"], "SMASH")
        self.assertEqual(table.iloc[0]["Tốc độ (km/h)"], 140.0)

    def test_transcode_to_h264_produces_browser_playable_mp4(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "sample.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (64, 64),
            )
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
            writer.release()

            self.assertTrue(_transcode_to_h264(video_path))
            self.assertIn(b"avc1", video_path.read_bytes())

    def test_draw_shuttle_contact_effect_draws_only_during_contact_window(self):
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        events = [{"contact_frame": 10, "player_side": "bottom"}]
        ball_records = [{"Frame": i, "Visibility": 1, "X": 160, "Y": 90} for i in range(20)]

        before = frame.copy()
        draw_shuttle_contact_effect(before, events, ball_records, frame_idx=9)
        self.assertEqual(np.count_nonzero(before), 0)

        at_hit = frame.copy()
        draw_shuttle_contact_effect(at_hit, events, ball_records, frame_idx=10)
        self.assertGreater(np.count_nonzero(at_hit), 0)

        after = frame.copy()
        draw_shuttle_contact_effect(after, events, ball_records, frame_idx=18)
        self.assertEqual(np.count_nonzero(after), 0)


if __name__ == "__main__":
    unittest.main()
