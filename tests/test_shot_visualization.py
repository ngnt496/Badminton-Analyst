import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.shot_classifier.visualization import draw_shot_table, render_shot_video


class ShotTableRenderingTests(unittest.TestCase):
    def test_draws_recognized_and_uncertain_events_only_after_their_frame(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        events = [
            {
                "contact_frame": 10,
                "time_seconds": 0.33,
                "player_side": "bottom",
                "shot": "drop",
                "shot_confidence": 0.62,
            },
            {
                "contact_frame": 25,
                "time_seconds": 0.83,
                "player_side": "top",
                "shot": None,
                "shot_confidence": 0.18,
            },
        ]

        before_event = draw_shot_table(frame.copy(), events, 9, 30)
        after_events = draw_shot_table(frame.copy(), events, 30, 30)

        self.assertGreater(np.count_nonzero(before_event), 0)
        self.assertGreater(np.count_nonzero(after_events), 0)
        self.assertGreater(
            np.count_nonzero(after_events),
            np.count_nonzero(before_event),
        )

    def test_renders_video_at_source_dimensions_with_shot_history(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source_path = root / "source.mp4"
            output_path = root / "overlay.mp4"
            writer = cv2.VideoWriter(
                str(source_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10.0,
                (320, 180),
            )
            self.assertTrue(writer.isOpened())
            for _ in range(12):
                writer.write(np.zeros((180, 320, 3), dtype=np.uint8))
            writer.release()

            rendered_path = render_shot_video(
                source_path,
                [
                    {
                        "contact_frame": 4,
                        "time_seconds": 0.4,
                        "player_side": "bottom",
                        "shot": "clear",
                        "shot_confidence": 0.7,
                    }
                ],
                output_path,
            )

            capture = cv2.VideoCapture(str(rendered_path))
            self.assertTrue(capture.isOpened())
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            capture.release()

        self.assertEqual((width, height), (320, 180))
        self.assertEqual(frame_count, 12)


if __name__ == "__main__":
    unittest.main()
