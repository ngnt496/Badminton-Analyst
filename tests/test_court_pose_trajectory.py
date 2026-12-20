import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from src.pose_and_court.court_detector import CourtDetector
from src.pose_and_court.court_reference import BadmintonCourtReference
from src.pose_and_court.court_pose_trajectory import (
    CourtMinimap,
    _court_pixel,
    _manual_court_calibration,
    _project_to_court,
)


class CourtPoseTrajectoryTests(unittest.TestCase):
    def test_projects_camera_point_to_standard_court_meters(self):
        court = BadmintonCourtReference()
        image_corners = np.array(
            [[100.0, 50.0], [500.0, 80.0], [550.0, 700.0], [40.0, 680.0]],
            dtype=np.float32
        )
        court_to_image = cv2.getPerspectiveTransform(
            court.corners_meters,
            image_corners
        )
        image_to_court = np.linalg.inv(court_to_image)
        expected = np.array([2.4, 9.1], dtype=np.float32)
        image_point = cv2.perspectiveTransform(
            expected.reshape(1, 1, 2),
            court_to_image
        )[0, 0]

        mapped = _project_to_court(image_point, image_to_court, court)

        self.assertIsNotNone(mapped)
        np.testing.assert_allclose(mapped, expected, atol=1e-4)
        self.assertIsNone(
            _project_to_court([9000.0, 9000.0], image_to_court, court)
        )

    def test_court_pixel_uses_real_meter_scale_and_origin_padding(self):
        court = BadmintonCourtReference()
        scale = 40.0
        padding = 30.0

        top_left = _court_pixel([0.0, 0.0], scale, padding)
        bottom_right = _court_pixel(
            [court.WIDTH, court.LENGTH],
            scale,
            padding
        )

        self.assertEqual(top_left, (30, 30))
        self.assertEqual(
            bottom_right,
            (
                round(padding + court.WIDTH * scale),
                round(padding + court.LENGTH * scale)
            )
        )

    def test_manual_edge_calibration_is_used_for_the_video_homography(self):
        frame = np.zeros((720, 640, 3), dtype=np.uint8)
        corners = np.array(
            [[100.0, 50.0], [500.0, 80.0], [550.0, 700.0], [40.0, 680.0]],
            dtype=np.float32
        )
        tl, tr, br, bl = corners
        edge_points = [
            tl + (tr - tl) * 0.25,
            tl + (tr - tl) * 0.75,
            tr + (br - tr) * 0.25,
            tr + (br - tr) * 0.75,
            br + (bl - br) * 0.25,
            br + (bl - br) * 0.75,
            bl + (tl - bl) * 0.25,
            bl + (tl - bl) * 0.75,
        ]
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, frame)
        detector = CourtDetector()

        with (
            patch(
                "src.pose_and_court.court_pose_trajectory.cv2.VideoCapture",
                return_value=capture
            ),
            patch(
                "src.pose_and_court.court_pose_trajectory.select_points_interactively",
                return_value=(edge_points, "full", "edges")
            ),
        ):
            homography = _manual_court_calibration(
                detector,
                Path("mock-video.mp4"),
                0,
                "edges",
                "full"
            )

        self.assertIsNotNone(homography)
        self.assertIsNotNone(detector.corners_cam)
        np.testing.assert_allclose(detector.corners_cam, corners, atol=1e-3)

    def test_minimap_is_composited_without_changing_video_dimensions(self):
        court = BadmintonCourtReference()
        frame = np.zeros((576, 1024, 3), dtype=np.uint8)
        positions = {"top": [2.0, 4.0], "bottom": [4.0, 10.0]}
        minimap = CourtMinimap(court, frame.shape)

        minimap.draw(frame.copy(), positions)
        positions["top"] = [2.5, 4.5]
        result = minimap.draw(frame.copy(), positions)

        self.assertEqual(result.shape, frame.shape)
        self.assertGreater(int(np.count_nonzero(result)), 0)
        self.assertGreater(int(np.count_nonzero(minimap._trail_layer)), 0)


if __name__ == "__main__":
    unittest.main()
