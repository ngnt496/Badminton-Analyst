import unittest

import cv2
import numpy as np

from src.pose_and_court.court_detector import (
    CourtDetector,
    CourtDetectorConfig,
    _fit_collinear_lines,
)
from src.pose_and_court.court_reference import BadmintonCourtReference
from src.pose_and_court.player_pose import BadmintonPlayerTracker


def _synthetic_court(width, height):
    reference = BadmintonCourtReference()
    image_corners = np.array(
        [
            [width * 0.28, height * 0.10],
            [width * 0.73, height * 0.14],
            [width * 0.90, height * 0.91],
            [width * 0.08, height * 0.91],
        ],
        dtype=np.float32
    )
    transform = cv2.getPerspectiveTransform(
        reference.corners_meters.astype(np.float32),
        image_corners
    )
    frame = np.full((height, width, 3), (40, 90, 35), dtype=np.uint8)
    line_thickness = max(1, round(min(height, width) / 360 * 2))
    for x1, y1, x2, y2 in reference.lines_meters:
        endpoints = cv2.perspectiveTransform(
            np.array([[[x1, y1], [x2, y2]]], dtype=np.float32),
            transform
        )[0]
        cv2.line(
            frame,
            tuple(np.rint(endpoints[0]).astype(int)),
            tuple(np.rint(endpoints[1]).astype(int)),
            (245, 245, 245),
            line_thickness,
            cv2.LINE_AA
        )
    return frame, image_corners


class CourtDetectorTests(unittest.TestCase):
    def test_merges_nearby_collinear_fragments(self):
        merged = _fit_collinear_lines(
            [(10.0, 100.0, 100.0, 100.0), (130.0, 101.0, 220.0, 101.0)],
            is_horizontal=True,
            dist_thresh=8.0,
            max_gap=35.0,
        )

        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0][0], 10.0, delta=1.0)
        self.assertAlmostEqual(merged[0][2], 220.0, delta=1.0)

    def test_does_not_merge_collinear_fragments_across_long_gap(self):
        segments = [
            (10.0, 100.0, 100.0, 100.0),
            (700.0, 100.0, 800.0, 100.0),
        ]

        merged = _fit_collinear_lines(
            segments,
            is_horizontal=True,
            dist_thresh=8.0,
            max_gap=35.0,
        )

        self.assertEqual(len(merged), 2)

    def test_does_not_chain_collinear_fragments_across_frame(self):
        segments = [
            (10.0, 100.0, 120.0, 100.0),
            (140.0, 100.0, 220.0, 100.0),
            (240.0, 100.0, 320.0, 100.0),
            (340.0, 100.0, 420.0, 100.0),
            (440.0, 100.0, 540.0, 100.0),
        ]

        merged = _fit_collinear_lines(
            segments,
            is_horizontal=True,
            dist_thresh=8.0,
            max_gap=30.0,
            max_seed_gap=90.0,
        )

        self.assertGreaterEqual(len(merged), 2)
        for x1, _, x2, _ in merged:
            self.assertLess(x2 - x1, 450.0)

    def test_does_not_merge_tilted_segment_with_far_endpoint(self):
        segments = [
            (0.0, 100.0, 200.0, 100.0),
            (210.0, 82.0, 410.0, 118.0),
        ]

        merged = _fit_collinear_lines(
            segments,
            is_horizontal=True,
            dist_thresh=8.0,
            max_gap=30.0,
            angle_thresh=15.0,
        )

        self.assertEqual(len(merged), 2)

    def test_detects_projected_court_at_multiple_resolutions(self):
        for width, height in ((1280, 720), (640, 360)):
            with self.subTest(width=width, height=height):
                frame, expected_corners = _synthetic_court(width, height)
                detector = CourtDetector()

                self.assertTrue(detector.detect(frame), detector.failure_reason)
                self.assertGreaterEqual(detector.confidence, 0.9)
                corner_error = np.linalg.norm(
                    detector.corners_cam - expected_corners,
                    axis=1
                )
                self.assertLess(float(corner_error.mean()), width * 0.025)

    def test_config_validates_normalized_roi(self):
        with self.assertRaises(ValueError):
            CourtDetectorConfig(roi=(0.8, 0.1, 0.2, 0.9))

    def test_low_confidence_homography_is_rejected(self):
        frame, _ = _synthetic_court(640, 360)
        frame = cv2.GaussianBlur(frame, (11, 11), 5)
        detector = CourtDetector(CourtDetectorConfig(min_confidence=1.0))

        self.assertFalse(detector.detect(frame))
        self.assertEqual(detector.failure_reason, "low_confidence")
        self.assertIsNone(detector.homography)

    def test_rejects_homography_that_maps_singles_sideline_as_court_edge(self):
        frame, image_corners = _synthetic_court(1280, 720)
        reference = BadmintonCourtReference()
        detector = CourtDetector()
        _, edges = detector.preprocess_and_edges(frame)
        distance_map = cv2.distanceTransform(
            cv2.bitwise_not(edges),
            cv2.DIST_L2,
            3
        )
        court_to_image = cv2.getPerspectiveTransform(
            reference.corners_meters,
            image_corners
        )

        wrong_court_corners = np.array(
            [
                [reference.SINGLES_OFFSET, 0.0],
                [reference.WIDTH, 0.0],
                [reference.WIDTH, reference.LENGTH],
                [reference.SINGLES_OFFSET, reference.LENGTH],
            ],
            dtype=np.float32
        )
        wrong_image_corners = cv2.perspectiveTransform(
            wrong_court_corners.reshape(1, -1, 2),
            court_to_image
        )[0]
        image_to_court = cv2.getPerspectiveTransform(
            wrong_image_corners,
            reference.corners_meters
        )
        _, _, correct_sideline_support, _ = detector._score_homography(
            court_to_image,
            distance_map
        )
        _, _, wrong_sideline_support, _ = detector._score_homography(
            np.linalg.inv(image_to_court),
            distance_map
        )

        self.assertGreaterEqual(
            correct_sideline_support,
            detector.config.min_singles_sideline_support
        )
        self.assertLess(
            wrong_sideline_support,
            detector.config.min_singles_sideline_support
        )

    def test_rejects_half_court_mapped_as_full_court(self):
        frame, image_corners = _synthetic_court(1280, 720)
        reference = BadmintonCourtReference()
        detector = CourtDetector()
        _, edges = detector.preprocess_and_edges(frame)
        distance_map = cv2.distanceTransform(
            cv2.bitwise_not(edges),
            cv2.DIST_L2,
            3
        )
        court_to_image = cv2.getPerspectiveTransform(
            reference.corners_meters,
            image_corners
        )
        half_court_corners = np.array(
            [
                [0.0, reference.NET_Y],
                [reference.WIDTH, reference.NET_Y],
                [reference.WIDTH, reference.LENGTH],
                [0.0, reference.LENGTH],
            ],
            dtype=np.float32
        )
        wrong_image_corners = cv2.perspectiveTransform(
            half_court_corners.reshape(1, -1, 2),
            court_to_image
        )[0]
        image_to_court = cv2.getPerspectiveTransform(
            wrong_image_corners,
            reference.corners_meters
        )
        _, _, _, correct_service_support = detector._score_homography(
            court_to_image,
            distance_map
        )
        _, _, _, wrong_service_support = detector._score_homography(
            np.linalg.inv(image_to_court),
            distance_map
        )

        self.assertGreaterEqual(
            correct_service_support,
            detector.config.min_service_line_support
        )
        self.assertLess(
            wrong_service_support,
            detector.config.min_service_line_support
        )

    def test_video_consensus_rejects_conflicting_camera_views(self):
        _, corners = _synthetic_court(1280, 720)
        nearby_corners = corners + np.array(
            [3.0, -2.0],
            dtype=np.float32
        )
        other_view = corners + np.array(
            [100.0, 0.0],
            dtype=np.float32
        )

        consensus = CourtDetector._select_video_consensus(
            [corners, nearby_corners, other_view],
            tolerance=10.0
        )
        self.assertEqual(consensus, (0, 1))
        self.assertIsNone(CourtDetector._select_video_consensus(
            [corners, other_view],
            tolerance=10.0
        ))

    def test_blank_frame_fails_with_reason_and_no_stale_homography(self):
        detector = CourtDetector()
        frame, _ = _synthetic_court(640, 360)
        self.assertTrue(detector.detect(frame))

        self.assertFalse(detector.detect(np.zeros_like(frame)))
        self.assertIsNone(detector.homography)
        self.assertIsNotNone(detector.failure_reason)

    def test_manual_calibration_from_full_and_partial_court_points(self):
        frame, expected_corners = _synthetic_court(1280, 720)
        reference = BadmintonCourtReference()
        court_to_image = cv2.getPerspectiveTransform(
            reference.corners_meters,
            expected_corners,
        )

        detector = CourtDetector()
        self.assertTrue(detector.calibrate_from_points(expected_corners, region="full"))
        self.assertEqual(detector.confidence, 1.0)
        np.testing.assert_allclose(detector.corners_cam, expected_corners, atol=1.0)

        # Kiểm tra hiệu chuẩn từ vùng con (trường hợp góc dưới bị khuất)
        partial_meters = detector.manual_region_corners("top_to_far_service")
        partial_img = cv2.perspectiveTransform(
            partial_meters.reshape(1, -1, 2),
            court_to_image,
        )[0]
        partial_detector = CourtDetector()
        self.assertTrue(
            partial_detector.calibrate_from_points(partial_img, region="top_to_far_service")
        )
        np.testing.assert_allclose(partial_detector.corners_cam, expected_corners, atol=1.5)
        drawn = partial_detector.draw_detected_court(frame)
        self.assertEqual(drawn.shape, frame.shape)

    def test_manual_calibration_from_edge_points_with_occluded_corners(self):
        frame, expected_corners = _synthetic_court(1280, 720)
        tl, tr, br, bl = expected_corners
        # Chọn 2 điểm nằm giữa mỗi cạnh (không chạm vào 4 góc)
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
        detector = CourtDetector()
        self.assertTrue(detector.calibrate_from_edges(edge_points, region="full"))
        np.testing.assert_allclose(detector.corners_cam, expected_corners, atol=1.0)
        drawn = detector.draw_detected_court(frame)
        self.assertEqual(drawn.shape, frame.shape)


class PlayerTrackingTests(unittest.TestCase):
    def _tracker_without_model(self):
        tracker = BadmintonPlayerTracker.__new__(BadmintonPlayerTracker)
        tracker.court_reference = BadmintonCourtReference()
        tracker.max_track_distance = 0.2
        tracker._last_positions = {
            "top": np.array([100.0, 100.0], dtype=np.float32),
            "bottom": None,
        }
        tracker._missed_frames = {"top": 0, "bottom": 0}
        return tracker

    def test_court_homography_assigns_player_to_physical_half(self):
        tracker = self._tracker_without_model()
        image_to_court = np.array(
            [[0.01, 0.0, 0.0], [0.0, 0.02, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32
        )

        self.assertEqual(
            tracker._court_side([300.0, 100.0], (1000, 1000), image_to_court),
            "top"
        )
        self.assertEqual(
            tracker._court_side([300.0, 500.0], (1000, 1000), image_to_court),
            "bottom"
        )

    def test_track_smooths_small_motion_and_rejects_large_jump(self):
        tracker = self._tracker_without_model()
        candidate = {
            "feet_pos": [120.0, 100.0],
            "conf": 0.9,
            "area": 1000.0,
        }

        selected = tracker._assign_side([candidate], "top", (1000, 1000))

        self.assertAlmostEqual(selected["feet_pos"][0], 107.0)
        far_candidate = dict(candidate, feet_pos=[900.0, 900.0])
        self.assertIsNone(
            tracker._assign_side([far_candidate], "top", (1000, 1000))
        )


if __name__ == "__main__":
    unittest.main()
