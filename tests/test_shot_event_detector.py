import unittest

from src.shot_classifier.event_detector import detect_contact_candidates
from src.shot_classifier.pretrained_video import map_model_scores


class ContactEventDetectorTests(unittest.TestCase):
    def test_detects_direction_change_near_player_wrist_and_suppresses_duplicates(self):
        ball_records = []
        pose_records = []
        for frame in range(50):
            x = frame * 10 if frame <= 20 else 400 - (frame - 20) * 10
            ball_records.append(
                {
                    "Frame": frame,
                    "Visibility": 1,
                    "Interpolated": False,
                    "X": x,
                    "Y": 120,
                }
            )
            pose_records.append(
                {
                    "top": {"wrists": [[200, 120]], "body_height": 100},
                    "bottom": None,
                }
            )

        candidates = detect_contact_candidates(ball_records, pose_records)

        self.assertEqual(len(candidates), 1)
        self.assertLessEqual(abs(candidates[0].frame - 20), 2)
        self.assertEqual(candidates[0].player_side, "top")
        self.assertGreater(candidates[0].confidence, 0.5)

    def test_ignores_straight_ball_path(self):
        ball_records = [
            {
                "Frame": frame,
                "Visibility": 1,
                "Interpolated": False,
                "X": frame * 8,
                "Y": 100,
            }
            for frame in range(30)
        ]
        pose_records = [
            {"top": {"wrists": [[100, 100]], "body_height": 100}, "bottom": None}
            for _ in ball_records
        ]

        self.assertEqual(
            detect_contact_candidates(ball_records, pose_records),
            [],
        )


class PretrainedLabelMappingTests(unittest.TestCase):
    def test_aggregates_target_classes_and_abstains_on_out_of_scope_labels(self):
        prediction = map_model_scores(
            labels=[
                "smash",
                "netkeep",
                "nettap",
                "defense",
                "serve",
            ],
            scores=[0.1, 0.2, 0.15, 0.35, 0.2],
            min_confidence=0.1,
        )

        self.assertEqual(prediction.label, None)
        self.assertAlmostEqual(prediction.probabilities["net shot"], 0.35)
        self.assertAlmostEqual(prediction.other_probability, 0.55)

    def test_maps_flatdrive_and_lift_to_requested_tags(self):
        drive = map_model_scores(["flatdrive", "serve"], [0.8, 0.2])
        lift = map_model_scores(["lift", "Silence"], [0.7, 0.3])

        self.assertEqual(drive.label, "drive")
        self.assertEqual(lift.label, "lob/lift")


if __name__ == "__main__":
    unittest.main()
