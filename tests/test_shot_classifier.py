import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.shot_classifier import (
    SHOT_CLASSES,
    ShotClassifier,
    ShotFeatures,
    encode_features,
)
from src.shot_classifier.recognize_video import estimate_shot_speed_kmh
from src.shot_classifier.shot_classifier import (
    CHECKPOINT_FORMAT_VERSION,
    FEATURE_SIZE,
    ShotClassifierNetwork,
    court_meters_to_area,
)
from src.shot_classifier.train import (
    load_shuttleset,
    normalize_shot_label,
    train,
)


class ShotClassifierTests(unittest.TestCase):
    def test_feature_encoder_distinguishes_missing_from_zero(self):
        features = ShotFeatures(
            player_area=1,
            opponent_area=None,
            landing_area=16,
            landing_height=2,
            backhand=0,
            aroundhead=True,
        )

        encoded = encode_features(features)

        self.assertEqual(encoded.shape, (FEATURE_SIZE,))
        self.assertEqual(encoded.dtype, np.float32)
        self.assertEqual(encoded[:17].argmax(), 1)
        self.assertEqual(encoded[17:34].argmax(), 0)
        self.assertEqual(encoded[34:51].argmax(), 16)
        self.assertEqual(encoded[51:54].argmax(), 2)
        self.assertEqual(encoded[54:57].argmax(), 1)
        self.assertEqual(encoded[57:60].argmax(), 2)

    def test_feature_encoder_rejects_out_of_range_categories(self):
        with self.assertRaises(ValueError):
            encode_features(
                ShotFeatures(
                    player_area=17,
                    opponent_area=1,
                    landing_area=1,
                )
            )

    def test_official_english_and_chinese_labels_map_to_six_tags(self):
        self.assertEqual(normalize_shot_label("wrist smash"), "smash")
        self.assertEqual(normalize_shot_label("點扣"), "smash")
        self.assertEqual(normalize_shot_label("defensive return lob"), "lob/lift")
        self.assertEqual(normalize_shot_label("挑球"), "lob/lift")
        self.assertIsNone(normalize_shot_label("推球"))

    def test_shuttleset_loader_uses_area_and_attribute_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            match_dir = Path(temp_dir) / "sample_match"
            match_dir.mkdir()
            csv_path = match_dir / "set1.csv"
            fields = [
                "type",
                "player_location_area",
                "opponent_location_area",
                "landing_area",
                "landing_height",
                "backhand",
                "aroundhead",
            ]
            with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=fields)
                writer.writeheader()
                writer.writerow(
                    {
                        "type": "殺球",
                        "player_location_area": "8",
                        "opponent_location_area": "9",
                        "landing_area": "3",
                        "landing_height": "1",
                        "backhand": "0",
                        "aroundhead": "1",
                    }
                )
                writer.writerow(
                    {
                        "type": "推球",
                        "player_location_area": "8",
                        "opponent_location_area": "9",
                        "landing_area": "3",
                    }
                )

            samples = load_shuttleset(Path(temp_dir))

        self.assertEqual(len(samples), 1)
        self.assertEqual(SHOT_CLASSES[samples[0][1]], "smash")
        self.assertEqual(samples[0][2], "sample_match")
        self.assertEqual(samples[0][0][:17].argmax(), 8)

    def test_checkpoint_predicts_probabilities_and_can_abstain(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_path = Path(temp_dir) / "shot_classifier.pt"
            torch.save(
                {
                    "format_version": CHECKPOINT_FORMAT_VERSION,
                    "feature_size": FEATURE_SIZE,
                    "classes": list(SHOT_CLASSES),
                    "model_state": ShotClassifierNetwork().state_dict(),
                },
                checkpoint_path,
            )
            classifier = ShotClassifier(checkpoint_path)
            prediction = classifier.predict(
                ShotFeatures(player_area=1, opponent_area=2, landing_area=3)
            )
            abstained = classifier.predict(
                ShotFeatures(player_area=1, opponent_area=2, landing_area=3),
                min_confidence=1.0,
            )

        self.assertIn(prediction.label, SHOT_CLASSES)
        self.assertAlmostEqual(sum(prediction.probabilities.values()), 1.0, places=5)
        self.assertIsNone(abstained.label)
        self.assertGreaterEqual(prediction.confidence, 0.0)

    def test_training_splits_by_match_and_writes_loadable_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "shuttleset"
            labels = ("殺球", "長球", "切球", "平球", "放小球", "挑球")
            for match_index in range(2):
                match_dir = root / f"match_{match_index}"
                match_dir.mkdir(parents=True)
                csv_path = match_dir / "set1.csv"
                fields = [
                    "type",
                    "player_location_area",
                    "opponent_location_area",
                    "landing_area",
                    "landing_height",
                    "backhand",
                    "aroundhead",
                ]
                with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
                    writer = csv.DictWriter(csv_file, fieldnames=fields)
                    writer.writeheader()
                    for shot_index, label in enumerate(labels, start=1):
                        writer.writerow(
                            {
                                "type": label,
                                "player_location_area": shot_index,
                                "opponent_location_area": 8,
                                "landing_area": 17 - shot_index,
                                "landing_height": 1 + shot_index % 2,
                                "backhand": shot_index % 2,
                                "aroundhead": (shot_index + 1) % 2,
                            }
                        )

            checkpoint_path = Path(temp_dir) / "model.pt"
            metrics = train(
                dataset_root=root,
                output_path=checkpoint_path,
                epochs=1,
                batch_size=4,
                validation_fraction=0.5,
                seed=3,
                device_name="cpu",
            )
            classifier = ShotClassifier(checkpoint_path)
            prediction = classifier.predict(
                ShotFeatures(player_area=1, opponent_area=8, landing_area=16)
            )
            self.assertTrue(checkpoint_path.exists())

        self.assertEqual(metrics["samples"], 12)
        self.assertEqual(metrics["training_samples"], 6)
        self.assertEqual(metrics["validation_samples"], 6)
        self.assertIn(prediction.label, SHOT_CLASSES)

    def test_court_meters_to_area_maps_symmetric_halves(self):
        self.assertEqual(court_meters_to_area(3.05, 3.0, side="top"), 8)
        self.assertEqual(court_meters_to_area(3.05, 10.4, side="bottom"), 8)
        self.assertEqual(court_meters_to_area(3.05, 5.5, side="top"), 7)
        self.assertEqual(court_meters_to_area(3.05, 7.9, side="bottom"), 7)
        self.assertEqual(court_meters_to_area(5.0, 0.3, side="top"), 3)
        self.assertEqual(court_meters_to_area(1.1, 13.1, side="bottom"), 3)
        self.assertIn(court_meters_to_area(0.2, 10.0, side="bottom"), range(10, 17))

    def test_estimate_shot_speed_kmh_from_court_homography(self):
        # Homography đơn giản: 100 pixel = 1 mét theo cả trục X và Y
        homography = np.array(
            [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        # Di chuyển 5 mét theo trục Y trong 0.2 giây (6 frame ở 30 FPS) => 25 m/s = 90 km/h
        ball_records = [
            {"Frame": i, "Visibility": 1, "X": 300, "Y": 100 + int(round(i * (500 / 6)))}
            for i in range(10)
        ]
        speed = estimate_shot_speed_kmh(
            contact_frame=0,
            next_contact_frame=None,
            ball_records=ball_records,
            court_homography=homography,
            fps=30.0,
            max_window_frames=6,
        )
        self.assertIsNotNone(speed)
        self.assertAlmostEqual(speed, 90.0, delta=1.5)
        self.assertIsNone(
            estimate_shot_speed_kmh(0, None, ball_records, None, 30.0)
        )


if __name__ == "__main__":
    unittest.main()
