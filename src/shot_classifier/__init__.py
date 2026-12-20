"""Badminton shot classification."""

from src.shot_classifier.shot_classifier import (
    SHOT_CLASSES,
    ShotClassifier,
    ShotFeatures,
    ShotPrediction,
    encode_features,
)
from src.shot_classifier.pretrained_video import PretrainedVideoShotClassifier
from src.shot_classifier.event_detector import (
    ContactCandidate,
    detect_contact_candidates,
)

__all__ = [
    "SHOT_CLASSES",
    "ShotClassifier",
    "ShotFeatures",
    "ShotPrediction",
    "encode_features",
    "PretrainedVideoShotClassifier",
    "ContactCandidate",
    "detect_contact_candidates",
]