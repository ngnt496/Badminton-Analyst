"""Inference adapter for the public fine-tuned badminton VideoMAE checkpoint."""

from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import torch

from src.shot_classifier.shot_classifier import SHOT_CLASSES, ShotPrediction

DEFAULT_MODEL_ID = (
    "yexter/videomae-base-Badminton_strokes-finetuned-stroke-classification"
)
DEFAULT_MODEL_REVISION = "30c47925960db54542fec535fe80960cb1230067"
MODEL_NUM_FRAMES = 16
MODEL_LICENSE = "CC-BY-NC-4.0"

_MODEL_LABEL_TO_TARGET = {
    "smash": "smash",
    "clear": "clear",
    "drop": "drop",
    "flatdrive": "drive",
    "netkeep": "net shot",
    "nettap": "net shot",
    "lift": "lob/lift",
}


def map_model_scores(
    labels: Sequence[str],
    scores: Sequence[float],
    min_confidence: float = 0.0,
) -> ShotPrediction:
    if len(labels) != len(scores) or not labels:
        raise ValueError("labels và scores phải có cùng độ dài khác 0")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence phải nằm trong [0, 1]")

    probabilities = {name: 0.0 for name in SHOT_CLASSES}
    other_probability = 0.0
    for label, score in zip(labels, scores):
        if not np.isfinite(score) or score < 0.0:
            raise ValueError(f"Xác suất không hợp lệ cho {label!r}: {score}")
        normalized_label = label.strip().casefold().replace("_", "").replace(" ", "")
        target = _MODEL_LABEL_TO_TARGET.get(normalized_label)
        if target is None:
            other_probability += float(score)
        else:
            probabilities[target] += float(score)

    label = max(SHOT_CLASSES, key=probabilities.__getitem__)
    confidence = probabilities[label]
    if confidence < min_confidence or confidence <= other_probability:
        label = None
    return ShotPrediction(
        label=label,
        confidence=confidence,
        probabilities=probabilities,
        other_probability=other_probability,
    )


class PretrainedVideoShotClassifier:
    """Classify a 16-frame RGB clip with the downloaded fine-tuned VideoMAE."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str = DEFAULT_MODEL_REVISION,
        device: str = "auto",
        cache_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model_id = model_id
        self.revision = revision

        try:
            from transformers import AutoImageProcessor, AutoModelForVideoClassification
        except ImportError as exc:
            raise RuntimeError(
                "Cần cài transformers để dùng checkpoint shot classifier: "
                "pip install -r requirements.txt"
            ) from exc

        load_options = {
            "revision": revision,
            "cache_dir": str(cache_dir) if cache_dir is not None else None,
        }
        self.processor = AutoImageProcessor.from_pretrained(model_id, **load_options)
        self.model = AutoModelForVideoClassification.from_pretrained(
            model_id,
            use_safetensors=True,
            **load_options,
        ).to(self.device)
        self.model.eval()
        self.labels = [
            self.model.config.id2label.get(
                index,
                self.model.config.id2label.get(str(index), str(index)),
            )
            for index in range(self.model.config.num_labels)
        ]

    def predict_clip(
        self,
        rgb_frames: Sequence[np.ndarray],
        min_confidence: float = 0.35,
    ) -> ShotPrediction:
        if len(rgb_frames) != MODEL_NUM_FRAMES:
            raise ValueError(
                f"Checkpoint yêu cầu đúng {MODEL_NUM_FRAMES} frame, "
                f"nhận {len(rgb_frames)}"
            )
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence phải nằm trong [0, 1]")
        if any(
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            for frame in rgb_frames
        ):
            raise ValueError("Mỗi frame phải là numpy RGB có shape HxWx3")

        model_inputs = self.processor(list(rgb_frames), return_tensors="pt")
        pixel_values = model_inputs["pixel_values"]
        if pixel_values.ndim == 4:
            pixel_values = pixel_values.unsqueeze(0)
        with torch.inference_mode():
            logits = self.model(
                pixel_values=pixel_values.to(self.device)
            ).logits[0]
            scores = torch.softmax(logits, dim=-1).cpu().tolist()

        return map_model_scores(self.labels, scores, min_confidence)
