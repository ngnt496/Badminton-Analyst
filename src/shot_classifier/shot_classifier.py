"""Shot classification from structured badminton stroke features."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn

SHOT_CLASSES = (
    "service",
    "smash",
    "clear",
    "drop",
    "drive",
    "net shot",
    "lob",
)
FEATURE_SIZE = 66
CHECKPOINT_FORMAT_VERSION = 2


@dataclass(frozen=True)
class ShotFeatures:
    """ShuttleSet/BLSR-style court areas and stroke attributes."""

    player_area: Optional[int]
    opponent_area: Optional[int]
    landing_area: Optional[int]
    landing_height: Optional[int] = None
    backhand: Optional[Union[bool, int]] = None
    aroundhead: Optional[Union[bool, int]] = None
    hit_height: Optional[int] = None
    is_serve: Optional[Union[bool, int]] = None


@dataclass(frozen=True)
class ShotPrediction:
    label: Optional[str]
    confidence: float
    probabilities: Dict[str, float]
    other_probability: float = 0.0


class ShotClassifierNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_SIZE, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(p=0.15),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(p=0.15),
            nn.Linear(64, len(SHOT_CLASSES)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


def _category_index(
    value: Optional[Union[int, bool]],
    allowed: Tuple[int, ...],
    feature_name: str,
) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        value = int(value)
    if not isinstance(value, (int, np.integer)) or int(value) not in allowed:
        raise ValueError(
            f"{feature_name} phải là một trong {allowed} hoặc None, nhận {value!r}"
        )
    return int(value)


def encode_features(features: ShotFeatures) -> np.ndarray:
    """Encode categorical court areas and attributes as fixed-width one-hot data."""
    encoded = np.zeros(FEATURE_SIZE, dtype=np.float32)
    offset = 0

    for name, value in (
        ("player_area", features.player_area),
        ("opponent_area", features.opponent_area),
        ("landing_area", features.landing_area),
    ):
        area = _category_index(value, tuple(range(1, 17)), name)
        encoded[offset + area] = 1.0
        offset += 17

    for name, value, allowed in (
        ("landing_height", features.landing_height, (1, 2)),
        ("backhand", features.backhand, (0, 1)),
        ("aroundhead", features.aroundhead, (0, 1)),
        ("hit_height", features.hit_height, (1, 2)),
        ("is_serve", features.is_serve, (0, 1)),
    ):
        category = _category_index(value, allowed, name)
        category_index = 0 if value is None else allowed.index(category) + 1
        encoded[offset + category_index] = 1.0
        offset += 3

    return encoded


class ShotClassifier:
    """Load a trained checkpoint and classify one stroke at a time."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        checkpoint = torch.load(
            Path(checkpoint_path),
            map_location=self.device,
            weights_only=True,
        )
        if checkpoint.get("format_version") != CHECKPOINT_FORMAT_VERSION:
            raise ValueError("Phiên bản checkpoint shot classifier không được hỗ trợ")
        if tuple(checkpoint.get("classes", ())) != SHOT_CLASSES:
            raise ValueError("Danh sách lớp trong checkpoint không khớp module")
        if checkpoint.get("feature_size") != FEATURE_SIZE:
            raise ValueError("Kích thước feature trong checkpoint không hợp lệ")

        self.model = ShotClassifierNetwork().to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()

    def predict(
        self,
        features: ShotFeatures,
        min_confidence: float = 0.0,
    ) -> ShotPrediction:
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence phải nằm trong [0, 1]")

        input_tensor = torch.from_numpy(encode_features(features)).unsqueeze(0)
        with torch.inference_mode():
            probabilities = torch.softmax(
                self.model(input_tensor.to(self.device)),
                dim=1,
            )[0].cpu().numpy()

        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])
        label = SHOT_CLASSES[class_index] if confidence >= min_confidence else None
        return ShotPrediction(
            label=label,
            confidence=confidence,
            probabilities={
                name: float(probabilities[index])
                for index, name in enumerate(SHOT_CLASSES)
            },
        )


def court_meters_to_area(
    court_x: float,
    court_y: float,
    side: Optional[str] = None,
) -> Optional[int]:
    """
    Quy đổi tọa độ sân chuẩn (mét: 0..6.10 x 0..13.40) sang mã ô sân ShuttleSet (1..16).
    Các ô được đánh số theo góc nhìn của VĐV hướng về lưới:
      - Trong sân đơn (3x3):
          Gần lưới (0..1.98m):   Trái=1, Giữa=7, Phải=2
          Giữa sân (1.98..5.94m): Trái=5, Giữa=8, Phải=6
          Cuối sân (5.94..6.70m): Trái=3, Giữa=9, Phải=4
      - Hành lang đôi / ngoài biên: 10..16
    """
    if not (np.isfinite(court_x) and np.isfinite(court_y)):
        return None

    width = 6.10
    length = 13.40
    singles_offset = 0.46
    net_y = 6.70
    short_service_dist = 1.98
    double_back_dist = 0.76

    resolved_side = side
    if resolved_side is None:
        resolved_side = "top" if court_y < net_y else "bottom"
    if resolved_side not in ("top", "bottom"):
        raise ValueError(f"side phải là 'top', 'bottom' hoặc None, nhận {side!r}")

    if resolved_side == "top":
        dist_from_net = net_y - court_y
        rel_x = (width / 2.0) - court_x
    else:
        dist_from_net = court_y - net_y
        rel_x = court_x - (width / 2.0)

    if dist_from_net < -0.5 or dist_from_net > (length / 2.0 + 1.0):
        return None
    if abs(rel_x) > (width / 2.0 + 1.0):
        return None

    singles_half_w = (width / 2.0) - singles_offset  # 2.59m
    center_half_w = singles_half_w / 3.0             # ~0.863m
    back_service_dist = (length / 2.0) - double_back_dist  # 5.94m

    if dist_from_net <= short_service_dist:
        depth = 0  # Front
    elif dist_from_net <= back_service_dist:
        depth = 1  # Mid
    else:
        depth = 2  # Back

    # Ngoài hành lang dọc sân đơn
    if abs(rel_x) > singles_half_w:
        if rel_x > 0:
            return (10, 11, 12)[depth]
        return (16, 15, 14)[depth]

    # Phía sau biên cuối sân
    if dist_from_net > (length / 2.0):
        return 13 if rel_x >= 0 else 14

    if rel_x < -center_half_w:
        col = 0  # Left
    elif rel_x <= center_half_w:
        col = 1  # Center
    else:
        col = 2  # Right

    singles_grid = (
        (1, 7, 2),
        (5, 8, 6),
        (3, 9, 4),
    )
    return singles_grid[depth][col]
