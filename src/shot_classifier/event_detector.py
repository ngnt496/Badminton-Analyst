"""Estimate badminton shuttle-contact frames from ball motion and player pose."""

from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ContactCandidate:
    frame: int
    confidence: float
    player_side: Optional[str]
    hand_distance_ratio: Optional[float]
    motion_change: float


def _observed_ball_point(record: Mapping[str, Any]) -> Optional[np.ndarray]:
    if not record.get("Visibility", 0) or record.get("Interpolated", False):
        return None
    try:
        point = np.asarray([float(record["X"]), float(record["Y"])], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(point)):
        return None
    return point


def _local_velocity(
    records: Sequence[Mapping[str, Any]],
    center_frame: int,
    start_frame: int,
    end_frame: int,
) -> Optional[np.ndarray]:
    samples = []
    for frame_index in range(start_frame, end_frame + 1):
        point = _observed_ball_point(records[frame_index])
        if point is not None:
            samples.append((frame_index - center_frame, point))
    if len(samples) < 3:
        return None
    times = np.asarray([sample[0] for sample in samples], dtype=np.float64)
    positions = np.stack([sample[1] for sample in samples])
    return np.asarray(
        [
            np.polyfit(times, positions[:, axis], deg=1)[0]
            for axis in range(2)
        ],
        dtype=np.float64,
    )


def _nearby_hands(
    pose_records: Sequence[Mapping[str, Any]],
    center_frame: int,
    ball_point: np.ndarray,
    radius: int = 2,
) -> Tuple[Optional[str], Optional[float]]:
    closest_side: Optional[str] = None
    closest_ratio: Optional[float] = None
    for frame_index in range(
        max(0, center_frame - radius),
        min(len(pose_records), center_frame + radius + 1),
    ):
        for side in ("top", "bottom"):
            player = pose_records[frame_index].get(side)
            if not player:
                continue
            body_height = max(float(player.get("body_height", 1.0)), 1.0)
            for wrist in player.get("wrists", []):
                try:
                    point = np.asarray(wrist, dtype=np.float64)
                except (TypeError, ValueError):
                    continue
                if point.shape != (2,) or not np.all(np.isfinite(point)):
                    continue
                ratio = float(np.linalg.norm(point - ball_point) / body_height)
                if closest_ratio is None or ratio < closest_ratio:
                    closest_side = side
                    closest_ratio = ratio
    return closest_side, closest_ratio


def detect_contact_candidates(
    ball_records: Sequence[Mapping[str, Any]],
    pose_records: Sequence[Mapping[str, Any]],
    min_motion_change: float = 0.25,
    max_hand_distance_ratio: float = 1.0,
    min_contact_confidence: float = 0.12,
    min_separation_frames: int = 8,
    motion_window: int = 4,
) -> List[ContactCandidate]:
    """Find strong local trajectory changes near a player's wrist.

    The returned frame is an estimate based on before/after trajectory slopes,
    not a calibrated physical measurement of racket-shuttle contact.
    """
    if not 0.0 <= min_motion_change <= 1.0:
        raise ValueError("min_motion_change phải nằm trong [0, 1]")
    if max_hand_distance_ratio <= 0.0 or min_separation_frames < 1:
        raise ValueError("Khoảng tay và khoảng cách frame phải dương")
    if motion_window < 2:
        raise ValueError("motion_window phải ít nhất 2 frame")

    frame_count = min(len(ball_records), len(pose_records))
    if frame_count < motion_window * 2 + 1:
        return []

    candidates: List[ContactCandidate] = []
    for frame_index in range(motion_window, frame_count - motion_window):
        velocity_before = _local_velocity(
            ball_records,
            frame_index,
            frame_index - motion_window,
            frame_index - 1,
        )
        velocity_after = _local_velocity(
            ball_records,
            frame_index,
            frame_index + 1,
            frame_index + motion_window,
        )
        if velocity_before is None or velocity_after is None:
            continue

        speed_before = float(np.linalg.norm(velocity_before))
        speed_after = float(np.linalg.norm(velocity_after))
        if min(speed_before, speed_after) < 1.0:
            continue
        cosine = float(
            np.dot(velocity_before, velocity_after)
            / (speed_before * speed_after)
        )
        direction_change = (1.0 - float(np.clip(cosine, -1.0, 1.0))) / 2.0
        speed_change = abs(speed_after - speed_before) / (
            speed_before + speed_after
        )
        motion_change = 0.75 * direction_change + 0.25 * speed_change
        if motion_change < min_motion_change:
            continue

        nearest_point = _observed_ball_point(ball_records[frame_index])
        if nearest_point is None:
            before_point = _observed_ball_point(ball_records[frame_index - 1])
            after_point = _observed_ball_point(ball_records[frame_index + 1])
            if before_point is None or after_point is None:
                continue
            nearest_point = (before_point + after_point) / 2.0

        side, distance_ratio = _nearby_hands(
            pose_records,
            frame_index,
            nearest_point,
        )
        if (
            distance_ratio is not None
            and distance_ratio > max_hand_distance_ratio
        ):
            continue
        proximity_score = (
            float(np.exp(-distance_ratio / 0.55))
            if distance_ratio is not None
            else 0.7
        )
        confidence = float(motion_change * proximity_score)
        if confidence >= min_contact_confidence:
            candidates.append(
                ContactCandidate(
                    frame=frame_index,
                    confidence=confidence,
                    player_side=side,
                    hand_distance_ratio=distance_ratio,
                    motion_change=float(motion_change),
                )
            )

    selected: List[ContactCandidate] = []
    for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
        if all(
            abs(candidate.frame - accepted.frame) >= min_separation_frames
            for accepted in selected
        ):
            selected.append(candidate)
    ordered = sorted(selected, key=lambda item: item.frame)

    # Loại bỏ các pha bắt nhầm liên tiếp trên cùng một VĐV trong khoảng ngắn (< 18 frame)
    deduplicated: List[ContactCandidate] = []
    for candidate in ordered:
        if (
            deduplicated
            and candidate.player_side is not None
            and deduplicated[-1].player_side == candidate.player_side
            and (candidate.frame - deduplicated[-1].frame) < max(min_separation_frames * 2, 18)
        ):
            if candidate.confidence > deduplicated[-1].confidence:
                deduplicated[-1] = candidate
            continue
        deduplicated.append(candidate)
    return deduplicated
