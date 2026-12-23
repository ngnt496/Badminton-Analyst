"""Run shuttle-contact localization and pretrained shot classification on a video."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pose_and_court.court_detector import CourtDetector, CourtDetectorConfig
from src.pose_and_court.player_pose import BadmintonPlayerTracker
from src.shot_classifier.event_detector import (
    ContactCandidate,
    detect_contact_candidates,
)
from src.shot_classifier.pretrained_video import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    MODEL_NUM_FRAMES,
    PretrainedVideoShotClassifier,
)
from src.shot_classifier.shot_classifier import (
    ShotClassifier,
    ShotFeatures,
    court_meters_to_area,
)
from src.shot_classifier.visualization import render_shot_video
from src.shuttlecock_tracker.predict import track_shuttlecock


def _read_video_metadata(video_path: Path) -> Tuple[int, int, float, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_path}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if width < 1 or height < 1 or frame_count < 1:
        raise RuntimeError(f"Metadata video không hợp lệ: {video_path}")
    return width, height, fps, frame_count


def _player_hands(player: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if player is None:
        return None
    bbox = player.get("bbox")
    keypoints = player.get("keypoints")
    if not bbox or not keypoints or len(bbox) != 4:
        return None
    wrists = []
    for keypoint_index in (9, 10):
        if keypoint_index >= len(keypoints):
            continue
        keypoint = keypoints[keypoint_index]
        if len(keypoint) >= 3 and float(keypoint[2]) >= 0.25:
            wrists.append([float(keypoint[0]), float(keypoint[1])])
    if not wrists:
        return None
    shoulder_ys = []
    for keypoint_index in (5, 6):
        if keypoint_index < len(keypoints):
            keypoint = keypoints[keypoint_index]
            if len(keypoint) >= 3 and float(keypoint[2]) >= 0.25:
                shoulder_ys.append(float(keypoint[1]))
    feet_pos = player.get("feet_pos")
    return {
        "wrists": wrists,
        "feet_pos": [float(feet_pos[0]), float(feet_pos[1])] if feet_pos else None,
        "shoulder_y": float(np.mean(shoulder_ys)) if shoulder_ys else None,
        "body_height": max(1.0, float(bbox[3]) - float(bbox[1])),
    }


def extract_pose_hands(
    video_path: Path,
    model_path: Path,
    max_frames: Optional[int] = None,
    confidence: float = 0.35,
    keypoint_confidence: float = 0.40,
    device: Optional[str] = None,
    court_homography: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    tracker = BadmintonPlayerTracker(
        model_name=str(model_path),
        conf_thresh=confidence,
        kpt_thresh=keypoint_confidence,
        device=device,
    )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Không thể mở video để trích pose: {video_path}")
    pose_records: List[Dict[str, Any]] = []
    progress = tqdm(
        total=max_frames or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        desc="Pose/contact cues",
        unit="frame",
    )
    try:
        while max_frames is None or len(pose_records) < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            result = tracker.model.predict(
                source=frame,
                conf=confidence,
                verbose=False,
                device=device,
            )[0]
            player_top, player_bottom = tracker.filter_two_players(
                result,
                frame.shape,
                court_homography=court_homography,
            )
            pose_records.append(
                {
                    "top": _player_hands(player_top),
                    "bottom": _player_hands(player_bottom),
                }
            )
            progress.update(1)
    finally:
        progress.close()
        capture.release()
    if not pose_records:
        raise RuntimeError(f"Không đọc được frame để trích pose: {video_path}")
    return pose_records


def _load_contact_clip(
    capture: cv2.VideoCapture,
    contact_frame: int,
    total_frames: int,
) -> List[np.ndarray]:
    first_frame = contact_frame - MODEL_NUM_FRAMES // 2
    leading_padding = max(0, -first_frame)
    start_frame = max(0, first_frame)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    bgr_frames: List[np.ndarray] = []
    wanted_frames = MODEL_NUM_FRAMES - leading_padding
    for _ in range(wanted_frames):
        if start_frame + len(bgr_frames) >= total_frames:
            break
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        bgr_frames.append(frame)
    if not bgr_frames:
        raise RuntimeError(f"Không đọc được clip quanh frame {contact_frame}")
    if leading_padding:
        bgr_frames = [bgr_frames[0]] * leading_padding + bgr_frames
    while len(bgr_frames) < MODEL_NUM_FRAMES:
        bgr_frames.append(bgr_frames[-1])
    return [
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        for frame in bgr_frames[:MODEL_NUM_FRAMES]
    ]


def _pixel_to_court_area(
    point: Optional[Sequence[float]],
    side: Optional[str],
    court_homography: Optional[np.ndarray],
    frame_shape: Tuple[int, int],
) -> Optional[int]:
    if point is None or len(point) != 2:
        return None
    px, py = float(point[0]), float(point[1])
    if not (np.isfinite(px) and np.isfinite(py)):
        return None
    if court_homography is not None:
        mapped = cv2.perspectiveTransform(
            np.array([[[px, py]]], dtype=np.float32),
            court_homography,
        )[0, 0]
        return court_meters_to_area(float(mapped[0]), float(mapped[1]), side=side)

    # Fallback thô theo tỉ lệ khung hình khi không có homography sân
    height, width = frame_shape
    court_x = (px / max(1, width)) * 6.10
    court_y = (py / max(1, height)) * 13.40
    return court_meters_to_area(court_x, court_y, side=side)


def _nearest_pose_frame(
    pose_records: Sequence[Dict[str, Any]],
    frame_index: int,
    side: str,
    radius: int = 3,
) -> Optional[Dict[str, Any]]:
    for offset in range(radius + 1):
        for idx in (frame_index - offset, frame_index + offset):
            if 0 <= idx < len(pose_records):
                player = pose_records[idx].get(side)
                if player:
                    return player
    return None


def estimate_shot_speed_kmh(
    contact_frame: int,
    next_contact_frame: Optional[int],
    ball_records: Sequence[Dict[str, Any]],
    court_homography: Optional[np.ndarray],
    fps: float,
    max_window_frames: int = 6,
) -> Optional[float]:
    """
    Ước lượng tốc độ cầu chiếu trên mặt sân 2D (km/h) ngay sau thời điểm chạm cầu.
    Trả về None nếu không có homography hoặc không đủ điểm quan sát hợp lệ.
    """
    if court_homography is None or fps <= 0 or not ball_records:
        return None

    search_end = (
        min(len(ball_records) - 1, next_contact_frame - 1)
        if next_contact_frame is not None
        else min(len(ball_records) - 1, contact_frame + max_window_frames * 2)
    )
    if search_end <= contact_frame + 1:
        return None

    # Tìm điểm quan sát đầu tiên gần contact_frame
    start_idx: Optional[int] = None
    for idx in range(max(0, contact_frame), min(search_end, contact_frame + 3) + 1):
        if ball_records[idx].get("Visibility", 0):
            start_idx = idx
            break
    if start_idx is None:
        return None

    # Chọn điểm cuối trong cửa sổ ngắn ngay sau khi rời vợt (tối thiểu cách 2 frame để giảm nhiễu pixel)
    target_end = min(search_end, start_idx + max_window_frames)
    end_idx: Optional[int] = None
    for idx in range(target_end, start_idx + 1, -1):
        if ball_records[idx].get("Visibility", 0):
            end_idx = idx
            break
    if end_idx is None:
        return None

    pts = np.array(
        [
            [[float(ball_records[start_idx]["X"]), float(ball_records[start_idx]["Y"])]],
            [[float(ball_records[end_idx]["X"]), float(ball_records[end_idx]["Y"])]],
        ],
        dtype=np.float32,
    )
    mapped = cv2.perspectiveTransform(pts, court_homography)
    p0 = mapped[0, 0]
    p1 = mapped[1, 0]
    if not (np.isfinite(p0).all() and np.isfinite(p1).all()):
        return None

    for px, py in (p0, p1):
        if not (-2.0 <= px <= 8.1 and -2.0 <= py <= 15.4):
            return None

    dist_m = float(np.linalg.norm(p1 - p0))
    dt_s = float(end_idx - start_idx) / float(fps)
    if dt_s <= 0:
        return None
    speed_kmh = (dist_m / dt_s) * 3.6
    if speed_kmh > 450.0:
        return None
    return speed_kmh


def _build_shuttleset_features(
    candidate: ContactCandidate,
    next_contact_frame: Optional[int],
    ball_records: Sequence[Dict[str, Any]],
    pose_records: Sequence[Dict[str, Any]],
    court_homography: Optional[np.ndarray],
    frame_shape: Tuple[int, int],
    fps: float,
) -> ShotFeatures:
    player_side = candidate.player_side or "bottom"
    opponent_side = "bottom" if player_side == "top" else "top"

    hitter = _nearest_pose_frame(pose_records, candidate.frame, player_side)
    opponent = _nearest_pose_frame(pose_records, candidate.frame, opponent_side)

    player_area = _pixel_to_court_area(
        hitter.get("feet_pos") if hitter else None,
        player_side,
        court_homography,
        frame_shape,
    )
    opponent_area = _pixel_to_court_area(
        opponent.get("feet_pos") if opponent else None,
        opponent_side,
        court_homography,
        frame_shape,
    )

    # Tìm điểm rơi của cầu ở cuối quỹ đạo trên phần sân đối thủ trước pha chạm tiếp theo
    search_end = (
        min(len(ball_records) - 1, next_contact_frame - 1)
        if next_contact_frame is not None
        else min(len(ball_records) - 1, candidate.frame + max(10, int(round(fps * 1.5))))
    )
    landing_area: Optional[int] = None
    for idx in range(search_end, candidate.frame, -1):
        rec = ball_records[idx]
        if not rec.get("Visibility", 0):
            continue
        candidate_area = _pixel_to_court_area(
            (float(rec["X"]), float(rec["Y"])),
            opponent_side,
            court_homography,
            frame_shape,
        )
        if candidate_area is not None:
            landing_area = candidate_area
            break

    # Nếu điểm cầu bị lệch phối cảnh 3D ra ngoài biên lúc đối thủ đánh trả,
    # dùng vị trí chân đối thủ (nằm trên mặt sân z=0) tại pha chạm tiếp theo.
    if landing_area is None and next_contact_frame is not None:
        next_opponent = _nearest_pose_frame(pose_records, next_contact_frame, opponent_side)
        if next_opponent and next_opponent.get("feet_pos") is not None:
            landing_area = _pixel_to_court_area(
                next_opponent["feet_pos"],
                opponent_side,
                court_homography,
                frame_shape,
            )

    # Ước lượng độ cao tiếp xúc (1 = đánh cao/trên vai, 2 = đánh thấp/dưới vai)
    landing_height: Optional[int] = None
    if hitter and hitter.get("shoulder_y") is not None and hitter.get("wrists"):
        min_wrist_y = min(float(w[1]) for w in hitter["wrists"])
        landing_height = 1 if min_wrist_y <= float(hitter["shoulder_y"]) else 2

    return ShotFeatures(
        player_area=player_area,
        opponent_area=opponent_area,
        landing_area=landing_area,
        landing_height=landing_height,
    )


def recognize_video(
    video_path: Path,
    output_path: Path,
    shot_backend: str = "shuttleset",
    shot_weights: Path = Path("weights/shot_classifier.pt"),
    shot_model_id: str = DEFAULT_MODEL_ID,
    shot_model_revision: str = DEFAULT_MODEL_REVISION,
    shot_confidence: float = 0.35,
    pose_model_path: Path = Path("weights/yolov8n-pose.pt"),
    pose_device: Optional[str] = None,
    ball_backend: str = "tracknetv3",
    ball_engine: str = "auto",
    ball_device: str = "auto",
    ball_weights: Optional[Path] = None,
    court_detection: str = "auto",
    court_min_confidence: float = 0.65,
    max_frames: Optional[int] = None,
    video_output_path: Optional[Path] = None,
) -> Dict[str, Any]:
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames phải lớn hơn 0")
    if not 0.0 <= shot_confidence <= 1.0:
        raise ValueError("shot_confidence phải nằm trong [0, 1]")
    if shot_backend not in ("shuttleset", "videomae"):
        raise ValueError(f"shot_backend không hợp lệ: {shot_backend}")
    width, height, fps, total_frames = _read_video_metadata(video_path)
    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    court_homography: Optional[np.ndarray] = None
    if court_detection == "auto":
        court_detector = CourtDetector(
            CourtDetectorConfig(min_confidence=court_min_confidence)
        )
        if court_detector.detect_video(str(video_path), frame_limit=total_frames):
            court_homography = court_detector.homography
            print(
                f"--> Court homography: confidence={court_detector.confidence:.2f} "
                f"({court_detector.video_consensus_count}/{court_detector.video_sample_count})"
            )
        else:
            print(
                f"--> Chưa lấy được homography sân ({court_detector.failure_reason}), "
                "dùng tọa độ ảnh tương đối."
            )

    ball_records = track_shuttlecock(
        video_path=video_path,
        backend=ball_backend,
        engine=ball_engine,
        device=ball_device,
        weights=ball_weights,
        output_dir=None,
        max_frames=max_frames,
        max_interp_gap=6,
        smooth_window=5,
    )
    pose_records = extract_pose_hands(
        video_path=video_path,
        model_path=pose_model_path,
        max_frames=max_frames,
        device=pose_device,
        court_homography=court_homography,
    )
    candidates = detect_contact_candidates(ball_records, pose_records)

    events: List[Dict[str, Any]] = []
    if candidates:
        if shot_backend == "shuttleset":
            shot_weights_path = Path(shot_weights)
            if not shot_weights_path.is_file():
                raise FileNotFoundError(
                    f"Không tìm thấy checkpoint ShuttleSet tại {shot_weights_path}. "
                    "Hãy chạy src/shot_classifier/train.py trước."
                )
            shuttleset_clf = ShotClassifier(shot_weights_path)
            for idx, candidate in enumerate(
                tqdm(candidates, desc="Classify shots (ShuttleSet)", unit="event")
            ):
                next_frame = (
                    candidates[idx + 1].frame if idx + 1 < len(candidates) else None
                )
                features = _build_shuttleset_features(
                    candidate=candidate,
                    next_contact_frame=next_frame,
                    ball_records=ball_records,
                    pose_records=pose_records,
                    court_homography=court_homography,
                    frame_shape=(height, width),
                    fps=fps,
                )
                prediction = shuttleset_clf.predict(
                    features,
                    min_confidence=shot_confidence,
                )
                speed_kmh = estimate_shot_speed_kmh(
                    candidate.frame,
                    next_frame,
                    ball_records,
                    court_homography,
                    fps,
                )
                events.append(
                    {
                        "contact_frame": candidate.frame,
                        "time_seconds": round(candidate.frame / fps, 3),
                        "contact_confidence": round(candidate.confidence, 4),
                        "player_side": candidate.player_side,
                        "player_area": features.player_area,
                        "opponent_area": features.opponent_area,
                        "landing_area": features.landing_area,
                        "speed_kmh": round(speed_kmh, 1) if speed_kmh is not None else None,
                        "shot": prediction.label,
                        "shot_confidence": round(prediction.confidence, 4),
                        "other_probability": round(
                            prediction.other_probability,
                            4,
                        ),
                        "probabilities": {
                            label: round(score, 4)
                            for label, score in prediction.probabilities.items()
                        },
                    }
                )
        else:
            classifier = PretrainedVideoShotClassifier(
                model_id=shot_model_id,
                revision=shot_model_revision,
            )
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                raise RuntimeError(f"Không thể mở video để phân loại: {video_path}")
            try:
                for idx, candidate in enumerate(
                    tqdm(candidates, desc="Classify shot clips", unit="event")
                ):
                    next_frame = (
                        candidates[idx + 1].frame if idx + 1 < len(candidates) else None
                    )
                    clip = _load_contact_clip(
                        capture,
                        candidate.frame,
                        total_frames,
                    )
                    prediction = classifier.predict_clip(
                        clip,
                        min_confidence=shot_confidence,
                    )
                    speed_kmh = estimate_shot_speed_kmh(
                        candidate.frame,
                        next_frame,
                        ball_records,
                        court_homography,
                        fps,
                    )
                    events.append(
                        {
                            "contact_frame": candidate.frame,
                            "time_seconds": round(candidate.frame / fps, 3),
                            "contact_confidence": round(candidate.confidence, 4),
                            "player_side": candidate.player_side,
                            "speed_kmh": round(speed_kmh, 1) if speed_kmh is not None else None,
                            "shot": prediction.label,
                            "shot_confidence": round(prediction.confidence, 4),
                            "other_probability": round(
                                prediction.other_probability,
                                4,
                            ),
                            "probabilities": {
                                label: round(score, 4)
                                for label, score in prediction.probabilities.items()
                            },
                        }
                    )
            finally:
                capture.release()

    report = {
        "video": str(video_path),
        "fps": fps,
        "frames_processed": min(len(ball_records), len(pose_records)),
        "shot_backend": shot_backend,
        "shot_model": str(shot_weights) if shot_backend == "shuttleset" else shot_model_id,
        "court_calibrated": court_homography is not None,
        "events": events,
    }
    if shot_backend == "videomae":
        report["shot_model_revision"] = shot_model_revision
    output_path.parent.mkdir(parents=True, exist_ok=True)
    video_output_path = video_output_path or output_path.with_name(
        f"{video_path.stem}_shot_overlay.mp4"
    )
    render_shot_video(video_path, events, video_output_path, max_frames=max_frames)
    report["overlay_video"] = str(video_output_path)
    with output_path.open("w", encoding="utf-8") as json_file:
        json.dump(report, json_file, ensure_ascii=False, indent=2)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Locate shuttle contacts and classify badminton shots from video"
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON report path; defaults to output/<video>_shot_events.json",
    )
    parser.add_argument(
        "--video-output",
        type=Path,
        default=None,
        help="Annotated video path; defaults to output/<video>_shot_overlay.mp4",
    )
    parser.add_argument(
        "--shot-backend",
        choices=("shuttleset", "videomae"),
        default="shuttleset",
    )
    parser.add_argument(
        "--shot-weights",
        type=Path,
        default=Path("weights/shot_classifier.pt"),
    )
    parser.add_argument("--shot-model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--shot-model-revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--shot-confidence", type=float, default=0.35)
    parser.add_argument(
        "--pose-model",
        type=Path,
        default=Path("weights/yolov8n-pose.pt"),
    )
    parser.add_argument("--pose-device", default=None)
    parser.add_argument(
        "--ball-backend",
        choices=("tracknetv3", "attention"),
        default="tracknetv3",
    )
    parser.add_argument(
        "--ball-engine",
        choices=("auto", "openvino", "torch"),
        default="auto",
    )
    parser.add_argument(
        "--ball-device",
        choices=("auto", "CPU", "GPU"),
        default="auto",
    )
    parser.add_argument("--ball-weights", type=Path, default=None)
    parser.add_argument(
        "--court-detection",
        choices=("auto", "off"),
        default="auto",
    )
    parser.add_argument("--court-min-confidence", type=float, default=0.65)
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    output_path = args.output or Path("output") / (
        f"{args.video.stem}_shot_events.json"
    )
    report = recognize_video(
        video_path=args.video,
        output_path=output_path,
        shot_backend=args.shot_backend,
        shot_weights=args.shot_weights,
        shot_model_id=args.shot_model,
        shot_model_revision=args.shot_model_revision,
        shot_confidence=args.shot_confidence,
        pose_model_path=args.pose_model,
        pose_device=args.pose_device,
        ball_backend=args.ball_backend,
        ball_engine=args.ball_engine,
        ball_device=args.ball_device,
        ball_weights=args.ball_weights,
        court_detection=args.court_detection,
        court_min_confidence=args.court_min_confidence,
        max_frames=args.max_frames,
        video_output_path=args.video_output,
    )
    print(f"Shot event report: {output_path}")
    print(f"Contact candidates: {len(report['events'])}")


if __name__ == "__main__":
    main()
