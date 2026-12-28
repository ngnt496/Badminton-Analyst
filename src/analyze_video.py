"""
Pipeline tổng hợp phân tích video cầu lông:
- Nhận diện sân (CourtDetector) & suy ra Homography
- Theo dõi 2 VĐV (BadmintonPlayerTracker): chỉ vẽ vòng tròn dưới chân, không vẽ khung xương
- Theo dõi cầu (TrackNetV3 + nội suy + làm mượt) và vẽ quỹ đạo cầu lên video
- Phát hiện pha chạm cầu + phân loại cú đánh (ShuttleSet) + ước lượng tốc độ cầu + hiển thị bảng/banner Shot Events
- Sinh ảnh Heatmap vị trí di chuyển của 2 VĐV trên sân 2D cho mỗi video

Sử dụng:
    python src/analyze_video.py --video Dataset/Test/match1/video/1_05_02.mp4
"""

import argparse
from collections import deque
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pose_and_court.court_detector import CourtDetector, CourtDetectorConfig
from src.pose_and_court.court_reference import BadmintonCourtReference
from src.pose_and_court.player_pose import BadmintonPlayerTracker
from src.shot_classifier.event_detector import detect_contact_candidates
from src.shot_classifier.recognize_video import (
    _build_shuttleset_features,
    _player_hands,
    _read_video_metadata,
    estimate_shot_speed_kmh,
    refine_shot_prediction,
)
from src.shot_classifier.shot_classifier import ShotClassifier
from src.shot_classifier.visualization import draw_shot_table
from src.shuttlecock_tracker.predict import _draw_trajectory, track_shuttlecock

COLOR_P1 = (255, 215, 0)
COLOR_P2 = (0, 140, 255)


def draw_player_foot_circle(
    frame: np.ndarray,
    player: Dict[str, Any],
    color: Tuple[int, int, int],
    label: str,
) -> None:
    """Chỉ vẽ vòng tròn tiếp đất dưới chân VĐV và nhãn tên, không vẽ khung xương."""
    fx, fy = int(round(player["feet_pos"][0])), int(round(player["feet_pos"][1]))
    cv2.ellipse(frame, (fx, fy), (22, 9), 0, 0, 360, color, 2, cv2.LINE_AA)
    cv2.circle(frame, (fx, fy), 4, (0, 0, 255), -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        label,
        (fx - 14, fy - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        2,
        cv2.LINE_AA,
    )


def draw_shuttle_contact_effect(
    frame: np.ndarray,
    events: Sequence[Dict[str, Any]],
    ball_records: Sequence[Dict[str, Any]],
    frame_idx: int,
    effect_frames: int = 6,
) -> None:
    """Vẽ hiệu ứng vòng sáng nhẹ quanh cầu tại thời điểm chạm cầu."""
    for event in events:
        contact_frame = event.get("contact_frame")
        if contact_frame is None:
            continue
        delta = frame_idx - int(contact_frame)
        if not (0 <= delta <= effect_frames):
            continue
        if not (0 <= int(contact_frame) < len(ball_records)):
            continue
        rec = ball_records[int(contact_frame)]
        if not rec.get("Visibility", 0):
            continue

        cx, cy = int(round(rec["X"])), int(round(rec["Y"]))
        progress = delta / max(1, effect_frames)
        radius = int(round(12 + 14 * progress))
        alpha = max(0.15, 0.70 * (1.0 - progress))
        color = COLOR_P1 if event.get("player_side") == "top" else COLOR_P2

        overlay = frame.copy()
        cv2.circle(overlay, (cx, cy), radius, color, 2, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), max(4, radius // 2), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)


def build_player_heatmap(
    feet_positions: Dict[str, List[Tuple[float, float]]],
    output_path: Path,
    court_homography: Optional[np.ndarray],
    reference_frame: Optional[np.ndarray] = None,
) -> Path:
    """Tạo ảnh heatmap di chuyển của 2 VĐV trên sân 2D chuẩn (hoặc nền frame nếu thiếu homography)."""
    court_ref = BadmintonCourtReference()
    if court_homography is not None:
        base_img, meta = court_ref.build_2d_court_image(scale=45, padding=40)
        scale = meta["scale"]
        padding = meta["padding"]
        img_h, img_w = base_img.shape[:2]

        def map_points(pts: List[Tuple[float, float]]) -> List[Tuple[int, int]]:
            if not pts:
                return []
            arr = np.asarray(pts, dtype=np.float32).reshape(1, -1, 2)
            mapped = cv2.perspectiveTransform(arr, court_homography)[0]
            out: List[Tuple[int, int]] = []
            for mx, my in mapped:
                if not (np.isfinite(mx) and np.isfinite(my)):
                    continue
                px = int(round(padding + float(mx) * scale))
                py = int(round(padding + float(my) * scale))
                if 0 <= px < img_w and 0 <= py < img_h:
                    out.append((px, py))
            return out
    else:
        if reference_frame is None:
            raise ValueError("Cần reference_frame khi không có court_homography")
        base_img = reference_frame.copy()
        img_h, img_w = base_img.shape[:2]

        def map_points(pts: List[Tuple[float, float]]) -> List[Tuple[int, int]]:
            return [
                (int(round(px)), int(round(py)))
                for px, py in pts
                if 0 <= px < img_w and 0 <= py < img_h
            ]

    density = np.zeros((img_h, img_w), dtype=np.float32)
    for side in ("top", "bottom"):
        for px, py in map_points(feet_positions.get(side, [])):
            density[py, px] += 1.0

    result_img = base_img.copy()
    if float(density.max()) > 0.0:
        sigma = max(10.0, min(img_w, img_h) * 0.035)
        ksize = int(round(sigma * 6)) | 1
        blurred = cv2.GaussianBlur(density, (ksize, ksize), sigma)
        norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        colored_map = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        alpha = (norm.astype(np.float32) / 255.0)[..., None] * 0.72
        blended = (
            result_img.astype(np.float32) * (1.0 - alpha)
            + colored_map.astype(np.float32) * alpha
        )
        result_img = np.clip(blended, 0, 255).astype(np.uint8)

    cv2.putText(
        result_img,
        "PLAYER MOVEMENT HEATMAP",
        (16, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), result_img):
        raise RuntimeError(f"Không lưu được ảnh heatmap: {output_path}")
    return output_path


def _transcode_to_h264(mp4_path: Path) -> bool:
    """Chuyển video mp4v sang H.264 (yuv420p) để phát trực tiếp trên trình duyệt web."""
    ffmpeg_exe: Optional[str] = None
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return False

    temp_path = mp4_path.with_name(f"{mp4_path.stem}_h264_tmp.mp4")
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(mp4_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(temp_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode == 0 and temp_path.is_file() and temp_path.stat().st_size > 0:
        temp_path.replace(mp4_path)
        return True
    if temp_path.exists():
        temp_path.unlink(missing_ok=True)
    return False


def _extract_poses_and_feet(
    video_path: Path,
    pose_model_path: Path,
    max_frames: Optional[int],
    confidence: float,
    keypoint_confidence: float,
    device: Optional[str],
    court_homography: Optional[np.ndarray],
    progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
) -> Tuple[List[Dict[str, Any]], List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]], Dict[str, List[Tuple[float, float]]]]:
    tracker = BadmintonPlayerTracker(
        model_name=str(pose_model_path),
        conf_thresh=confidence,
        kpt_thresh=keypoint_confidence,
        device=device,
    )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_path}")

    pose_cues: List[Dict[str, Any]] = []
    frame_players: List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = []
    feet_positions: Dict[str, List[Tuple[float, float]]] = {"top": [], "bottom": []}
    total = max_frames or int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    progress = tqdm(total=total or None, desc="Player pose", unit="frame")
    try:
        while max_frames is None or len(pose_cues) < max_frames:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            result = tracker.model.predict(
                source=frame,
                conf=confidence,
                verbose=False,
                device=device,
            )[0]
            p1, p2 = tracker.filter_two_players(
                result,
                frame.shape,
                court_homography=court_homography,
            )
            pose_cues.append({"top": _player_hands(p1), "bottom": _player_hands(p2)})
            frame_players.append((p1, p2))
            if p1 is not None and p1.get("feet_pos"):
                feet_positions["top"].append((float(p1["feet_pos"][0]), float(p1["feet_pos"][1])))
            if p2 is not None and p2.get("feet_pos"):
                feet_positions["bottom"].append((float(p2["feet_pos"][0]), float(p2["feet_pos"][1])))
            progress.update(1)
            if progress_callback is not None and (
                len(pose_cues) % 5 == 0 or (total and len(pose_cues) == total)
            ):
                progress_callback(len(pose_cues), total)
    finally:
        progress.close()
        capture.release()

    if not pose_cues:
        raise RuntimeError(f"Không đọc được frame nào từ video: {video_path}")
    return pose_cues, frame_players, feet_positions


def analyze_video(
    video_path: Path,
    output_dir: Path = Path("output"),
    shot_weights: Path = Path("weights/shot_classifier.pt"),
    shot_confidence: float = 0.30,
    pose_model_path: Path = Path("weights/yolov8n-pose.pt"),
    pose_device: Optional[str] = None,
    ball_backend: str = "tracknetv3",
    ball_engine: str = "auto",
    ball_device: str = "auto",
    ball_weights: Optional[Path] = None,
    court_detection: str = "auto",
    court_min_confidence: float = 0.65,
    max_interp_gap: int = 12,
    smooth_window: int = 5,
    tail_length: int = 10,
    max_frames: Optional[int] = None,
    progress_callback: Optional[Callable[[str, float], None]] = None,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline và xuất video tổng hợp, heatmap di chuyển và JSON."""
    def report_progress(stage_text: str, ratio: float) -> None:
        if progress_callback is not None:
            progress_callback(stage_text, max(0.0, min(1.0, float(ratio))))

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")
    if not Path(shot_weights).is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint ShuttleSet: {shot_weights}")

    width, height, fps, total_frames = _read_video_metadata(video_path)
    if max_frames is not None:
        total_frames = min(total_frames, max_frames)

    # 1. Nhận diện sân & Homography (0% -> 8%)
    report_progress("Bước 1/4: Đang nhận diện sân & tính toán Homography...", 0.02)
    court_homography: Optional[np.ndarray] = None
    if court_detection == "auto":
        detector = CourtDetector(CourtDetectorConfig(min_confidence=court_min_confidence))
        if detector.detect_video(str(video_path), frame_limit=total_frames):
            court_homography = detector.homography
            print(f"--> Court homography: confidence={detector.confidence:.2f}")
        else:
            print(f"--> Chưa tìm được homography sân ({detector.failure_reason})")
    report_progress("Bước 1/4: Hoàn tất nhận diện sân", 0.08)

    # 2. Theo dõi cầu (TrackNet + nội suy + làm mượt) (8% -> 55%)
    report_progress("Bước 2/4: Đang theo dõi cầu lông (TrackNetV3)...", 0.09)

    def _on_ball_progress(done: int, total: Optional[int]) -> None:
        denom = total or total_frames or 1
        frac = min(1.0, done / max(1, denom))
        report_progress(
            f"Bước 2/4: Đang theo dõi cầu ({done}/{denom} frames)...",
            0.09 + 0.46 * frac,
        )

    ball_records = track_shuttlecock(
        video_path=video_path,
        backend=ball_backend,
        engine=ball_engine,
        device=ball_device,
        weights=ball_weights,
        output_dir=None,
        max_frames=max_frames,
        max_interp_gap=max_interp_gap,
        smooth_window=smooth_window,
        progress_callback=_on_ball_progress,
    )

    # 3. Theo dõi VĐV (lấy vị trí chân & cổ tay) (55% -> 80%)
    report_progress("Bước 3/4: Đang nhận diện vị trí chân & tay VĐV...", 0.56)

    def _on_pose_progress(done: int, total: Optional[int]) -> None:
        denom = total or total_frames or 1
        frac = min(1.0, done / max(1, denom))
        report_progress(
            f"Bước 3/4: Đang theo dõi VĐV ({done}/{denom} frames)...",
            0.56 + 0.24 * frac,
        )

    pose_cues, frame_players, feet_positions = _extract_poses_and_feet(
        video_path=video_path,
        pose_model_path=pose_model_path,
        max_frames=max_frames,
        confidence=0.35,
        keypoint_confidence=0.40,
        device=pose_device,
        court_homography=court_homography,
        progress_callback=_on_pose_progress,
    )

    # 4. Phát hiện chạm cầu + phân loại ShuttleSet + ước lượng tốc độ cầu (80% -> 84%)
    report_progress("Bước 3/4: Đang phân loại cú đánh (ShuttleSet) & tính tốc độ...", 0.81)
    candidates = detect_contact_candidates(ball_records, pose_cues)
    classifier = ShotClassifier(shot_weights)
    events: List[Dict[str, Any]] = []
    for idx, candidate in enumerate(candidates):
        next_frame = candidates[idx + 1].frame if idx + 1 < len(candidates) else None
        features = _build_shuttleset_features(
            candidate=candidate,
            next_contact_frame=next_frame,
            ball_records=ball_records,
            pose_records=pose_cues,
            court_homography=court_homography,
            frame_shape=(height, width),
            fps=fps,
            is_serve=1 if idx == 0 else 0,
        )
        prediction = classifier.predict(features, min_confidence=0.0)
        speed_kmh = estimate_shot_speed_kmh(
            candidate.frame,
            next_frame,
            ball_records,
            court_homography,
            fps,
        )
        prediction = refine_shot_prediction(
            prediction=prediction,
            contact_frame=candidate.frame,
            next_contact_frame=next_frame,
            ball_records=ball_records,
            speed_kmh=speed_kmh,
            fps=fps,
            min_confidence=shot_confidence,
        )
        events.append({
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
            "probabilities": {
                label: round(score, 4) for label, score in prediction.probabilities.items()
            },
        })

    # 5. Xuất video tổng hợp (quỹ đạo cầu mượt + vòng tròn chân VĐV + shot events)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_video = output_dir / f"{video_path.stem}_analyzed.mp4"
    out_heatmap = output_dir / f"{video_path.stem}_heatmap.jpg"
    out_json = output_dir / f"{video_path.stem}_analysis.json"

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Không thể mở video để render: {video_path}")
    writer = cv2.VideoWriter(
        str(out_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Không thể tạo video kết quả: {out_video}")

    trajectory = deque(maxlen=max(1, tail_length))
    first_frame: Optional[np.ndarray] = None
    render_limit = min(len(ball_records), len(frame_players))
    progress = tqdm(total=render_limit, desc="Render analyzed video", unit="frame")
    try:
        for frame_idx in range(render_limit):
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            if first_frame is None:
                first_frame = frame.copy()

            # Vẽ vòng tròn dưới chân 2 VĐV (không vẽ toàn bộ điểm khớp)
            p1, p2 = frame_players[frame_idx]
            if p1 is not None:
                draw_player_foot_circle(frame, p1, COLOR_P1, "P1")
            if p2 is not None:
                draw_player_foot_circle(frame, p2, COLOR_P2, "P2")

            # Vẽ đường cầu sau khi nội suy & làm mượt
            ball = ball_records[frame_idx]
            point = (int(ball["X"]), int(ball["Y"])) if ball.get("Visibility", 0) else None
            if point is not None:
                is_interp = bool(ball.get("Interpolated", False))
                ring_color = (255, 200, 0) if is_interp else (0, 255, 255)
                cv2.circle(frame, point, 8, ring_color, 2, cv2.LINE_AA)
                if not is_interp:
                    cv2.circle(frame, point, 4, (0, 0, 255), -1, cv2.LINE_AA)
            _draw_trajectory(frame, point, trajectory)
            draw_shuttle_contact_effect(frame, events, ball_records, frame_idx)

            # Vẽ bảng & banner sự kiện cú đánh
            draw_shot_table(frame, events, current_frame=frame_idx, fps=fps)
            writer.write(frame)
            progress.update(1)
            if frame_idx % 10 == 0 or frame_idx + 1 == render_limit:
                report_progress(
                    f"Bước 4/4: Đang kết xuất video ({frame_idx + 1}/{render_limit} frames)...",
                    0.84 + 0.11 * ((frame_idx + 1) / max(1, render_limit)),
                )
    finally:
        progress.close()
        capture.release()
        writer.release()

    report_progress("Bước 4/4: Đang chuyển mã H.264 để phát trực tiếp trên web...", 0.96)
    _transcode_to_h264(out_video)

    # 6. Xuất ảnh Heatmap cho video
    report_progress("Bước 4/4: Đang tạo ảnh Heatmap di chuyển...", 0.98)
    build_player_heatmap(
        feet_positions=feet_positions,
        output_path=out_heatmap,
        court_homography=court_homography,
        reference_frame=first_frame,
    )
    report_progress("Hoàn tất phân tích!", 1.0)

    report = {
        "video": str(video_path),
        "fps": fps,
        "frames_processed": render_limit,
        "court_calibrated": court_homography is not None,
        "analyzed_video": str(out_video),
        "heatmap_image": str(out_heatmap),
        "events": events,
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified Badminton Match Analyzer")
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--shot-weights", type=Path, default=Path("weights/shot_classifier.pt"))
    parser.add_argument("--shot-confidence", type=float, default=0.30)
    parser.add_argument("--pose-model", type=Path, default=Path("weights/yolov8n-pose.pt"))
    parser.add_argument("--pose-device", default=None)
    parser.add_argument("--ball-backend", choices=("tracknetv3", "attention"), default="tracknetv3")
    parser.add_argument("--ball-engine", choices=("auto", "openvino", "torch"), default="auto")
    parser.add_argument("--ball-device", choices=("auto", "CPU", "GPU"), default="auto")
    parser.add_argument("--ball-weights", type=Path, default=None)
    parser.add_argument("--court-detection", choices=("auto", "off"), default="auto")
    parser.add_argument("--court-min-confidence", type=float, default=0.65)
    parser.add_argument("--max-interp-gap", type=int, default=12)
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--tail-length", type=int, default=10)
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    report = analyze_video(
        video_path=args.video,
        output_dir=args.output_dir,
        shot_weights=args.shot_weights,
        shot_confidence=args.shot_confidence,
        pose_model_path=args.pose_model,
        pose_device=args.pose_device,
        ball_backend=args.ball_backend,
        ball_engine=args.ball_engine,
        ball_device=args.ball_device,
        ball_weights=args.ball_weights,
        court_detection=args.court_detection,
        court_min_confidence=args.court_min_confidence,
        max_interp_gap=args.max_interp_gap,
        smooth_window=args.smooth_window,
        tail_length=args.tail_length,
        max_frames=args.max_frames,
    )
    print(f"Analyzed video: {report['analyzed_video']}")
    print(f"Movement heatmap: {report['heatmap_image']}")
    print(f"Total shot events: {len(report['events'])}")


if __name__ == "__main__":
    main()
