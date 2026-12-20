"""Track badminton players and render their court-space movement."""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pose_and_court.court_detector import (
    MANUAL_REGION_CHOICES,
    CourtDetector,
    CourtDetectorConfig,
    select_points_interactively,
)
from src.pose_and_court.court_reference import BadmintonCourtReference
from src.pose_and_court.player_pose import (
    BadmintonPlayerTracker,
    draw_player_skeleton,
)

PLAYER_COLORS = {
    "top": (255, 215, 0),
    "bottom": (0, 140, 255),
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect a badminton court, track players, and map movement in meters"
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("Dataset/testvideo.mp4"),
        help="Input video"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="weights/yolov8n-pose.pt",
        help="YOLO pose model path"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Directory for the annotated video and court-coordinate JSON"
    )
    parser.add_argument(
        "--court_detection",
        choices=("auto", "manual"),
        default="auto",
        help="Automatic fixed-camera consensus or manual court calibration"
    )
    parser.add_argument(
        "--court_min_confidence",
        type=float,
        default=0.65,
        help="Minimum confidence for automatic court calibration"
    )
    parser.add_argument(
        "--court_roi",
        type=float,
        nargs=4,
        default=None,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Normalized ROI for court detection"
    )
    parser.add_argument(
        "--court_manual_frame",
        type=int,
        default=0,
        help="Zero-based frame used for manual calibration"
    )
    parser.add_argument(
        "--court_manual_mode",
        choices=("corners", "edges"),
        default="corners",
        help="Select four corners or eight points on the four court edges"
    )
    parser.add_argument(
        "--court_manual_region",
        choices=[name for _, name, _ in MANUAL_REGION_CHOICES],
        default="full",
        help="Court region represented by the manual points"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="YOLO person confidence threshold"
    )
    parser.add_argument(
        "--kpt_conf",
        type=float,
        default=0.40,
        help="Pose keypoint confidence threshold"
    )
    parser.add_argument(
        "--max_track_distance",
        type=float,
        default=0.20,
        help="Maximum player displacement per frame, normalized by frame diagonal"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Process only the first N frames"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device, such as cpu or cuda"
    )
    return parser.parse_args(argv)


def _read_video_info(video_path: Path) -> Tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if width < 1 or height < 1 or frame_count < 1:
        raise RuntimeError(f"Video has invalid metadata: {video_path}")
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    return width, height, fps, frame_count


def _manual_court_calibration(
    detector: CourtDetector,
    video_path: Path,
    frame_index: int,
    initial_mode: str,
    initial_region: str
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video for manual calibration: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        read_ok, frame = cap.read()
    finally:
        cap.release()

    if not read_ok or frame is None:
        raise RuntimeError(f"Could not read calibration frame {frame_index}")
    selection = select_points_interactively(
        frame,
        initial_region=initial_region,
        initial_mode=initial_mode
    )
    if selection is None:
        raise RuntimeError("Manual court calibration was cancelled")

    points, region, mode = selection
    calibrated = (
        detector.calibrate_from_points(points, region=region)
        if mode == "corners"
        else detector.calibrate_from_edges(points, region=region)
    )
    if not calibrated or detector.homography is None:
        raise RuntimeError(
            f"Manual court calibration failed: {detector.failure_reason}"
        )
    return detector.homography.copy()


def _calibrate_court(
    video_path: Path,
    frame_limit: int,
    args: argparse.Namespace
) -> Tuple[CourtDetector, np.ndarray]:
    config = CourtDetectorConfig(
        min_confidence=args.court_min_confidence,
        roi=tuple(args.court_roi) if args.court_roi is not None else None
    )
    detector = CourtDetector(config)

    if args.court_detection == "auto":
        if not detector.detect_video(str(video_path), frame_limit=frame_limit):
            raise RuntimeError(
                "Automatic court calibration failed "
                f"({detector.failure_reason}; confidence={detector.confidence:.2f}). "
                "Retry with --court_detection manual."
            )
        if detector.homography is None:
            raise RuntimeError("Court detector succeeded without a homography")
        print(
            "--> Court calibrated from video: "
            f"{detector.video_consensus_count}/{detector.video_sample_count} "
            f"consistent frames, confidence={detector.confidence:.2f}"
        )
        return detector, detector.homography.copy()

    if args.court_manual_frame < 0 or args.court_manual_frame >= frame_limit:
        raise ValueError(
            f"court_manual_frame must be within 0..{frame_limit - 1}"
        )
    homography = _manual_court_calibration(
        detector,
        video_path,
        args.court_manual_frame,
        args.court_manual_mode,
        args.court_manual_region
    )
    print(f"--> Court manually calibrated from frame {args.court_manual_frame}")
    return detector, homography


def _project_to_court(
    image_position: Sequence[float],
    homography: np.ndarray,
    court: BadmintonCourtReference
) -> Optional[List[float]]:
    point = np.asarray([[image_position]], dtype=np.float32)
    projected = cv2.perspectiveTransform(point, homography)[0, 0]
    if not np.isfinite(projected).all():
        return None

    x, y = map(float, projected)
    tolerance = 0.05
    if (
        x < -tolerance
        or x > court.WIDTH + tolerance
        or y < -tolerance
        or y > court.LENGTH + tolerance
    ):
        return None
    return [
        min(max(x, 0.0), court.WIDTH),
        min(max(y, 0.0), court.LENGTH),
    ]


def _court_pixel(
    position_m: Sequence[float],
    scale: float,
    padding: float
) -> Tuple[int, int]:
    return (
        int(round(padding + position_m[0] * scale)),
        int(round(padding + position_m[1] * scale)),
    )


class CourtMinimap:
    def __init__(
        self,
        court: BadmintonCourtReference,
        frame_shape: Tuple[int, ...]
    ):
        court_image, metadata = court.build_2d_court_image(scale=40, padding=30)
        frame_height, frame_width = frame_shape[:2]
        self._panel_margin = 8
        self._panel_padding = 8
        header_height = 26
        max_panel_width = max(
            1,
            min(frame_width - 2 * self._panel_margin, round(frame_width * 0.30))
        )
        max_panel_height = max(
            1,
            min(frame_height - 2 * self._panel_margin, round(frame_height * 0.72))
        )
        max_map_width = max(1, max_panel_width - 2 * self._panel_padding)
        max_map_height = max(
            1,
            max_panel_height - header_height - 2 * self._panel_padding
        )
        resize_scale = min(
            max_map_width / court_image.shape[1],
            max_map_height / court_image.shape[0]
        )
        resized_width = max(1, int(round(court_image.shape[1] * resize_scale)))
        resized_height = max(1, int(round(court_image.shape[0] * resize_scale)))
        self._court_image = cv2.resize(
            court_image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA
        )
        self._trail_layer = np.zeros_like(self._court_image)
        self._scale = metadata["scale"] * resize_scale
        self._padding = metadata["padding"] * resize_scale
        self._last_pixels: Dict[str, Optional[Tuple[int, int]]] = {
            "top": None,
            "bottom": None,
        }
        self._panel_width = resized_width + 2 * self._panel_padding
        self._panel_height = resized_height + header_height + 2 * self._panel_padding
        self._header_height = header_height
        self._frame_width = frame_width
        self._court = court

    def draw(
        self,
        frame: np.ndarray,
        player_positions: Dict[str, Optional[List[float]]]
    ) -> np.ndarray:
        for side, position in player_positions.items():
            pixel = (
                _court_pixel(position, self._scale, self._padding)
                if position is not None
                else None
            )
            previous = self._last_pixels[side]
            if pixel is not None and previous is not None:
                cv2.line(
                    self._trail_layer,
                    previous,
                    pixel,
                    PLAYER_COLORS[side],
                    3,
                    cv2.LINE_AA
                )
            self._last_pixels[side] = pixel

        court_image = cv2.add(self._court_image, self._trail_layer)
        for side, position in player_positions.items():
            if position is None:
                continue
            pixel = _court_pixel(position, self._scale, self._padding)
            cv2.circle(court_image, pixel, 6, PLAYER_COLORS[side], -1, cv2.LINE_AA)
            cv2.circle(court_image, pixel, 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                court_image,
                "P1" if side == "top" else "P2",
                (pixel[0] + 6, pixel[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        panel_width = self._panel_width
        panel_height = self._panel_height
        x0 = max(
            0,
            self._frame_width - panel_width - self._panel_margin
        )
        y0 = self._panel_margin
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (x0, y0),
            (x0 + panel_width, y0 + panel_height),
            (20, 20, 20),
            -1
        )
        cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
        cv2.putText(
            frame,
            f"Court map: {self._court.WIDTH:.2f} x {self._court.LENGTH:.2f} m",
            (x0 + self._panel_padding, y0 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )
        map_x = x0 + self._panel_padding
        map_y = y0 + self._header_height
        map_height, map_width = court_image.shape[:2]
        frame[map_y:map_y + map_height, map_x:map_x + map_width] = court_image
        return frame


def process_video(args: argparse.Namespace) -> Tuple[Path, Path]:
    video_path = Path(args.video)
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max_frames must be greater than zero")
    frame_width, frame_height, fps, total_frames = _read_video_info(video_path)
    frame_limit = min(args.max_frames, total_frames) if args.max_frames else total_frames
    court_detector, court_homography = _calibrate_court(
        video_path,
        frame_limit,
        args
    )
    if court_detector.corners_cam is None:
        raise RuntimeError("Court calibration did not produce image-space corners")
    court = BadmintonCourtReference()
    tracker = BadmintonPlayerTracker(
        model_name=args.model,
        conf_thresh=args.conf,
        kpt_thresh=args.kpt_conf,
        device=args.device,
        max_track_distance=args.max_track_distance
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_video = args.output_dir / f"{video_path.stem}_court_pose.mp4"
    output_json = args.output_dir / f"{video_path.stem}_court_pose.json"
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {output_video}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        writer.release()
        raise RuntimeError(f"Could not reopen video: {video_path}")

    minimap = CourtMinimap(court, (frame_height, frame_width, 3))
    frame_records = []
    progress = tqdm(total=frame_limit, desc="[Court + Pose]", unit="frame")
    frame_index = 0
    try:
        while frame_index < frame_limit:
            read_ok, frame = cap.read()
            if not read_ok or frame is None:
                break

            results = tracker.model.predict(
                source=frame,
                conf=args.conf,
                verbose=False,
                device=args.device
            )[0]
            player1, player2 = tracker.filter_two_players(
                results,
                frame.shape,
                court_homography=court_homography
            )

            frame = court_detector.draw_detected_court(frame)
            for side, player, label in (
                ("top", player1, "Player 1 [Top]"),
                ("bottom", player2, "Player 2 [Bottom]"),
            ):
                if player is not None:
                    draw_player_skeleton(
                        frame,
                        player,
                        PLAYER_COLORS[side],
                        label,
                        args.kpt_conf
                    )

            player_positions = {
                "top": (
                    _project_to_court(player1["feet_pos"], court_homography, court)
                    if player1 is not None
                    else None
                ),
                "bottom": (
                    _project_to_court(player2["feet_pos"], court_homography, court)
                    if player2 is not None
                    else None
                ),
            }
            frame = minimap.draw(frame, player_positions)
            writer.write(frame)
            frame_records.append({
                "frame": frame_index,
                "player1_court_m": player_positions["top"],
                "player2_court_m": player_positions["bottom"],
            })
            frame_index += 1
            progress.update(1)
    finally:
        progress.close()
        cap.release()
        writer.release()

    if frame_index == 0:
        raise RuntimeError(f"No readable frames in video: {video_path}")

    payload = {
        "court_dimensions_m": {
            "width": court.WIDTH,
            "length": court.LENGTH,
        },
        "coordinate_origin": "top-left court corner; x across width, y along length",
        "court_corners_image_px": court_detector.corners_cam.tolist(),
        "processed_frames": frame_records,
    }
    with output_json.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)

    print(f"--> Tracked video: {output_video}")
    print(f"--> Court coordinates: {output_json}")
    print(f"--> Processed {frame_index}/{frame_limit} frames")
    return output_video, output_json


def main() -> None:
    process_video(parse_args())


if __name__ == "__main__":
    main()
