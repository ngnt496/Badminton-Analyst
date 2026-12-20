"""Run pretrained TrackNet models on a video and export coordinates and an overlay.

Chạy thử: .\.venv\Scripts\python.exe src\shuttlecock_tracker\predict.py --video "Dataset\Test\match1\video\1_05_02.mp4" --output_dir "output""
"""
import argparse
import csv
from collections import deque
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.shuttlecock_tracker.tracknet_v3 import AttentionTrackNet, TrackNet

RESOLUTIONS = {
    256: (256, 144),
    384: (384, 216),
    512: (512, 288),
}
DEFAULT_THRESHOLDS = {256: 0.15, 384: 0.5, 512: 0.5}
DEFAULT_WEIGHTS = {
    "tracknetv3": Path("weights/tracknetv3/ckpts/TrackNet_best.pt"),
    "attention": Path("weights/tracknetv3_attention/model_best.pt"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pretrained badminton shuttlecock tracking"
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("Dataset/Test/match1/video/1_05_02.mp4"),
        help="Input video path"
    )
    parser.add_argument(
        "--backend",
        choices=("tracknetv3", "attention"),
        default="tracknetv3",
        help="Pretrained shuttlecock heatmap model"
    )
    parser.add_argument(
        "--engine",
        choices=("auto", "openvino", "torch"),
        default="auto",
        help="Inference runtime; auto prefers OpenVINO when installed"
    )
    parser.add_argument(
        "--device",
        choices=("auto", "CPU", "GPU"),
        default="auto",
        help="OpenVINO device; auto selects CPU (GPU may be slower for this model)"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Checkpoint path; defaults to the selected backend's checkpoint"
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("output"),
        help="Directory for the tracked video and coordinate CSV"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Minimum heatmap probability; defaults to a resolution-specific value"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        choices=tuple(RESOLUTIONS),
        default=None,
        help="Model input width (default 512)"
    )
    parser.add_argument(
        "--tail_length",
        type=int,
        default=10,
        help="Number of recent detections shown in the trajectory"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Number of frame windows per inference batch (default: 1)"
    )
    parser.add_argument(
        "--background_samples",
        type=int,
        default=64,
        help="Number of frames sampled for TrackNetV3's median background"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Process only the first N video frames"
    )
    parser.add_argument(
        "--max_interp_gap",
        type=int,
        default=12,
        help="Maximum consecutive missing frames to interpolate (0 disables interpolation)"
    )
    parser.add_argument(
        "--smooth_window",
        type=int,
        default=5,
        help="Odd smoothing window size over visible trajectory segments (1 disables smoothing)"
    )
    return parser.parse_args()


def _load_tracker(backend: str, weights_path: Path):
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {weights_path}")
    checkpoint = torch.load(
        str(weights_path),
        map_location="cpu",
        weights_only=True
    )

    if backend == "tracknetv3":
        metadata = checkpoint.get("param_dict", {})
        seq_len = int(metadata.get("seq_len", 8))
        bg_mode = metadata.get("bg_mode", "")
        if bg_mode not in ("", "concat", "subtract", "subtract_concat"):
            raise ValueError(f"Unsupported TrackNetV3 background mode: {bg_mode}")
        extra_channels = 3 if bg_mode == "concat" else 0
        if bg_mode == "subtract_concat":
            input_channels = seq_len * 4
        elif bg_mode == "subtract":
            input_channels = seq_len
        else:
            input_channels = seq_len * 3 + extra_channels
        model = TrackNet(input_channels, seq_len)
        state = checkpoint.get("model")
        if state is None:
            raise ValueError("TrackNetV3 checkpoint has no 'model' state dict")
        model.load_state_dict(state, strict=True)
        return model.eval(), seq_len, bg_mode, "rgb"

    if backend == "attention":
        metadata = checkpoint.get("param_dict", {})
        seq_len = int(metadata.get("num_frame", 3))
        if metadata.get("input_type", "2d") != "2d":
            raise ValueError("Only 2D Attention TrackNet checkpoints are supported")
        model = AttentionTrackNet(in_dim=seq_len * 3, out_dim=seq_len)
        state = checkpoint.get("model_state_dict")
        if state is None:
            raise ValueError("Attention checkpoint has no model_state_dict")
        model.load_state_dict(state, strict=True)
        return model.eval(), seq_len, "", "bgr"

    raise ValueError(f"Unsupported pretrained backend: {backend}")


def _estimate_background(
    video_path: Path,
    frame_count: int,
    max_samples: int,
    input_width: int,
    input_height: int
) -> np.ndarray:
    sample_count = min(max_samples, frame_count) if frame_count > 0 else max_samples
    if sample_count < 1:
        raise ValueError("background_samples must be at least 1")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not reopen video for background estimation: {video_path}")

    samples = []
    try:
        if frame_count > 0:
            indices = np.linspace(0, frame_count - 1, sample_count, dtype=np.int64)
        else:
            indices = np.arange(sample_count, dtype=np.int64)
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            samples.append(
                cv2.resize(
                    rgb,
                    (input_width, input_height),
                    interpolation=cv2.INTER_LINEAR
                )
            )
    finally:
        cap.release()

    if not samples:
        raise RuntimeError(f"Could not sample frames for the background: {video_path}")
    return np.median(np.stack(samples), axis=0).astype(np.uint8)


def _resize_frame(
    frame: np.ndarray,
    channel_order: str,
    input_width: int,
    input_height: int
) -> np.ndarray:
    if channel_order == "rgb":
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return cv2.resize(
        frame,
        (input_width, input_height),
        interpolation=cv2.INTER_LINEAR
    )


def draw_hud_panel(
    frame: np.ndarray,
    text_lines: List[Tuple[str, Tuple[int, int, int]]]
) -> None:
    panel_width = 340
    panel_height = 24 + len(text_lines) * 26
    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (15, 15),
        (15 + panel_width, 15 + panel_height),
        (25, 25, 25),
        -1
    )
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.rectangle(
        frame,
        (15, 15),
        (15 + panel_width, 15 + panel_height),
        (0, 230, 115),
        2
    )
    for index, (text, color) in enumerate(text_lines):
        cv2.putText(
            frame,
            text,
            (28, 40 + index * 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA
        )


def _make_model_input(
    frames: list,
    backend: str,
    bg_mode: str,
    background: Optional[np.ndarray]
) -> np.ndarray:
    if backend == "attention":
        channels = [frame.transpose(2, 0, 1) for frame in frames]
        return np.ascontiguousarray(
            np.concatenate(channels, axis=0),
            dtype=np.float32
        ) / 255.0

    frame_chw = [frame.transpose(2, 0, 1) for frame in frames]
    if bg_mode == "concat":
        if background is None:
            raise RuntimeError("TrackNetV3 concat mode requires a median background")
        channels = [background.transpose(2, 0, 1)] + frame_chw
    elif bg_mode == "subtract":
        if background is None:
            raise RuntimeError("TrackNetV3 subtract mode requires a median background")
        channels = [
            np.sum(np.abs(frame.astype(np.int16) - background.astype(np.int16)), axis=2)[
                None, ...
            ].astype(np.uint8)
            for frame in frames
        ]
    elif bg_mode == "subtract_concat":
        if background is None:
            raise RuntimeError("TrackNetV3 subtract_concat mode requires a median background")
        channels = []
        for frame, rgb_chw in zip(frames, frame_chw):
            difference = np.sum(
                np.abs(frame.astype(np.int16) - background.astype(np.int16)),
                axis=2
            ).astype(np.uint8)
            channels.extend((rgb_chw, difference[None, ...]))
    else:
        channels = frame_chw

    return np.ascontiguousarray(
        np.concatenate(channels, axis=0),
        dtype=np.float32
    ) / 255.0


class InferenceEngine:
    def __init__(
        self,
        model: torch.nn.Module,
        weights_path: Path,
        backend: str,
        input_channels: int,
        engine: str,
        device_preference: str,
        input_width: int,
        input_height: int
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if engine == "auto":
            try:
                import openvino  # noqa: F401
                engine = "openvino"
            except ImportError:
                engine = "torch"
        self.name = engine
        self.compiled = None
        self.request = None
        self.model = model

        if engine == "openvino":
            try:
                import openvino as ov
            except ImportError as exc:
                raise RuntimeError(
                    "OpenVINO is not installed. Install it with "
                    "'python -m pip install openvino' or use --engine torch."
                ) from exc

            core = ov.Core()
            checkpoint_stat = weights_path.stat()
            cache_path = (
                PROJECT_ROOT
                / "weights"
                / ".openvino_cache"
                / (
                    f"{backend}_{weights_path.stem}_{checkpoint_stat.st_size}_"
                    f"{checkpoint_stat.st_mtime_ns}_{input_channels}ch_"
                    f"{input_width}x{input_height}.xml"
                )
            )
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            if cache_path.is_file():
                ov_model = core.read_model(str(cache_path))
            else:
                example = torch.zeros(
                    1,
                    input_channels,
                    input_height,
                    input_width
                )
                ov_model = ov.convert_model(model, example_input=example)
                ov.save_model(ov_model, str(cache_path))

            if device_preference == "GPU":
                if "GPU" not in core.available_devices:
                    raise RuntimeError("OpenVINO GPU was requested but is unavailable")
                self.device = "GPU"
            else:
                self.device = "CPU"
            self.compiled = core.compile_model(ov_model, self.device)
            self.request = self.compiled.create_infer_request()
            print(f"--> OpenVINO device: {self.device}")
        elif engine == "torch":
            if device_preference != "auto":
                raise ValueError("--device is only supported with the OpenVINO engine")
            if self.device.type == "cpu":
                torch.set_num_threads(min(8, os.cpu_count() or 4))
            self.model = model.to(self.device).eval()
            if self.device.type == "cuda":
                self.model.to(memory_format=torch.channels_last)
            print(f"--> PyTorch device: {self.device.type.upper()}")
        else:
            raise ValueError(f"Unsupported inference engine: {engine}")

    def predict(self, batch: np.ndarray) -> np.ndarray:
        if self.name == "openvino":
            result = self.request.infer({self.compiled.input(0): batch})
            return np.asarray(result[self.compiled.output(0)])

        tensor = torch.from_numpy(batch).to(self.device)
        if self.device.type == "cuda":
            tensor = tensor.to(memory_format=torch.channels_last)
            with torch.inference_mode(), torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                return self.model(tensor).float().cpu().numpy()
        with torch.inference_mode():
            return self.model(tensor).cpu().numpy()


def _draw_trajectory(
    frame: np.ndarray,
    point: Optional[Tuple[int, int]],
    trajectory: deque
) -> None:
    trajectory.append(point)
    points = list(trajectory)
    for index in range(1, len(points)):
        if points[index - 1] is None or points[index] is None:
            continue
        alpha = (index + 1) / len(points)
        thickness = max(2, int(6 * alpha))
        color = (
            int(20 * (1 - alpha)),
            int(255 * (1 - alpha) + 230 * alpha),
            int(80 * (1 - alpha) + 255 * alpha)
        )
        cv2.line(frame, points[index - 1], points[index], color, thickness)


def _smooth_segment_coords(coords: np.ndarray, window: int) -> np.ndarray:
    """Làm mượt chuỗi tọa độ liên tục bằng trọng số tam giác, giữ nguyên độ dài."""
    if window <= 1 or len(coords) < 3:
        return coords
    effective_window = min(window, len(coords))
    if effective_window % 2 == 0:
        effective_window -= 1
    if effective_window <= 1:
        return coords

    half = effective_window // 2
    weights = np.concatenate([
        np.arange(1, half + 2, dtype=np.float64),
        np.arange(half, 0, -1, dtype=np.float64),
    ])
    weights /= weights.sum()
    padded = np.pad(coords, ((half, half), (0, 0)), mode="edge")
    smoothed = np.empty_like(coords, dtype=np.float64)
    for axis in range(coords.shape[1]):
        smoothed[:, axis] = np.convolve(padded[:, axis], weights, mode="valid")
    return smoothed


def postprocess_trajectory(
    records: Sequence[Dict[str, Any]],
    max_interp_gap: int = 12,
    smooth_window: int = 5,
    max_jump_px: Optional[float] = None,
    progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Nội suy các đoạn mất cầu ngắn và làm mượt quỹ đạo theo từng đoạn liên tục.

    Args:
        records: Danh sách dict chứa ít nhất Frame, Visibility, X, Y.
        max_interp_gap: Số frame mất cầu liên tiếp tối đa được phép nội suy (0 để tắt).
        smooth_window: Kích thước cửa sổ làm mượt lẻ (>= 1; 1 để tắt làm mượt).
        max_jump_px: Nếu đặt (> 0), loại các điểm nhiễu nhảy vọt bất thường so với 2 lân cận.
    """
    if max_interp_gap < 0:
        raise ValueError("max_interp_gap phải >= 0")
    if smooth_window < 1 or (smooth_window > 1 and smooth_window % 2 == 0):
        raise ValueError("smooth_window phải là số nguyên dương lẻ (hoặc 1 để tắt)")
    if max_jump_px is not None and max_jump_px <= 0:
        raise ValueError("max_jump_px phải > 0")

    processed: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        vis = int(rec.get("Visibility", 0))
        processed.append({
            "Frame": int(rec.get("Frame", idx)),
            "Visibility": vis,
            "X": float(rec.get("X", 0.0)) if vis else 0.0,
            "Y": float(rec.get("Y", 0.0)) if vis else 0.0,
            "Confidence": float(rec.get("Confidence", 1.0 if vis else 0.0)),
            "Interpolated": bool(rec.get("Interpolated", False)),
        })

    n = len(processed)
    if n == 0:
        return processed

    # 1. Lọc điểm ngoại lai đơn lẻ nhảy quá xa cả 2 phía
    if max_jump_px is not None and n >= 3:
        drop_indices = []
        for idx in range(1, n - 1):
            if not (processed[idx - 1]["Visibility"] and processed[idx]["Visibility"] and processed[idx + 1]["Visibility"]):
                continue
            p_prev = np.array([processed[idx - 1]["X"], processed[idx - 1]["Y"]])
            p_curr = np.array([processed[idx]["X"], processed[idx]["Y"]])
            p_next = np.array([processed[idx + 1]["X"], processed[idx + 1]["Y"]])
            if (
                np.linalg.norm(p_curr - p_prev) > max_jump_px
                and np.linalg.norm(p_curr - p_next) > max_jump_px
                and np.linalg.norm(p_next - p_prev) <= max_jump_px
            ):
                drop_indices.append(idx)
        for idx in drop_indices:
            processed[idx]["Visibility"] = 0
            processed[idx]["X"] = 0.0
            processed[idx]["Y"] = 0.0

    # 2. Nội suy tuyến tính cho các khoảng mất cầu <= max_interp_gap
    if max_interp_gap > 0:
        visible_indices = [i for i, item in enumerate(processed) if item["Visibility"] == 1]
        for left_pos, right_pos in zip(visible_indices, visible_indices[1:]):
            gap = right_pos - left_pos - 1
            if 0 < gap <= max_interp_gap:
                x1, y1 = processed[left_pos]["X"], processed[left_pos]["Y"]
                x2, y2 = processed[right_pos]["X"], processed[right_pos]["Y"]
                for step in range(1, gap + 1):
                    ratio = step / (gap + 1)
                    target = processed[left_pos + step]
                    target["Visibility"] = 1
                    target["X"] = x1 + (x2 - x1) * ratio
                    target["Y"] = y1 + (y2 - y1) * ratio
                    target["Interpolated"] = True

    # 3. Làm mượt từng đoạn liên tục có cầu (Visibility == 1)
    if smooth_window > 1:
        seg_start: Optional[int] = None
        for idx in range(n + 1):
            is_vis = idx < n and processed[idx]["Visibility"] == 1
            if is_vis and seg_start is None:
                seg_start = idx
            elif not is_vis and seg_start is not None:
                seg_len = idx - seg_start
                if seg_len >= 3:
                    coords = np.array(
                        [[processed[k]["X"], processed[k]["Y"]] for k in range(seg_start, idx)],
                        dtype=np.float64,
                    )
                    smoothed = _smooth_segment_coords(coords, smooth_window)
                    for offset, k in enumerate(range(seg_start, idx)):
                        processed[k]["X"] = float(smoothed[offset, 0])
                        processed[k]["Y"] = float(smoothed[offset, 1])
                seg_start = None

    for item in processed:
        if item["Visibility"] == 1:
            item["X"] = int(round(item["X"]))
            item["Y"] = int(round(item["Y"]))
        else:
            item["X"] = 0
            item["Y"] = 0
    return processed


def _render_tracked_video(
    video_path: Path,
    output_video: Path,
    trajectory_records: Sequence[Dict[str, Any]],
    width: int,
    height: int,
    fps: float,
    tail_length: int,
) -> None:
    """Vẽ overlay quỹ đạo cầu đã nội suy & làm mượt lên video kết quả."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not reopen video for rendering: {video_path}")
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {output_video}")

    trajectory = deque(maxlen=max(1, tail_length))
    detected_count = 0
    interpolated_count = 0
    total = len(trajectory_records)
    try:
        for idx, rec in enumerate(tqdm(trajectory_records, desc="Rendering overlay", unit="frame")):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            point = (int(rec["X"]), int(rec["Y"])) if rec["Visibility"] == 1 else None
            is_interp = bool(rec.get("Interpolated", False))
            if point is not None:
                if is_interp:
                    interpolated_count += 1
                    cv2.circle(frame, point, 8, (255, 200, 0), 2, cv2.LINE_AA)
                else:
                    detected_count += 1
                    cv2.circle(frame, point, 9, (0, 255, 255), 2, cv2.LINE_AA)
                    cv2.circle(frame, point, 4, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    f"({point[0]}, {point[1]})",
                    (point[0] + 12, point[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 200, 0) if is_interp else (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            _draw_trajectory(frame, point, trajectory)
            processed_so_far = idx + 1
            rate = (detected_count + interpolated_count) / processed_so_far * 100.0
            status_text = (
                "INTERPOLATED"
                if is_interp
                else ("DETECTED" if point is not None else "NOT FOUND")
            )
            status_color = (
                (255, 200, 0)
                if is_interp
                else ((0, 255, 100) if point is not None else (0, 80, 255))
            )
            draw_hud_panel(
                frame,
                [
                    (f"Frame: {processed_so_far}/{total}", (255, 255, 255)),
                    (f"Shuttle: {status_text}", status_color),
                    (f"Confidence: {rec.get('Confidence', 0.0):.2f}", (0, 220, 255)),
                    (f"Coverage Rate: {rate:.1f}%", (200, 200, 200)),
                ],
            )
            writer.write(frame)
    finally:
        cap.release()
        writer.release()


def track_shuttlecock(
    video_path: Path | str,
    backend: str = "tracknetv3",
    engine: str = "auto",
    device: str = "auto",
    weights: Optional[Path | str] = None,
    output_dir: Optional[Path | str] = Path("output"),
    threshold: Optional[float] = None,
    resolution: int = 512,
    tail_length: int = 10,
    batch_size: Optional[int] = None,
    background_samples: int = 64,
    max_frames: Optional[int] = None,
    max_interp_gap: int = 12,
    smooth_window: int = 5,
    max_jump_px: Optional[float] = None,
    progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
) -> List[Dict[str, Any]]:
    """
    Chạy dự đoán vị trí cầu trên video, sau đó nội suy frame mất cầu và làm mượt quỹ đạo.
    Trả về danh sách dict cho từng frame; nếu output_dir khác None thì xuất thêm CSV và video overlay.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be greater than 0")
    if background_samples < 1:
        raise ValueError("background_samples must be greater than 0")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be greater than 0")
    if resolution not in RESOLUTIONS:
        raise ValueError(f"Unsupported resolution: {resolution}. Choose from {tuple(RESOLUTIONS)}")

    input_width, input_height = RESOLUTIONS[resolution]
    resolved_threshold = (
        threshold
        if threshold is not None
        else DEFAULT_THRESHOLDS[resolution]
        if backend == "tracknetv3"
        else 0.5
    )

    video_path = Path(video_path)
    weights_path = Path(weights) if weights is not None else DEFAULT_WEIGHTS[backend]
    if not video_path.is_file():
        raise FileNotFoundError(f"Input video not found: {video_path}")

    model, seq_len, bg_mode, channel_order = _load_tracker(backend, weights_path)
    input_channels = model.down_block_1.conv_1.conv.in_channels

    infer_engine = InferenceEngine(
        model,
        weights_path,
        backend,
        input_channels,
        engine,
        device,
        input_width,
        input_height,
    )
    if infer_engine.name == "openvino" and batch_size not in (None, 1):
        raise ValueError("OpenVINO currently uses a static batch size of 1")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_limit = min(max_frames, total_frames) if max_frames and total_frames else (
        max_frames or total_frames or None
    )
    if width < 1 or height < 1:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions: {width}x{height}")

    background = None
    if backend == "tracknetv3" and bg_mode in ("concat", "subtract", "subtract_concat"):
        print(f"--> Estimating median background from up to {background_samples} frames")
        try:
            background = _estimate_background(
                video_path,
                total_frames,
                background_samples,
                input_width,
                input_height,
            )
        finally:
            cap.release()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not reopen video: {video_path}")

    if batch_size is not None:
        resolved_batch_size = batch_size
    elif infer_engine.name == "openvino":
        resolved_batch_size = 1
    else:
        resolved_batch_size = (
            4
            if isinstance(infer_engine.device, torch.device)
            and infer_engine.device.type == "cuda"
            else 1
        )

    raw_records: List[Dict[str, Any]] = []
    frames_read = 0
    raw_detected = 0
    started = time.perf_counter()
    progress = tqdm(total=frame_limit, desc="TrackNet inference", unit="frame")

    def read_window():
        nonlocal frames_read
        frames = []
        for _ in range(seq_len):
            if frame_limit is not None and frames_read >= frame_limit:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames_read += 1
            frames.append(_resize_frame(frame, channel_order, input_width, input_height))
        if not frames:
            return None
        valid_count = len(frames)
        while len(frames) < seq_len:
            frames.append(frames[-1])
        return frames, valid_count

    try:
        while True:
            windows = []
            for _ in range(resolved_batch_size):
                window = read_window()
                if window is None:
                    break
                windows.append(window)
            if not windows:
                break

            model_inputs = [
                _make_model_input(frames, backend, bg_mode, background)
                for frames, _ in windows
            ]
            predictions = infer_engine.predict(np.stack(model_inputs))

            for window_index, (_, valid_count) in enumerate(windows):
                for frame_index in range(valid_count):
                    heatmap = predictions[window_index, frame_index]
                    confidence = float(np.max(heatmap))
                    if confidence >= resolved_threshold:
                        y, x = np.unravel_index(np.argmax(heatmap), heatmap.shape)
                        x_orig = int(round(x * width / input_width))
                        y_orig = int(round(y * height / input_height))
                        vis = 1
                        raw_detected += 1
                    else:
                        x_orig = y_orig = 0
                        vis = 0
                    raw_records.append({
                        "Frame": len(raw_records),
                        "Visibility": vis,
                        "X": x_orig,
                        "Y": y_orig,
                        "Confidence": confidence,
                        "Interpolated": False,
                    })
                    progress.update(1)
            if progress_callback is not None:
                progress_callback(len(raw_records), frame_limit)
        if not raw_records:
            raise RuntimeError(f"Video has no readable frames: {video_path}")
    finally:
        progress.close()
        cap.release()

    final_records = postprocess_trajectory(
        raw_records,
        max_interp_gap=max_interp_gap,
        smooth_window=smooth_window,
        max_jump_px=max_jump_px,
    )

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        csv_path = out_path / f"{video_path.stem}_ball_predict.csv"
        output_video = out_path / f"{video_path.stem}_tracked.mp4"
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
            csv_writer = csv.DictWriter(
                csv_file,
                fieldnames=("Frame", "Visibility", "X", "Y"),
            )
            csv_writer.writeheader()
            for item in final_records:
                csv_writer.writerow({
                    "Frame": item["Frame"],
                    "Visibility": item["Visibility"],
                    "X": item["X"],
                    "Y": item["Y"],
                })
        _render_tracked_video(
            video_path,
            output_video,
            final_records,
            width,
            height,
            fps,
            tail_length,
        )

    processed = len(final_records)
    final_visible = sum(1 for item in final_records if item["Visibility"] == 1)
    elapsed = time.perf_counter() - started
    print(
        f"\nBackend: {backend} | Runtime: {infer_engine.name} | "
        f"Resolution: {resolution} | Threshold: {resolved_threshold:.2f}"
    )
    print(
        f"Processed {processed} frames, raw detected {raw_detected} "
        f"({raw_detected / processed * 100.0:.1f}%), after interpolation "
        f"{final_visible} ({final_visible / processed * 100.0:.1f}%)."
    )
    print(f"Elapsed: {elapsed:.2f}s ({processed / elapsed:.2f} end-to-end FPS)")
    if output_dir is not None:
        print(f"Tracked video: {Path(output_dir) / f'{video_path.stem}_tracked.mp4'}")
        print(f"Coordinates: {Path(output_dir) / f'{video_path.stem}_ball_predict.csv'}")
    return final_records


def run_prediction(args) -> List[Dict[str, Any]]:
    return track_shuttlecock(
        video_path=args.video,
        backend=args.backend,
        engine=args.engine,
        device=args.device,
        weights=args.weights,
        output_dir=args.output_dir,
        threshold=args.threshold,
        resolution=args.resolution or 512,
        tail_length=args.tail_length,
        batch_size=args.batch_size,
        background_samples=args.background_samples,
        max_frames=args.max_frames,
        max_interp_gap=args.max_interp_gap,
        smooth_window=args.smooth_window,
    )


if __name__ == "__main__":
    run_prediction(parse_args())
