"""Render a compact shot-history table over a badminton video."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import cv2
import numpy as np
from tqdm import tqdm


def _event_frame(event: Mapping[str, Any], fps: float) -> Optional[int]:
    frame = event.get("contact_frame")
    if isinstance(frame, (int, float)) and np.isfinite(frame):
        return int(frame)
    timestamp = event.get("time_seconds")
    if isinstance(timestamp, (int, float)) and np.isfinite(timestamp):
        return max(0, int(round(timestamp * fps)))
    return None


def _event_shot(event: Mapping[str, Any]) -> str:
    shot = event.get("shot")
    if isinstance(shot, str) and shot.strip():
        return shot.strip().upper()
    return "UNKNOWN"


def _event_confidence(event: Mapping[str, Any]) -> str:
    confidence = event.get("shot_confidence")
    try:
        numeric_confidence = float(confidence)
    except (TypeError, ValueError):
        return "--"
    if not np.isfinite(numeric_confidence):
        return "--"
    return f"{numeric_confidence:.0%}"


def _event_time(event: Mapping[str, Any], fps: float) -> str:
    timestamp = event.get("time_seconds")
    try:
        seconds = float(timestamp)
    except (TypeError, ValueError):
        frame = _event_frame(event, fps)
        if frame is None:
            return "--:--"
        seconds = frame / fps
    if not np.isfinite(seconds) or seconds < 0:
        return "--:--"
    minutes, remaining_seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"


def draw_shot_table(
    frame: np.ndarray,
    events: Sequence[Mapping[str, Any]],
    current_frame: int,
    fps: float,
    max_rows: int = 5,
) -> np.ndarray:
    """Draw the latest recognized and uncertain shot events in the top-right."""
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame phải có shape HxWx3")
    if fps <= 0 or max_rows < 1:
        raise ValueError("fps và max_rows phải lớn hơn 0")

    frame_height, frame_width = frame.shape[:2]
    margin = max(8, round(frame_width * 0.015))
    panel_width = min(560, max(1, frame_width - 2 * margin))
    panel_x = frame_width - panel_width - margin
    panel_y = margin
    title_height = max(32, round(frame_height * 0.065))
    row_height = max(27, round(frame_height * 0.052))

    visible_events = []
    for event in events:
        event_frame = _event_frame(event, fps)
        if event_frame is not None and event_frame <= current_frame:
            visible_events.append((event_frame, event))
    visible_events.sort(key=lambda item: item[0])
    visible_events = visible_events[-max_rows:]

    panel_rows = len(visible_events) + 1
    panel_height = title_height + row_height * panel_rows + 10
    panel_height = min(panel_height, max(1, frame_height - 2 * margin))
    panel_y = min(panel_y, max(0, frame_height - panel_height - margin))

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (18, 22, 30),
        thickness=-1,
    )
    cv2.addWeighted(overlay, 0.84, frame, 0.16, 0, frame)
    cv2.rectangle(
        frame,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (90, 110, 125),
        thickness=1,
        lineType=cv2.LINE_AA,
    )

    scale = max(0.42, min(0.66, frame_width / 1600.0))
    title_y = panel_y + max(21, int(title_height * 0.68))
    cv2.putText(
        frame,
        "SHOT HISTORY",
        (panel_x + 14, title_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (90, 220, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        frame,
        (panel_x + 10, panel_y + title_height),
        (panel_x + panel_width - 10, panel_y + title_height),
        (75, 88, 98),
        1,
        cv2.LINE_AA,
    )

    if not visible_events:
        cv2.putText(
            frame,
            "No shot events yet",
            (panel_x + 14, panel_y + title_height + row_height - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * 0.85,
            (185, 190, 195),
            1,
            cv2.LINE_AA,
        )
        return frame

    column_time = panel_x + 14
    column_player = panel_x + int(panel_width * 0.26)
    column_shot = panel_x + int(panel_width * 0.47)
    column_confidence = panel_x + int(panel_width * 0.78)
    header_y = panel_y + title_height + max(15, int(row_height * 0.62))
    for text, x in (
        ("TIME", column_time),
        ("PLAYER", column_player),
        ("SHOT", column_shot),
        ("CONF", column_confidence),
    ):
        cv2.putText(
            frame,
            text,
            (x, header_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale * 0.68,
            (155, 165, 175),
            1,
            cv2.LINE_AA,
        )

    for row_index, (_, event) in enumerate(visible_events):
        y = header_y + (row_index + 1) * row_height
        if y >= panel_y + panel_height - 4:
            break
        player_side = event.get("player_side")
        player_label = {
            "top": "P1",
            "bottom": "P2",
        }.get(player_side, "--")
        shot = _event_shot(event)
        color = (125, 235, 155) if shot != "UNKNOWN" else (110, 190, 245)
        values = (
            (_event_time(event, fps), column_time, (225, 230, 235)),
            (player_label, column_player, (225, 230, 235)),
            (shot, column_shot, color),
            (_event_confidence(event), column_confidence, color),
        )
        for text, x, text_color in values:
            cv2.putText(
                frame,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale * 0.78,
                text_color,
                1,
                cv2.LINE_AA,
            )

    draw_active_shot_banner(frame, events, current_frame, fps)
    return frame


def draw_active_shot_banner(
    frame: np.ndarray,
    events: Sequence[Mapping[str, Any]],
    current_frame: int,
    fps: float,
    display_seconds: float = 1.2,
) -> np.ndarray:
    """Hiển thị banner sự kiện cú đánh đang diễn ra ở góc trên-trái video."""
    window_frames = max(1, int(round(fps * display_seconds)))
    active_event = None
    active_frame = -1
    for event in events:
        event_frame = _event_frame(event, fps)
        if (
            event_frame is not None
            and 0 <= current_frame - event_frame <= window_frames
            and event_frame >= active_frame
        ):
            active_frame = event_frame
            active_event = event

    if active_event is None:
        return frame

    frame_height, frame_width = frame.shape[:2]
    margin = max(8, round(frame_width * 0.015))
    player_label = {
        "top": "P1 (Top)",
        "bottom": "P2 (Bottom)",
    }.get(active_event.get("player_side"), "Player")
    shot = _event_shot(active_event)
    conf = _event_confidence(active_event)
    headline = f"{player_label}: {shot} ({conf})"
    p_area = active_event.get("player_area")
    l_area = active_event.get("landing_area")
    speed = active_event.get("speed_kmh")
    subline = (
        f"Area {p_area} -> {l_area} | {_event_time(active_event, fps)}"
        if p_area is not None or l_area is not None
        else f"Frame {active_frame} | {_event_time(active_event, fps)}"
    )
    if isinstance(speed, (int, float)) and np.isfinite(speed):
        subline = f"{subline} | {speed:.0f} km/h"

    scale = max(0.48, min(0.75, frame_width / 1400.0))
    (w1, h1), _ = cv2.getTextSize(headline, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    (w2, h2), _ = cv2.getTextSize(subline, cv2.FONT_HERSHEY_SIMPLEX, scale * 0.72, 1)
    box_w = min(max(w1, w2) + 28, max(1, frame_width - 2 * margin))
    box_h = h1 + h2 + 26

    overlay = frame.copy()
    cv2.rectangle(
        overlay,
        (margin, margin),
        (margin + box_w, margin + box_h),
        (18, 22, 30),
        thickness=-1,
    )
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    accent = (0, 220, 120) if shot != "UNKNOWN" else (0, 180, 255)
    cv2.rectangle(
        frame,
        (margin, margin),
        (margin + box_w, margin + box_h),
        accent,
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        headline,
        (margin + 14, margin + h1 + 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        accent,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        subline,
        (margin + 14, margin + h1 + h2 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale * 0.72,
        (220, 225, 230),
        1,
        cv2.LINE_AA,
    )
    return frame


def render_shot_video(
    video_path: Path,
    events: Sequence[Mapping[str, Any]],
    output_path: Path,
    max_rows: int = 5,
    max_frames: Optional[int] = None,
) -> Path:
    video_path = Path(video_path)
    output_path = Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")
    if max_rows < 1:
        raise ValueError("max_rows phải lớn hơn 0")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    if width < 1 or height < 1:
        capture.release()
        raise RuntimeError(f"Kích thước video không hợp lệ: {width}x{height}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Không thể tạo video output: {output_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    target_total = min(frame_count, max_frames) if max_frames and frame_count else (max_frames or frame_count or None)
    processed_frames = 0
    progress = tqdm(total=target_total, desc="Render shot table", unit="frame")
    try:
        while max_frames is None or processed_frames < max_frames:
            read_ok, frame = capture.read()
            if not read_ok or frame is None:
                break
            draw_shot_table(
                frame,
                events,
                current_frame=processed_frames,
                fps=fps,
                max_rows=max_rows,
            )
            writer.write(frame)
            processed_frames += 1
            progress.update(1)
    finally:
        progress.close()
        capture.release()
        writer.release()

    if processed_frames == 0:
        raise RuntimeError(f"Video không có frame đọc được: {video_path}")
    return output_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a shot-history table over an existing video"
    )
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--events-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-rows", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.events_json.is_file():
        raise FileNotFoundError(f"Không tìm thấy shot events: {args.events_json}")
    with args.events_json.open("r", encoding="utf-8") as json_file:
        report = json.load(json_file)
    if not isinstance(report, dict) or not isinstance(report.get("events"), list):
        raise ValueError("JSON phải là report có thuộc tính events dạng list")
    output_path = args.output or args.events_json.with_name(
        f"{args.video.stem}_shot_overlay.mp4"
    )
    render_shot_video(
        args.video,
        report["events"],
        output_path,
        max_rows=args.max_rows,
    )
    print(f"Shot overlay video: {output_path}")


if __name__ == "__main__":
    main()
