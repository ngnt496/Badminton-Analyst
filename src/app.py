r"""
Giao diện Web Demo bằng Streamlit cho hệ thống phân tích trận đấu cầu lông.

Chạy ứng dụng:
    .\.venv\Scripts\streamlit.exe run src\app.py
"""

from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analyze_video import analyze_video
from src.shot_classifier.shot_classifier import SHOT_CLASSES

PLAYER_LABELS = {
    "top": "P1 (Sân trên)",
    "bottom": "P2 (Sân dưới)",
}


def summarize_events(events: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Tính các chỉ số KPI tổng quan từ danh sách pha cầu."""
    speeds = [
        float(e["speed_kmh"])
        for e in events
        if isinstance(e.get("speed_kmh"), (int, float)) and np.isfinite(e["speed_kmh"])
    ]
    p1_count = sum(1 for e in events if e.get("player_side") == "top")
    p2_count = sum(1 for e in events if e.get("player_side") == "bottom")
    return {
        "total_events": len(events),
        "p1_events": p1_count,
        "p2_events": p2_count,
        "max_speed_kmh": max(speeds) if speeds else None,
        "avg_speed_kmh": float(np.mean(speeds)) if speeds else None,
    }


def build_shot_distribution(events: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Tạo bảng tần suất 6 loại cú đánh theo từng VĐV để vẽ biểu đồ."""
    counts = {
        shot: {"P1 (Sân trên)": 0, "P2 (Sân dưới)": 0}
        for shot in SHOT_CLASSES
    }
    for event in events:
        shot = event.get("shot")
        if shot not in counts:
            continue
        side_label = PLAYER_LABELS.get(event.get("player_side"))
        if side_label is not None:
            counts[shot][side_label] += 1
    df = pd.DataFrame.from_dict(counts, orient="index")
    df.index.name = "Loại cú đánh"
    return df


def build_events_table(events: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Chuyển danh sách sự kiện thành DataFrame thân thiện để hiển thị trên dashboard."""
    rows: List[Dict[str, Any]] = []
    for idx, event in enumerate(events, start=1):
        conf = event.get("shot_confidence")
        speed = event.get("speed_kmh")
        rows.append({
            "#": idx,
            "Thời gian (s)": event.get("time_seconds"),
            "Frame": event.get("contact_frame"),
            "VĐV": PLAYER_LABELS.get(event.get("player_side"), "--"),
            "Cú đánh": (event.get("shot") or "UNKNOWN").upper(),
            "Độ tin cậy (%)": round(float(conf) * 100.0, 1) if conf is not None else None,
            "Ô đứng đánh": event.get("player_area"),
            "Ô đối thủ": event.get("opponent_area"),
            "Ô điểm rơi": event.get("landing_area"),
            "Tốc độ (km/h)": speed,
        })
    return pd.DataFrame(rows)


def _discover_sample_videos() -> List[Path]:
    candidates: List[Path] = []
    for folder in (
        PROJECT_ROOT / "Dataset" / "Test",
        PROJECT_ROOT / "Dataset",
    ):
        if folder.exists():
            candidates.extend(sorted(folder.rglob("*.mp4")))
    seen = set()
    unique: List[Path] = []
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique[:15]


def _render_dashboard(report: Dict[str, Any]) -> None:
    events = report.get("events", [])
    stats = summarize_events(events)

    st.subheader("1. Tổng quan trận đấu")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tổng số pha cầu", stats["total_events"])
    col2.metric("P1 / P2", f"{stats['p1_events']} / {stats['p2_events']}")
    col3.metric(
        "Tốc độ tối đa",
        f"{stats['max_speed_kmh']:.1f} km/h" if stats["max_speed_kmh"] is not None else "N/A",
    )
    col4.metric(
        "Hiệu chuẩn sân",
        "Đã khớp 2D" if report.get("court_calibrated") else "Fallback ảnh",
    )

    st.subheader("2. Video phân tích & Heatmap di chuyển")
    vid_col, map_col = st.columns([3, 2])
    video_path = Path(report["analyzed_video"])
    heatmap_path = Path(report["heatmap_image"])

    with vid_col:
        st.markdown("**Video kết quả (Quỹ đạo cầu mượt + Vòng tròn chân + Shot Events)**")
        if video_path.is_file():
            video_bytes = video_path.read_bytes()
            st.video(video_bytes)
            st.download_button(
                "Tải video phân tích (.mp4)",
                data=video_bytes,
                file_name=video_path.name,
                mime="video/mp4",
            )
        else:
            st.warning("Không tìm thấy file video kết quả.")

    with map_col:
        st.markdown("**Heatmap vị trí di chuyển VĐV**")
        if heatmap_path.is_file():
            heatmap_bytes = heatmap_path.read_bytes()
            st.image(heatmap_bytes, use_container_width=True)
            st.download_button(
                "Tải ảnh Heatmap (.jpg)",
                data=heatmap_bytes,
                file_name=heatmap_path.name,
                mime="image/jpeg",
            )
        else:
            st.warning("Không tìm thấy ảnh heatmap.")

    st.subheader("3. Phân bố cú đánh & Bảng chi tiết từng pha")
    if not events:
        st.info("Không phát hiện pha chạm cầu nào trong đoạn video đã xử lý.")
        return

    chart_col, area_col = st.columns([3, 2])
    with chart_col:
        st.markdown("**Thống kê loại cú đánh theo VĐV**")
        dist_df = build_shot_distribution(events)
        st.bar_chart(dist_df)

    with area_col:
        st.markdown("**Tần suất vùng điểm rơi (ShuttleSet Area 1-16)**")
        landing_counts = (
            pd.Series([e.get("landing_area") for e in events if e.get("landing_area") is not None])
            .value_counts()
            .sort_index()
        )
        if not landing_counts.empty:
            landing_df = landing_counts.rename_axis("Ô điểm rơi").reset_index(name="Số pha")
            st.dataframe(landing_df, use_container_width=True, hide_index=True)
        else:
            st.caption("Chưa có dữ liệu ô điểm rơi (thiếu homography hoặc điểm rơi ngoài sân).")

    st.markdown("**Chi tiết từng pha cầu**")
    events_df = build_events_table(events)
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        player_filter = st.multiselect(
            "Lọc theo VĐV",
            options=sorted(events_df["VĐV"].unique().tolist()),
            default=sorted(events_df["VĐV"].unique().tolist()),
        )
    with f_col2:
        shot_filter = st.multiselect(
            "Lọc theo loại cú đánh",
            options=sorted(events_df["Cú đánh"].unique().tolist()),
            default=sorted(events_df["Cú đánh"].unique().tolist()),
        )

    filtered_df = events_df[
        events_df["VĐV"].isin(player_filter) & events_df["Cú đánh"].isin(shot_filter)
    ]
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    json_path = video_path.with_name(f"{video_path.stem.removesuffix('_analyzed')}_analysis.json")
    if json_path.is_file():
        st.download_button(
            "Tải báo cáo JSON đầy đủ",
            data=json_path.read_bytes(),
            file_name=json_path.name,
            mime="application/json",
        )


def main() -> None:
    st.set_page_config(
        page_title="Badminton Match Analyst",
        page_icon="🏸",
        layout="wide",
    )
    st.title("🏸 Badminton Match Analyst Dashboard")
    st.caption(
        "Tải lên video cầu lông để tự động nhận diện sân, theo dõi cầu & VĐV, "
        "phân loại cú đánh (ShuttleSet), ước lượng tốc độ và xuất Heatmap."
    )

    with st.sidebar:
        st.header("Cấu hình đầu vào")
        source_mode = st.radio(
            "Nguồn video",
            options=("Tải video lên", "Chọn video mẫu có sẵn"),
        )

        uploaded_file = None
        selected_sample: Optional[Path] = None
        if source_mode == "Tải video lên":
            uploaded_file = st.file_uploader(
                "Chọn file video (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov", "mkv"],
            )
        else:
            samples = _discover_sample_videos()
            if samples:
                selected_sample = st.selectbox(
                    "Video mẫu trong Dataset",
                    options=samples,
                    format_func=lambda p: str(p.relative_to(PROJECT_ROOT)),
                )
            else:
                st.warning("Không tìm thấy video mẫu trong Dataset/.")

        st.divider()
        st.header("Tham số phân tích")
        shot_confidence = st.slider("Ngưỡng tin cậy cú đánh", 0.0, 1.0, 0.35, 0.05)
        court_detection = st.selectbox("Nhận diện sân", options=("auto", "off"), index=0)
        max_interp_gap = st.number_input("Số frame nội suy mất cầu tối đa", 0, 30, 12)
        smooth_window = st.select_slider("Cửa sổ làm mượt quỹ đạo cầu", options=(1, 3, 5, 7, 9), value=5)
        limit_frames = st.checkbox("Giới hạn số frame (chạy thử nhanh)", value=False)
        max_frames: Optional[int] = None
        if limit_frames:
            max_frames = int(st.number_input("Số frame tối đa", min_value=30, max_value=5000, value=150, step=30))

        run_button = st.button("Bắt đầu phân tích", type="primary", use_container_width=True)

    if run_button:
        run_dir = PROJECT_ROOT / "output" / "streamlit_runs" / str(int(time.time()))
        run_dir.mkdir(parents=True, exist_ok=True)

        if source_mode == "Tải video lên":
            if uploaded_file is None:
                st.error("Vui lòng tải lên một file video trước khi bấm phân tích.")
                return
            input_video_path = run_dir / uploaded_file.name
            input_video_path.write_bytes(uploaded_file.getbuffer())
        else:
            if selected_sample is None:
                st.error("Chưa chọn video mẫu.")
                return
            input_video_path = selected_sample

        progress_label = st.empty()
        progress_bar = st.progress(0, text="Đang khởi tạo pipeline...")

        def _on_progress(stage_text: str, ratio: float) -> None:
            pct = int(round(ratio * 100))
            progress_label.markdown(f"**{stage_text}** (`{pct}%`)")
            progress_bar.progress(ratio, text=f"{pct}% — {stage_text}")

        report = analyze_video(
            video_path=input_video_path,
            output_dir=run_dir,
            shot_confidence=float(shot_confidence),
            court_detection=str(court_detection),
            max_interp_gap=int(max_interp_gap),
            smooth_window=int(smooth_window),
            max_frames=max_frames,
            progress_callback=_on_progress,
        )
        progress_bar.progress(1.0, text="100% — Hoàn tất phân tích!")
        progress_label.success("Phân tích hoàn tất!")

        st.session_state["last_report"] = report

    if "last_report" in st.session_state:
        _render_dashboard(st.session_state["last_report"])
    else:
        st.info("Chọn hoặc tải lên một video ở thanh bên trái, sau đó nhấn **Bắt đầu phân tích**.")


if __name__ == "__main__":
    main()
