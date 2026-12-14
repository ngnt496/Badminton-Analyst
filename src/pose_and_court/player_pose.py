"""
Module nhận diện khung xương Vận Động Viên (Player Pose Estimation) bằng YOLOv8/YOLO11 Pose.
Lọc tự động 2 người chơi (Player 1 - Sân trên, Player 2 - Sân dưới), loại bỏ khán giả và trọng tài.

Sử dụng:
    python src/pose_and_court/player_pose.py
hoặc:
    python src/pose_and_court/player_pose.py --video Dataset/Test/match1/video/1_05_02.mp4 --model weights/yolov8n-pose.pt --max_frames 150
"""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pose_and_court.court_detector import CourtDetector, CourtDetectorConfig
from src.pose_and_court.court_reference import BadmintonCourtReference

# Định nghĩa các cặp nối xương theo chuẩn COCO 17 Keypoints
SKELETON_CONNECTIONS = [
    # Đầu & mặt
    (0, 1), (0, 2), (1, 3), (2, 4),
    # Tay & Vai
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    # Thân mình
    (5, 11), (6, 12), (11, 12),
    # Chân
    (11, 13), (13, 15), (12, 14), (14, 16)
]

KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]


def parse_args():
    parser = argparse.ArgumentParser(description="Badminton Player Pose Estimation using YOLO")
    parser.add_argument(
        "--video",
        type=str,
        default="Dataset/Test/match1/video/1_05_02.mp4",
        help="Đường dẫn đến file video mp4 cần phân tích"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="weights/yolov8n-pose.pt",
        help="Đường dẫn hoặc tên mô hình YOLO Pose (ví dụ: weights/yolov8n-pose.pt, yolov8s-pose.pt)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output",
        help="Thư mục lưu video kết quả và file JSON dữ liệu"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Ngưỡng tin cậy phát hiện người của YOLO"
    )
    parser.add_argument(
        "--kpt_conf",
        type=float,
        default=0.40,
        help="Ngưỡng tin cậy tối thiểu của từng điểm khớp"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=None,
        help="Giới hạn số frame đầu tiên để test nhanh"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Thiết bị tính toán ('cuda', 'cpu', hoặc để trống tự nhận diện)"
    )
    parser.add_argument(
        "--court_detection",
        choices=("auto", "off"),
        default="auto",
        help="Dùng homography sân để phân loại hai nửa sân; tự fallback theo ảnh nếu thất bại"
    )
    parser.add_argument(
        "--court_min_confidence",
        type=float,
        default=0.65,
        help="Ngưỡng confidence tối thiểu để chấp nhận homography sân"
    )
    parser.add_argument(
        "--court_roi",
        type=float,
        nargs=4,
        default=None,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="ROI sân chuẩn hóa [0,1] theo thứ tự x1 y1 x2 y2"
    )
    parser.add_argument(
        "--max_track_distance",
        type=float,
        default=0.20,
        help="Khoảng dịch chuyển tối đa giữa hai frame, theo đường chéo ảnh"
    )
    return parser.parse_args()


class BadmintonPlayerTracker:
    """
    Quản lý nhận diện và theo dõi 2 vận động viên trên sân cầu lông:
    - Player 1 (Top / Far): VĐV ở nửa sân phía xa (trên khung hình)
    - Player 2 (Bottom / Near): VĐV ở nửa sân phía gần (dưới khung hình)
    """
    def __init__(
        self,
        model_name: str = "weights/yolov8n-pose.pt",
        conf_thresh: float = 0.35,
        kpt_thresh: float = 0.40,
        device: Optional[str] = None,
        max_track_distance: float = 0.20,
        edge_margin_fraction: float = 0.02
    ):
        if not 0 <= conf_thresh <= 1 or not 0 <= kpt_thresh <= 1:
            raise ValueError("Các ngưỡng confidence phải nằm trong [0, 1]")
        if max_track_distance <= 0:
            raise ValueError("max_track_distance phải lớn hơn 0")
        if not 0 <= edge_margin_fraction < 0.5:
            raise ValueError("edge_margin_fraction phải nằm trong [0, 0.5)")
        print(f"--> Đang tải mô hình YOLO Pose: {model_name}...")
        self.model = YOLO(model_name)
        self.court_reference = BadmintonCourtReference()
        self.conf_thresh = conf_thresh
        self.kpt_thresh = kpt_thresh
        self.device = device
        self.max_track_distance = max_track_distance
        self.edge_margin_fraction = edge_margin_fraction
        self._last_positions: Dict[str, Optional[np.ndarray]] = {
            "top": None,
            "bottom": None
        }
        self._missed_frames = {"top": 0, "bottom": 0}

        # Lưu lịch sử vị trí chân để vẽ vệt di chuyển (Footwork trail)
        self.p1_trail = deque(maxlen=20)
        self.p2_trail = deque(maxlen=20)

    def _court_side(
        self,
        feet_pos: List[float],
        frame_shape: Tuple[int, int],
        court_homography: Optional[np.ndarray]
    ) -> Optional[str]:
        h = frame_shape[0]
        if court_homography is not None:
            point = np.array([[feet_pos]], dtype=np.float32)
            court_point = cv2.perspectiveTransform(point, court_homography)[0, 0]
            court_x, court_y = map(float, court_point)
            court_width = self.court_reference.WIDTH
            court_length = self.court_reference.LENGTH
            if (
                -0.75 <= court_x <= court_width + 0.75
                and -0.75 <= court_y <= court_length + 0.75
            ):
                return "top" if court_y < court_length / 2 else "bottom"
            return None

        return "top" if feet_pos[1] < h / 2 else "bottom"

    def _assign_side(
        self,
        candidates: List[Dict],
        side: str,
        frame_shape: Tuple[int, int]
    ) -> Optional[Dict]:
        if not candidates:
            self._missed_frames[side] += 1
            if self._missed_frames[side] > 15:
                self._last_positions[side] = None
            return None

        h, w = frame_shape[:2]
        diagonal = float(np.hypot(w, h))
        previous = self._last_positions[side]
        if previous is None:
            selected = max(
                candidates,
                key=lambda item: (
                    item["conf"] + 0.15 * np.sqrt(item["area"] / max(1.0, w * h))
                )
            )
        else:
            def assignment_cost(item):
                position = np.asarray(item["feet_pos"], dtype=np.float32)
                distance = float(np.linalg.norm(position - previous)) / diagonal
                motion_cost = min(distance, self.max_track_distance * 2)
                return motion_cost + 0.20 * (1.0 - item["conf"])

            selected = min(candidates, key=assignment_cost)
            distance = float(
                np.linalg.norm(np.asarray(selected["feet_pos"]) - previous)
            ) / diagonal
            if distance > self.max_track_distance:
                self._missed_frames[side] += 1
                if self._missed_frames[side] > 15:
                    self._last_positions[side] = None
                return None

        position = np.asarray(selected["feet_pos"], dtype=np.float32)
        if previous is not None:
            position = 0.65 * previous + 0.35 * position
            selected = dict(selected)
            selected["feet_pos"] = position.astype(float).tolist()
        self._last_positions[side] = position
        self._missed_frames[side] = 0
        return selected

    def filter_two_players(
        self,
        results,
        frame_shape: Tuple[int, int],
        court_homography: Optional[np.ndarray] = None
    ) -> Tuple[Optional[Dict], Optional[Dict]]:
        """
        Lọc ra đúng 2 VĐV chính từ danh sách mọi người phát hiện trong frame:
        - Loại bỏ người ngồi ở rìa quá xa (trọng tài biên, khán giả).
        - Chọn 1 người nổi bật ở nửa trên (Top Player) và 1 người ở nửa dưới (Bottom Player).
        """
        w = frame_shape[1]
        boxes = results.boxes
        if boxes is None or len(boxes) == 0:
            self._assign_side([], "top", frame_shape)
            self._assign_side([], "bottom", frame_shape)
            return None, None

        keypoints_data = results.keypoints
        if keypoints_data is None:
            self._assign_side([], "top", frame_shape)
            self._assign_side([], "bottom", frame_shape)
            return None, None

        kpts_xy = keypoints_data.xy.cpu().numpy()          # (N, 17, 2)
        kpts_conf = (
            keypoints_data.conf.cpu().numpy()
            if keypoints_data.conf is not None
            else np.ones((len(boxes), 17))
        )
        boxes_xyxy = boxes.xyxy.cpu().numpy()               # (N, 4)
        boxes_conf = boxes.conf.cpu().numpy()               # (N,)

        candidates = []
        for i in range(len(boxes_xyxy)):
            conf = float(boxes_conf[i])
            if conf < self.conf_thresh:
                continue

            x1, y1, x2, y2 = boxes_xyxy[i]
            box_w = float(x2 - x1)
            box_h = float(y2 - y1)
            area = float(box_w * box_h)
            cx = float((x1 + x2) / 2.0)
            cy = float((y1 + y2) / 2.0)

            edge_margin = self.edge_margin_fraction * w
            if cx < edge_margin or cx > w - edge_margin:
                continue

            # Tính tọa độ điểm tiếp đất (Feet position = trung điểm 2 cổ chân hoặc đáy hộp)
            left_ankle = kpts_xy[i, 15]
            right_ankle = kpts_xy[i, 16]
            la_conf = float(kpts_conf[i, 15])
            ra_conf = float(kpts_conf[i, 16])

            if la_conf > self.kpt_thresh and ra_conf > self.kpt_thresh:
                feet_pos = [float((left_ankle[0] + right_ankle[0]) / 2.0), float((left_ankle[1] + right_ankle[1]) / 2.0)]
            elif la_conf > self.kpt_thresh:
                feet_pos = [float(left_ankle[0]), float(left_ankle[1])]
            elif ra_conf > self.kpt_thresh:
                feet_pos = [float(right_ankle[0]), float(right_ankle[1])]
            else:
                feet_pos = [float(cx), float(y2)]

            candidate = {
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "conf": conf,
                "area": area,
                "cx": cx,
                "cy": cy,
                "feet_pos": feet_pos,
                "keypoints": [
                    [float(kpts_xy[i, k, 0]), float(kpts_xy[i, k, 1]), float(kpts_conf[i, k])]
                    for k in range(17)
                ]
            }
            candidate["side"] = self._court_side(
                feet_pos,
                frame_shape,
                court_homography
            )
            candidates.append(candidate)

        if not candidates:
            self._assign_side([], "top", frame_shape)
            self._assign_side([], "bottom", frame_shape)
            return None, None

        top_candidates = [c for c in candidates if c["side"] == "top"]
        bottom_candidates = [c for c in candidates if c["side"] == "bottom"]
        player1 = self._assign_side(top_candidates, "top", frame_shape)
        player2 = self._assign_side(bottom_candidates, "bottom", frame_shape)

        return player1, player2


def draw_player_skeleton(
    frame: np.ndarray,
    player: Dict,
    color_theme: Tuple[int, int, int],
    player_label: str,
    kpt_thresh: float = 0.40
):
    """Vẽ bộ khung xương, hộp nhận diện và điểm tiếp xúc mặt đất của VĐV."""
    x1, y1, x2, y2 = [int(v) for v in player["bbox"]]
    kpts = player["keypoints"]

    # 1. Vẽ hộp bao bán trong suốt (Bounding Box)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color_theme, -1)
    cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color_theme, 2, cv2.LINE_AA)

    # 2. Vẽ nhãn tên VĐV
    label_text = f"{player_label} ({player['conf']:.2f})"
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 10, y1), color_theme, -1)
    cv2.putText(frame, label_text, (x1 + 5, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

    # 3. Vẽ các đoạn xương kết nối (Bones)
    for p_idx1, p_idx2 in SKELETON_CONNECTIONS:
        x_a, y_a, c_a = kpts[p_idx1]
        x_b, y_b, c_b = kpts[p_idx2]
        if c_a >= kpt_thresh and c_b >= kpt_thresh:
            pt_a = (int(x_a), int(y_a))
            pt_b = (int(x_b), int(y_b))
            cv2.line(frame, pt_a, pt_b, color_theme, 3, cv2.LINE_AA)

    # 4. Vẽ các điểm khớp (Joints)
    for kx, ky, kc in kpts:
        if kc >= kpt_thresh:
            cx, cy = int(kx), int(ky)
            # Vòng ngoài màu chủ đạo của player
            cv2.circle(frame, (cx, cy), 5, color_theme, -1, cv2.LINE_AA)
            # Tâm tròn màu trắng
            cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1, cv2.LINE_AA)

    # 5. Vẽ vòng tròn tiếp đất (Feet Anchor)
    fx, fy = int(player["feet_pos"][0]), int(player["feet_pos"][1])
    cv2.ellipse(frame, (fx, fy), (18, 7), 0, 0, 360, color_theme, 2, cv2.LINE_AA)
    cv2.circle(frame, (fx, fy), 3, (0, 0, 255), -1, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, info_lines: List[Tuple[str, Tuple[int, int, int]]]):
    """Vẽ bảng dashboard thông tin ở góc màn hình."""
    panel_w = 340
    panel_h = 24 + len(info_lines) * 26
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (15 + panel_w, 15 + panel_h), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.70, frame, 0.30, 0, frame)
    cv2.rectangle(frame, (15, 15), (15 + panel_w, 15 + panel_h), (0, 220, 255), 2)

    for i, (text, color) in enumerate(info_lines):
        y_pos = 40 + i * 26
        cv2.putText(frame, text, (28, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)


class NumpyEncoder(json.JSONEncoder):
    """Xử lý ép kiểu các kiểu số numpy sang python chuẩn khi lưu JSON."""
    def default(self, obj):
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        if isinstance(obj, (np.integer, int)):
            return int(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def process_video_pose(args):
    video_path = Path(args.video)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video tại: {video_path}")
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError("max_frames phải lớn hơn 0")

    # Khởi tạo Tracker
    tracker = BadmintonPlayerTracker(
        model_name=args.model,
        conf_thresh=args.conf,
        kpt_thresh=args.kpt_conf,
        device=args.device,
        max_track_distance=args.max_track_distance
    )
    court_detector = (
        CourtDetector(CourtDetectorConfig(
            min_confidence=args.court_min_confidence,
            roi=tuple(args.court_roi) if args.court_roi is not None else None
        ))
        if args.court_detection == "auto"
        else None
    )
    court_homography = None
    next_court_attempt = 0
    court_video_ambiguous = False

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_path}")
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = args.max_frames or total_frames
    if max_frames < 1:
        cap.release()
        raise RuntimeError(f"Video không có frame hợp lệ: {video_path}")
    if court_detector is not None:
        if court_detector.detect_video(
            str(video_path),
            frame_limit=max_frames
        ):
            if court_detector.homography is None:
                raise RuntimeError(
                    "Court detector xác nhận hiệu chuẩn video nhưng không có homography"
                )
            court_homography = court_detector.homography.copy()
            print(
                "--> Hiệu chuẩn court toàn video: "
                f"{court_detector.video_consensus_count}/"
                f"{court_detector.video_sample_count} frame đồng thuận, "
                f"confidence={court_detector.confidence:.2f}"
            )
        else:
            court_video_ambiguous = (
                court_detector.failure_reason == "video_inconsistent_court"
            )
            if court_video_ambiguous:
                print(
                    "--> Góc sân giữa các mẫu không nhất quán; "
                    "không áp homography cho toàn video."
                )
            else:
                print(
                    "--> Chưa tìm được hiệu chuẩn video "
                    f"({court_detector.failure_reason}); sẽ thử lại khi chạy."
                )
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    out_video_path = output_dir / f"{video_path.stem}_pose.mp4"
    out_json_path = output_dir / f"{video_path.stem}_pose.json"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (orig_w, orig_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Không thể tạo video kết quả: {out_video_path}")

    print(f"\n--> BẮT ĐẦU NHẬN DIỆN KHUNG XƯƠNG VĐV CẦU LÔNG")
    print(f"  + Video nguồn:       {video_path.name} ({orig_w}x{orig_h}, {fps:.1f} FPS)")
    print(f"  + Tổng frame xử lý:  {max_frames}")
    print(f"  + Mô hình YOLO:      {args.model}")
    print(
        "  + Phân loại sân:     "
        + ("homography (auto, có fallback theo ảnh)" if court_detector else "tọa độ ảnh")
    )
    print(f"  + Video kết quả:     {out_video_path}")
    print(f"  + Dữ liệu JSON:      {out_json_path}")
    print("=" * 65)

    # Bảng màu đại diện: Player 1 = Xanh Cyan (255, 215, 0), Player 2 = Cam Rực Rỡ (0, 140, 255)
    COLOR_P1 = (255, 215, 0)
    COLOR_P2 = (0, 140, 255)

    frames_json_data = []
    p1_detect_count = 0
    p2_detect_count = 0
    start_time = time.time()

    pbar = tqdm(total=max_frames, desc="[Trích xuất Pose]", unit="frame")

    frame_idx = 0
    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if (
            court_detector is not None
            and court_homography is None
            and not court_video_ambiguous
            and frame_idx >= next_court_attempt
        ):
            if court_detector.detect(frame):
                court_homography = court_detector.homography
                print(
                    f"--> Phát hiện sân: confidence={court_detector.confidence:.2f}"
                )
            else:
                next_court_attempt = frame_idx + max(1, int(round(fps * 2)))

        # Chạy suy luận qua YOLO Pose API
        results = tracker.model.predict(
            source=frame,
            conf=args.conf,
            verbose=False,
            device=args.device
        )[0]

        # Lọc đúng 2 VĐV trên sân
        p1, p2 = tracker.filter_two_players(
            results,
            frame.shape,
            court_homography=court_homography
        )

        frame_data = {
            "frame": frame_idx,
            "player1_top": p1,
            "player2_bottom": p2
        }
        frames_json_data.append(frame_data)

        # Vẽ Player 1 (Sân trên)
        if p1 is not None:
            p1_detect_count += 1
            tracker.p1_trail.append(tuple(map(int, p1["feet_pos"])))
            draw_player_skeleton(frame, p1, COLOR_P1, "Player 1 [Top]", args.kpt_conf)

        # Vẽ Player 2 (Sân dưới)
        if p2 is not None:
            p2_detect_count += 1
            tracker.p2_trail.append(tuple(map(int, p2["feet_pos"])))
            draw_player_skeleton(frame, p2, COLOR_P2, "Player 2 [Bottom]", args.kpt_conf)

        # Vẽ vệt di chuyển bước chân (Footwork trails)
        for trail, col in [(tracker.p1_trail, COLOR_P1), (tracker.p2_trail, COLOR_P2)]:
            pts = list(trail)
            for j in range(1, len(pts)):
                alpha = j / len(pts)
                th = max(1, int(3 * alpha))
                cv2.line(frame, pts[j - 1], pts[j], col, th, cv2.LINE_AA)

        # Bảng HUD thông số
        elapsed = time.time() - start_time
        curr_fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0.0

        hud_lines = [
            (f"Frame: {frame_idx + 1}/{max_frames} | {curr_fps:.1f} FPS", (255, 255, 255)),
            (f"Player 1 (Top): {'DETECTED' if p1 else 'LOST'}",
             COLOR_P1 if p1 else (100, 100, 100)),
            (f"Player 2 (Bottom): {'DETECTED' if p2 else 'LOST'}",
             COLOR_P2 if p2 else (100, 100, 100)),
            (
                f"Court: {court_detector.confidence:.2f}" if court_detector else "Court: image fallback",
                (180, 220, 180) if court_homography is not None else (150, 150, 150)
            ),
            (f"Model: {args.model}", (200, 200, 200))
        ]
        draw_hud(frame, hud_lines)

        writer.write(frame)
        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()

    total_time = time.time() - start_time
    avg_fps = frame_idx / total_time if total_time > 0 else 0

    # Lưu dữ liệu JSON tọa độ khung xương
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(frames_json_data, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)

    print("\n" + "=" * 65)
    print(" HOÀN THÀNH NHẬN DIỆN KHUNG XƯƠNG VĐV!")
    print(f"  - Số frame xử lý:     {frame_idx} frames")
    print(f"  - Thời gian:          {total_time:.2f}s (~{avg_fps:.1f} FPS)")
    denominator = max(1, frame_idx)
    print(f"  - Tỉ lệ nhận diện P1: {p1_detect_count}/{frame_idx} ({(p1_detect_count/denominator)*100:.1f}%)")
    print(f"  - Tỉ lệ nhận diện P2: {p2_detect_count}/{frame_idx} ({(p2_detect_count/denominator)*100:.1f}%)")
    print(f"  - Video đầu ra:       {out_video_path}")
    print(f"  - Dữ liệu JSON:       {out_json_path}")
    print("=" * 65)


if __name__ == "__main__":
    args = parse_args()
    process_video_pose(args)
