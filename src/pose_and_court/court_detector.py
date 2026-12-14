"""
Module nhận diện vạch kẻ sân cầu lông & tính toán ma trận biến đổi Homography (H).
Quy trình 5 bước:
1. Tiền xử lý tương phản cục bộ (Grayscale + Morphological Top-Hat) để bắt vạch bất kể màu trắng/vàng.
2. Canny Edge Detection tách biên cạnh.
3. Hough Line Transform (HoughLinesP) tìm các đoạn thẳng.
4. Lọc tập ứng cử viên (tách nhóm đường ngang và đường dọc theo góc nghiêng).
5. Thử ghép các cặp (2 ngang + 2 dọc) -> tính Homography H -> chấm điểm khớp lên sân chuẩn.

Sử dụng:
    python src/pose_and_court/court_detector.py --video Dataset/Test/match1/video/1_05_02.mp4
"""
import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys
from typing import List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pose_and_court.court_reference import BadmintonCourtReference


@dataclass
class CourtDetectorConfig:
    """Tham số chuẩn hóa theo kích thước ảnh; có thể ghi đè theo camera."""

    top_hat_kernel_fraction: float = 0.02
    min_line_length_fraction: float = 0.025
    hough_threshold_fraction: float = 0.035
    max_line_gap_fraction: float = 0.018
    merge_distance_fraction: float = 0.012
    max_collinear_gap_fraction: float = 0.04
    max_collinear_span_gap_multiplier: float = 4.0
    merge_angle_degrees: float = 6.0
    orientation_tolerance_degrees: float = 44.0
    min_pair_separation_fraction: float = 0.06
    min_court_area_fraction: float = 0.05
    min_boundary_support: float = 0.65
    min_singles_sideline_support: float = 0.45
    min_service_line_support: float = 0.45
    min_surface_consistency: float = 0.55
    min_corner_surface_consistency: float = 0.90
    surface_color_tolerance: float = 30.0
    max_candidates_per_direction: int = 12
    max_homography_candidates: int = 2048
    score_tolerance_fraction: float = 0.008
    min_confidence: float = 0.65
    roi: Optional[Tuple[float, float, float, float]] = None

    def __post_init__(self):
        fractions = (
            self.top_hat_kernel_fraction,
            self.min_line_length_fraction,
            self.hough_threshold_fraction,
            self.max_line_gap_fraction,
            self.merge_distance_fraction,
            self.max_collinear_gap_fraction,
            self.min_pair_separation_fraction,
            self.min_court_area_fraction,
            self.score_tolerance_fraction,
        )
        if any(value <= 0 for value in fractions):
            raise ValueError("Tỉ lệ kích thước trong cấu hình phải lớn hơn 0")
        if not 0 < self.orientation_tolerance_degrees < 45:
            raise ValueError("orientation_tolerance_degrees phải nằm giữa 0 và 45")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence phải nằm trong [0, 1]")
        if not 0.0 <= self.min_surface_consistency <= 1.0:
            raise ValueError("min_surface_consistency phải nằm trong [0, 1]")
        if not 0.0 <= self.min_boundary_support <= 1.0:
            raise ValueError("min_boundary_support phải nằm trong [0, 1]")
        if not 0.0 <= self.min_singles_sideline_support <= 1.0:
            raise ValueError("min_singles_sideline_support phải nằm trong [0, 1]")
        if not 0.0 <= self.min_service_line_support <= 1.0:
            raise ValueError("min_service_line_support phải nằm trong [0, 1]")
        if not 0.0 <= self.min_corner_surface_consistency <= 1.0:
            raise ValueError("min_corner_surface_consistency phải nằm trong [0, 1]")
        if self.surface_color_tolerance <= 0:
            raise ValueError("surface_color_tolerance phải lớn hơn 0")
        if self.max_candidates_per_direction < 2:
            raise ValueError("max_candidates_per_direction phải từ 2 trở lên")
        if self.max_homography_candidates < 1:
            raise ValueError("max_homography_candidates phải lớn hơn 0")
        if self.max_collinear_span_gap_multiplier < 1.0:
            raise ValueError("max_collinear_span_gap_multiplier phải từ 1.0 trở lên")
        if self.roi is not None:
            x1, y1, x2, y2 = self.roi
            if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
                raise ValueError("ROI cần có dạng (x1,y1,x2,y2) chuẩn hóa trong [0,1]")


def _line_intersection(l1: Tuple[float, float, float, float], l2: Tuple[float, float, float, float]) -> Optional[Tuple[float, float]]:
    """Tìm giao điểm của 2 đoạn thẳng mở rộng (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = l1
    x3, y3, x4, y4 = l2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (float(px), float(py))


def _is_valid_quad(corners: np.ndarray, min_edge_length: float, min_cos_angle: float = 0.978) -> bool:
    """Loại tứ giác suy biến (cạnh quá ngắn hoặc góc quá nhọn/tù, mặc định <12° hoặc >168°)."""
    for idx in range(4):
        p_prev = corners[(idx - 1) % 4]
        p_curr = corners[idx]
        p_next = corners[(idx + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        len1 = float(np.linalg.norm(v1))
        len2 = float(np.linalg.norm(v2))
        if len1 < min_edge_length or len2 < min_edge_length:
            return False
        cos_theta = abs(float(np.dot(v1, v2)) / (len1 * len2))
        if cos_theta > min_cos_angle:
            return False
    return True


def _fit_collinear_lines(
    lines: List[Tuple[float, float, float, float]],
    is_horizontal: bool,
    dist_thresh: float = 12.0,
    max_gap: float = 36.0,
    angle_thresh: float = 4.0,
    max_seed_gap: Optional[float] = None,
) -> List[Tuple[float, float, float, float]]:
    """
    Gom các đoạn gần thẳng hàng khi chúng gần nhau cả theo phương vuông góc lẫn dọc đường,
    đồng thời chặn ghép nối dây chuyền giữa các đoạn cách quá xa hạt giống.
    """
    if not lines:
        return []

    seed_gap_limit = max_gap * 4.0 if max_seed_gap is None else max_seed_gap

    # Chuẩn hóa chiều đoạn thẳng và tính trung điểm + góc
    enriched = []
    for x1, y1, x2, y2 in lines:
        if is_horizontal and x1 > x2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        elif not is_horizontal and y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        length = float(np.hypot(x2 - x1, y2 - y1))
        enriched.append({"pts": (x1, y1, x2, y2), "angle": angle, "len": length})

    # Sắp xếp ưu tiên đoạn dài nhất làm hạt giống (seed) cho mỗi cụm
    enriched.sort(key=lambda d: d["len"], reverse=True)
    used = [False] * len(enriched)
    merged: List[Tuple[float, float, float, float]] = []

    for i in range(len(enriched)):
        if used[i]:
            continue
        used[i] = True
        sx1, sy1, sx2, sy2 = enriched[i]["pts"]
        s_ang = enriched[i]["angle"]
        cluster_pts = [(sx1, sy1), (sx2, sy2)]

        # Vector đơn vị pháp tuyến của đoạn hạt giống
        dx, dy = sx2 - sx1, sy2 - sy1
        norm = max(1e-6, np.hypot(dx, dy))
        nx, ny = -dy / norm, dx / norm
        ux, uy = dx / norm, dy / norm
        cluster_lines = [enriched[i]["pts"]]

        def longitudinal_gap(line_a, line_b):
            interval_a = sorted((line_a[0] * ux + line_a[1] * uy,
                                 line_a[2] * ux + line_a[3] * uy))
            interval_b = sorted((line_b[0] * ux + line_b[1] * uy,
                                 line_b[2] * ux + line_b[3] * uy))
            return max(
                0.0,
                interval_a[0] - interval_b[1],
                interval_b[0] - interval_a[1],
            )

        for j in range(i + 1, len(enriched)):
            if used[j]:
                continue
            if abs(enriched[j]["angle"] - s_ang) > angle_thresh:
                continue
            x1, y1, x2, y2 = enriched[j]["pts"]
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            perp_dist = abs((mx - sx1) * nx + (my - sy1) * ny)
            if perp_dist > dist_thresh:
                continue
            p1_perp = abs((x1 - sx1) * nx + (y1 - sy1) * ny)
            p2_perp = abs((x2 - sx1) * nx + (y2 - sy1) * ny)
            if max(p1_perp, p2_perp) > dist_thresh * 1.5:
                continue

            if longitudinal_gap(enriched[i]["pts"], enriched[j]["pts"]) > seed_gap_limit:
                continue

            nearest_gap = min(
                longitudinal_gap(line, enriched[j]["pts"])
                for line in cluster_lines
            )
            if nearest_gap > max_gap:
                continue

            used[j] = True
            cluster_lines.append(enriched[j]["pts"])
            cluster_pts.extend([(x1, y1), (x2, y2)])

        pts_arr = np.array(cluster_pts, dtype=np.float32)
        if len(cluster_pts) == 2:
            merged.append((sx1, sy1, sx2, sy2))
        else:
            # Dùng cv2.fitLine (L2) và chiếu trực tiếp các điểm lên trục hướng (vx, vy)
            # Đảm bảo đoạn thẳng không bao giờ bị kéo dài vượt quá phạm vi điểm thực tế
            vx, vy, x0, y0 = [float(v[0]) if isinstance(v, np.ndarray) else float(v)
                              for v in cv2.fitLine(pts_arr, cv2.DIST_L2, 0, 0.01, 0.01)]
            proj = (pts_arr[:, 0] - x0) * vx + (pts_arr[:, 1] - y0) * vy
            t_min, t_max = float(proj.min()), float(proj.max())
            p_start = (x0 + t_min * vx, y0 + t_min * vy)
            p_end = (x0 + t_max * vx, y0 + t_max * vy)
            if is_horizontal and p_start[0] > p_end[0]:
                p_start, p_end = p_end, p_start
            elif not is_horizontal and p_start[1] > p_end[1]:
                p_start, p_end = p_end, p_start
            merged.append((float(p_start[0]), float(p_start[1]), float(p_end[0]), float(p_end[1])))

    # Sắp xếp lại theo tọa độ trung tâm (trên->dưới hoặc trái->phải)
    if is_horizontal:
        merged.sort(key=lambda l: (l[1] + l[3]) / 2.0)
    else:
        merged.sort(key=lambda l: (l[0] + l[2]) / 2.0)
    return merged


class CourtDetector:
    """Nhận diện 4 góc sân cầu lông và ma trận Homography H (Camera -> Sân 2D chuẩn)."""

    def __init__(self, config: Optional[CourtDetectorConfig] = None):
        self.court_ref = BadmintonCourtReference()
        self._ref_line_endpoints = np.array(
            [
                pt
                for x1, y1, x2, y2 in self.court_ref.lines_meters
                for pt in ((x1, y1), (x2, y2))
            ],
            dtype=np.float32,
        ).reshape(1, -1, 2)
        self.config = config or CourtDetectorConfig()
        self.homography: Optional[np.ndarray] = None
        self.inv_homography: Optional[np.ndarray] = None
        self.corners_cam: Optional[np.ndarray] = None
        self.confidence = 0.0
        self.failure_reason: Optional[str] = None
        self.video_sample_count = 0
        self.video_consensus_count = 0

    def preprocess_and_edges(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Tăng cường vạch sáng bằng top-hat rồi tạo cạnh trực tiếp bằng Canny."""
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("CourtDetector cần frame BGR có 3 kênh")
        h, w = frame.shape[:2]
        if min(h, w) < 16:
            raise ValueError("Frame quá nhỏ để phát hiện sân")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kernel_size = max(
            3,
            int(round(min(h, w) * self.config.top_hat_kernel_fraction))
        )
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (kernel_size, kernel_size)
        )
        tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)

        if not np.any(tophat > 0):
            return tophat, np.zeros_like(tophat)

        otsu_thresh, _ = cv2.threshold(
            tophat,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        noise_floor = max(10, int(round(0.5 * otsu_thresh)))
        filtered_tophat = np.where(tophat >= noise_floor, tophat, 0).astype(np.uint8)
        if not np.any(filtered_tophat):
            return filtered_tophat, np.zeros_like(tophat)

        low = int(max(10, 0.5 * otsu_thresh))
        high = int(min(255, max(low + 1, 1.5 * otsu_thresh)))
        edges = cv2.Canny(filtered_tophat, low, high, L2gradient=True)

        if self.config.roi is not None:
            x1, y1, x2, y2 = self.config.roi
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(
                roi_mask,
                (int(round(x1 * w)), int(round(y1 * h))),
                (int(round(x2 * w)), int(round(y2 * h))),
                255,
                -1
            )
            edges = cv2.bitwise_and(edges, roi_mask)

        return tophat, edges

    def detect_candidate_lines(self, edges: np.ndarray, frame_shape: Tuple[int, int]) -> Tuple[List, List, List]:
        """Tách hai họ phương vuông góc tương đối từ các đoạn Hough."""
        h, w = frame_shape[:2]
        scale = float(min(h, w))
        raw_lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=max(10, int(round(scale * self.config.hough_threshold_fraction))),
            minLineLength=max(
                8,
                int(round(scale * self.config.min_line_length_fraction))
            ),
            maxLineGap=max(2, int(round(scale * self.config.max_line_gap_fraction))),
        )

        all_lines = []
        horiz_lines = []
        vert_lines = []

        if raw_lines is None:
            return all_lines, horiz_lines, vert_lines

        for line_pts in np.reshape(raw_lines, (-1, 4)):
            x1, y1, x2, y2 = [float(v) for v in line_pts]
            all_lines.append((x1, y1, x2, y2))

            dx = x2 - x1
            dy = y2 - y1
            angle = abs(np.degrees(np.arctan2(dy, dx))) % 180.0
            horizontal_deviation = min(angle, 180.0 - angle)
            vertical_deviation = abs(angle - 90.0)
            if horizontal_deviation <= self.config.orientation_tolerance_degrees:
                horiz_lines.append((x1, y1, x2, y2))
            elif vertical_deviation <= self.config.orientation_tolerance_degrees:
                vert_lines.append((x1, y1, x2, y2))

        merge_dist = scale * self.config.merge_distance_fraction
        max_collinear_gap = scale * self.config.max_collinear_gap_fraction
        max_seed_gap = max_collinear_gap * self.config.max_collinear_span_gap_multiplier
        horiz_lines = _fit_collinear_lines(
            horiz_lines,
            is_horizontal=True,
            dist_thresh=merge_dist,
            max_gap=max_collinear_gap,
            angle_thresh=self.config.merge_angle_degrees,
            max_seed_gap=max_seed_gap,
        )
        vert_lines = _fit_collinear_lines(
            vert_lines,
            is_horizontal=False,
            dist_thresh=merge_dist,
            max_gap=max_collinear_gap,
            angle_thresh=self.config.merge_angle_degrees,
            max_seed_gap=max_seed_gap,
        )
        return all_lines, horiz_lines, vert_lines

    def _score_homography(
        self,
        inv_H: np.ndarray,
        distance_map: np.ndarray
    ) -> Tuple[float, float, float, float]:
        """Trả độ phủ vạch, biên ngoài, biên đơn và vạch giao cầu yếu nhất."""
        h, w = distance_map.shape[:2]
        tolerance = max(
            2.0,
            min(h, w) * self.config.score_tolerance_fraction
        )
        supported = 0
        total = 0
        boundary_supported = 0
        boundary_total = 0
        boundary_indices = {0, 1, 4, 5}
        service_line_indices = {6, 7, 8, 9}
        line_supports: List[Optional[float]] = [None] * len(self.court_ref.lines_meters)
        proj_all = cv2.perspectiveTransform(self._ref_line_endpoints, inv_H)[0]
        for line_index in range(len(self.court_ref.lines_meters)):
            start = proj_all[2 * line_index]
            end = proj_all[2 * line_index + 1]
            if not np.isfinite(start).all() or not np.isfinite(end).all():
                continue
            length = float(np.linalg.norm(end - start))
            if not np.isfinite(length) or length < 2:
                continue
            count = max(2, int(np.ceil(length / max(2.0, tolerance / 2))))
            xs = np.linspace(start[0], end[0], count)
            ys = np.linspace(start[1], end[1], count)
            inside = (
                (xs >= 0)
                & (xs < w)
                & (ys >= 0)
                & (ys < h)
            )
            visible_count = int(np.count_nonzero(inside))
            if visible_count < 2:
                continue
            xi = np.clip(np.rint(xs[inside]).astype(np.int32), 0, w - 1)
            yi = np.clip(np.rint(ys[inside]).astype(np.int32), 0, h - 1)
            line_supported = int(np.count_nonzero(distance_map[yi, xi] <= tolerance))
            line_supports[line_index] = line_supported / visible_count
            supported += line_supported
            total += visible_count
            if line_index in boundary_indices:
                boundary_supported += line_supported
                boundary_total += visible_count
        all_support = supported / total if total else 0.0
        visible_boundaries = sum(
            1 for idx in boundary_indices if line_supports[idx] is not None
        )
        boundary_support = (
            boundary_supported / boundary_total
            if boundary_total and visible_boundaries >= 2
            else 0.0
        )
        visible_singles = [
            line_supports[idx] for idx in (2, 3) if line_supports[idx] is not None
        ]
        singles_sideline_support = min(visible_singles) if visible_singles else 0.0
        visible_service = [
            line_supports[idx]
            for idx in service_line_indices
            if line_supports[idx] is not None
        ]
        service_line_support = (
            min(visible_service) if len(visible_service) >= 2 else 0.0
        )
        return (
            all_support,
            boundary_support,
            singles_sideline_support,
            service_line_support
        )

    def _score_surface_consistency(
        self,
        inv_H: np.ndarray,
        lab_frame: np.ndarray
    ) -> Tuple[float, float]:
        """Đo độ đồng nhất màu bề mặt bên trong sân, bỏ qua phần lớn vạch."""
        xs = (0.22, 0.35, 0.65, 0.78)
        ys = (0.18, 0.28, 0.40, 0.60, 0.72, 0.82)
        court_points = np.array(
            [[[x * self.court_ref.WIDTH, y * self.court_ref.LENGTH]
              for y in ys for x in xs]],
            dtype=np.float32
        )
        image_points = cv2.perspectiveTransform(court_points, inv_H)[0]
        height, width = lab_frame.shape[:2]
        colors = []
        for x, y in image_points:
            if not np.isfinite((x, y)).all():
                continue
            px, py = int(round(x)), int(round(y))
            if not (0 <= px < width and 0 <= py < height):
                continue
            patch = lab_frame[
                max(0, py - 3):min(height, py + 4),
                max(0, px - 3):min(width, px + 4)
            ]
            colors.append(np.median(patch, axis=(0, 1)))
        if len(colors) < 8:
            return 0.0, 0.0
        colors_array = np.asarray(colors, dtype=np.float32)
        median_color = np.median(colors_array, axis=0)
        deviations = np.linalg.norm(colors_array - median_color, axis=1)
        consistent_count = np.count_nonzero(
            deviations <= self.config.surface_color_tolerance
        )
        global_consistency = float(consistent_count) / float(len(colors))

        core_points = np.array(
            [[[x * self.court_ref.WIDTH, y * self.court_ref.LENGTH]
              for y in (0.28, 0.40, 0.60, 0.72)
              for x in (0.35, 0.50, 0.65)]],
            dtype=np.float32
        )
        corner_points = np.array(
            [[[x * self.court_ref.WIDTH, y * self.court_ref.LENGTH]
              for x, y in ((0.12, 0.12), (0.88, 0.12),
                           (0.88, 0.88), (0.12, 0.88))]],
            dtype=np.float32
        )
        core_image = cv2.perspectiveTransform(core_points, inv_H)[0]
        corner_image = cv2.perspectiveTransform(corner_points, inv_H)[0]
        height, width = lab_frame.shape[:2]

        def patch_color(point):
            x, y = point
            if not np.isfinite((x, y)).all():
                return None
            px, py = int(round(x)), int(round(y))
            if not (0 <= px < width and 0 <= py < height):
                return None
            patch = lab_frame[
                max(0, py - 3):min(height, py + 4),
                max(0, px - 3):min(width, px + 4)
            ]
            return np.median(patch, axis=(0, 1))

        core_colors = []
        for point in core_image:
            color = patch_color(point)
            if color is not None:
                core_colors.append(color)
        if not core_colors:
            return global_consistency, 0.0
        core_median = np.median(np.asarray(core_colors), axis=0)
        corner_colors = []
        for point in corner_image:
            color = patch_color(point)
            if color is not None:
                corner_colors.append(color)
        if len(corner_colors) < 2:
            return global_consistency, 0.0
        corner_supported = sum(
            np.linalg.norm(color - core_median)
            <= self.config.surface_color_tolerance * 1.5
            for color in corner_colors
        )
        corner_consistency = float(corner_supported) / float(len(corner_colors))
        return global_consistency, corner_consistency

    def _select_spatially_diverse_lines(
        self,
        lines: List[Tuple[float, float, float, float]],
        axis: int,
        axis_size: int
    ) -> List[Tuple[float, float, float, float]]:
        """Retain strong segments across the frame while keeping top global lines."""
        target_count = self.config.max_candidates_per_direction
        ranked = sorted(
            lines,
            key=lambda line: np.hypot(line[2] - line[0], line[3] - line[1]),
            reverse=True
        )
        num_bins = max(2, target_count // 2)
        bins: List[List[Tuple[float, float, float, float]]] = [
            [] for _ in range(num_bins)
        ]
        for line in ranked:
            midpoint = (line[axis] + line[axis + 2]) / 2.0
            bin_index = min(
                num_bins - 1,
                max(0, int(midpoint / max(1, axis_size) * num_bins))
            )
            bins[bin_index].append(line)

        selected = [
            bucket[0]
            for bucket in bins
            if bucket
        ]
        selected_ids = {id(line) for line in selected}
        for line in ranked:
            if len(selected) >= target_count:
                break
            if id(line) not in selected_ids:
                selected.append(line)
                selected_ids.add(id(line))
        return selected

    @staticmethod
    def _order_quad_corners(pts: np.ndarray) -> np.ndarray:
        """Sắp xếp 4 điểm theo chiều kim đồng hồ quanh tâm."""
        center = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        ordered = pts[np.argsort(angles)]
        top_left_idx = int(np.argmin(ordered.sum(axis=1)))
        return np.roll(ordered, -top_left_idx, axis=0).astype(np.float32)

    def _subcourt_target_rects(self) -> List[np.ndarray]:
        """Các hình chữ nhật chuẩn trên sân (xoay 0°/90° và sân con khi bị cắt biên)."""
        W = self.court_ref.WIDTH
        L = self.court_ref.LENGTH
        s_near = self.court_ref.NET_Y - self.court_ref.SHORT_SERVICE_DIST
        s_far = self.court_ref.NET_Y + self.court_ref.SHORT_SERVICE_DIST
        y_ranges = (
            (0.0, L),
            (0.0, s_far),
            (s_near, L),
            (s_near, s_far),
            (0.0, s_near),
            (s_far, L),
        )
        rects = []
        for y1, y2 in y_ranges:
            base = np.array(
                [[0.0, y1], [W, y1], [W, y2], [0.0, y2]],
                dtype=np.float32,
            )
            rects.append(base)
            # Thử đủ 4 phép xoay để xử lý mọi góc máy ngang/nghiêng
            rects.append(np.roll(base, 1, axis=0))
            rects.append(np.roll(base, 2, axis=0))
            rects.append(np.roll(base, 3, axis=0))
        return rects

    def _evaluate_hypotheses(
        self,
        hypotheses: List[Tuple[float, np.ndarray]],
        target_rects: List[np.ndarray],
        distance_map: np.ndarray,
        lab_frame: np.ndarray,
    ) -> Tuple[float, float, Optional[np.ndarray], Optional[np.ndarray]]:
        """Chấm điểm danh sách tứ giác ứng viên với các hình chữ nhật chuẩn."""
        best_score = 0.0
        best_rank_score = -1.0
        best_H = None
        best_inv_H = None

        h_img, w_img = distance_map.shape[:2]
        full_ref_contour = self.court_ref.corners_meters.reshape(1, -1, 2)

        for area_fraction, corners in hypotheses:
            for target_rect in target_rects:
                H = cv2.getPerspectiveTransform(corners, target_rect)
                if H is None or not np.isfinite(H).all():
                    continue
                try:
                    inv_H = np.linalg.inv(H)
                except np.linalg.LinAlgError:
                    continue

                full_corners = cv2.perspectiveTransform(full_ref_contour, inv_H)[0]
                if not np.isfinite(full_corners).all():
                    continue
                if (
                    np.any(full_corners[:, 0] < -1.5 * w_img)
                    or np.any(full_corners[:, 0] > 2.5 * w_img)
                    or np.any(full_corners[:, 1] < -1.5 * h_img)
                    or np.any(full_corners[:, 1] > 2.5 * h_img)
                ):
                    continue
                if not cv2.isContourConvex(full_corners.reshape(-1, 1, 2)):
                    continue

                (
                    line_support,
                    boundary_support,
                    singles_sideline_support,
                    service_line_support,
                ) = self._score_homography(inv_H, distance_map)
                if (
                    boundary_support < self.config.min_boundary_support
                    or singles_sideline_support < self.config.min_singles_sideline_support
                    or service_line_support < self.config.min_service_line_support
                ):
                    continue
                surface_consistency, corner_consistency = self._score_surface_consistency(
                    inv_H,
                    lab_frame,
                )
                if (
                    surface_consistency < self.config.min_surface_consistency
                    or corner_consistency < self.config.min_corner_surface_consistency
                ):
                    continue
                score = (
                    (0.75 * line_support + 0.25 * boundary_support)
                    * surface_consistency
                    * (0.5 + 0.5 * singles_sideline_support)
                    * (0.5 + 0.5 * service_line_support)
                )
                rank_score = score * np.sqrt(area_fraction)
                if rank_score > best_rank_score:
                    best_rank_score = float(rank_score)
                    best_score = float(score)
                    best_H = H
                    best_inv_H = inv_H
        return best_score, best_rank_score, best_H, best_inv_H

    def _build_general_hypotheses(
        self,
        all_lines: List[Tuple[float, float, float, float]],
        frame_shape: Tuple[int, int],
        min_separation: float,
    ) -> List[Tuple[float, np.ndarray]]:
        """Tạo tứ giác ứng viên không phụ thuộc trục X/Y cho góc máy nghiêng chéo."""
        h, w = frame_shape[:2]
        top_lines = sorted(
            all_lines,
            key=lambda l: np.hypot(l[2] - l[0], l[3] - l[1]),
            reverse=True,
        )[:18]
        if len(top_lines) < 4:
            return []

        def line_angle(line):
            return float(np.degrees(np.arctan2(line[3] - line[1], line[2] - line[0])) % 180.0)

        def angle_diff(a, b):
            d = abs(a - b) % 180.0
            return min(d, 180.0 - d)

        angles = [line_angle(l) for l in top_lines]
        hypotheses: List[Tuple[float, np.ndarray]] = []
        n = len(top_lines)
        for i in range(n):
            for j in range(i + 1, n):
                if angle_diff(angles[i], angles[j]) > 35.0:
                    continue
                li, lj = top_lines[i], top_lines[j]
                if np.hypot(
                    (li[0] + li[2] - lj[0] - lj[2]) / 2.0,
                    (li[1] + li[3] - lj[1] - lj[3]) / 2.0,
                ) < min_separation:
                    continue
                for p in range(i + 1, n):
                    if p == j or angle_diff(angles[p], angles[i]) < 15.0:
                        continue
                    for q in range(p + 1, n):
                        if q == j or angle_diff(angles[p], angles[q]) > 45.0:
                            continue
                        if angle_diff(angles[q], angles[i]) < 15.0:
                            continue
                        lp, lq = top_lines[p], top_lines[q]
                        if np.hypot(
                            (lp[0] + lp[2] - lq[0] - lq[2]) / 2.0,
                            (lp[1] + lp[3] - lq[1] - lq[3]) / 2.0,
                        ) < min_separation:
                            continue
                        pts = [
                            _line_intersection(li, lp),
                            _line_intersection(li, lq),
                            _line_intersection(lj, lq),
                            _line_intersection(lj, lp),
                        ]
                        if any(pt is None for pt in pts):
                            continue
                        corners = self._order_quad_corners(np.array(pts, dtype=np.float32))
                        if not np.isfinite(corners).all():
                            continue
                        if (
                            np.any(corners[:, 0] < -0.5 * w)
                            or np.any(corners[:, 0] > 1.5 * w)
                            or np.any(corners[:, 1] < -0.5 * h)
                            or np.any(corners[:, 1] > 1.5 * h)
                        ):
                            continue
                        contour = corners.reshape(-1, 1, 2)
                        if not cv2.isContourConvex(contour):
                            continue
                        if not _is_valid_quad(corners, min_separation):
                            continue
                        area_fraction = abs(cv2.contourArea(contour)) / float(w * h)
                        if area_fraction < self.config.min_court_area_fraction:
                            continue
                        hypotheses.append((area_fraction, corners))
        hypotheses.sort(key=lambda item: item[0], reverse=True)
        return hypotheses[: min(512, self.config.max_homography_candidates)]

    def detect(
        self,
        frame: np.ndarray,
        min_confidence: Optional[float] = None
    ) -> bool:
        """Phát hiện sân, lưu homography và confidence; trả False nếu yếu."""
        self.homography = None
        self.inv_homography = None
        self.corners_cam = None
        self.confidence = 0.0
        self.failure_reason = None
        acceptance_threshold = (
            self.config.min_confidence
            if min_confidence is None
            else min_confidence
        )
        if not 0.0 <= acceptance_threshold <= 1.0:
            raise ValueError("min_confidence phải nằm trong [0, 1]")
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            self.failure_reason = "invalid_frame"
            return False

        h, w = frame.shape[:2]
        _, edges = self.preprocess_and_edges(frame)
        _, horiz_lines, vert_lines = self.detect_candidate_lines(edges, frame.shape)
        min_length = min(h, w) * self.config.min_line_length_fraction
        all_long = [
            line for line in (horiz_lines + vert_lines)
            if np.hypot(line[2] - line[0], line[3] - line[1]) >= min_length
        ]
        if len(all_long) < 4:
            self.failure_reason = "insufficient_long_lines"
            return False

        horiz_long = self._select_spatially_diverse_lines(
            [
                line for line in horiz_lines
                if np.hypot(line[2] - line[0], line[3] - line[1]) >= min_length
            ],
            axis=1,
            axis_size=h
        )
        vert_long = self._select_spatially_diverse_lines(
            [
                line for line in vert_lines
                if np.hypot(line[2] - line[0], line[3] - line[1]) >= min_length
            ],
            axis=0,
            axis_size=w
        )

        distance_map = cv2.distanceTransform(
            cv2.bitwise_not(edges),
            cv2.DIST_L2,
            3
        )
        lab_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        min_separation = min(h, w) * self.config.min_pair_separation_fraction
        best_score = 0.0
        best_H = None
        best_inv_H = None

        if len(horiz_long) >= 2 and len(vert_long) >= 2:
            horizontal_pairs = [
                pair for pair in combinations(horiz_long, 2)
                if np.hypot(
                    (pair[0][0] + pair[0][2] - pair[1][0] - pair[1][2]) / 2,
                    (pair[0][1] + pair[0][3] - pair[1][1] - pair[1][3]) / 2
                ) >= min_separation
            ]
            vertical_pairs = [
                pair for pair in combinations(vert_long, 2)
                if np.hypot(
                    (pair[0][0] + pair[0][2] - pair[1][0] - pair[1][2]) / 2,
                    (pair[0][1] + pair[0][3] - pair[1][1] - pair[1][3]) / 2
                ) >= min_separation
            ]

            hypotheses = []
            for horizontal_pair in horizontal_pairs:
                for vertical_pair in vertical_pairs:
                    h1, h2 = sorted(
                        horizontal_pair,
                        key=lambda line: (line[1] + line[3]) / 2.0
                    )
                    v1, v2 = sorted(
                        vertical_pair,
                        key=lambda line: (line[0] + line[2]) / 2.0
                    )
                    tl = _line_intersection(h1, v1)
                    tr = _line_intersection(h1, v2)
                    br = _line_intersection(h2, v2)
                    bl = _line_intersection(h2, v1)
                    if None in (tl, tr, br, bl):
                        continue

                    corners = np.array([tl, tr, br, bl], dtype=np.float32)
                    if not np.isfinite(corners).all():
                        continue
                    contour = corners.reshape(-1, 1, 2)
                    if not cv2.isContourConvex(contour):
                        continue
                    if not _is_valid_quad(corners, min_separation):
                        continue
                    if (
                        np.any(corners[:, 0] < -0.15 * w)
                        or np.any(corners[:, 0] > 1.15 * w)
                        or np.any(corners[:, 1] < -0.15 * h)
                        or np.any(corners[:, 1] > 1.15 * h)
                    ):
                        continue
                    area_fraction = abs(cv2.contourArea(contour)) / float(w * h)
                    if area_fraction < self.config.min_court_area_fraction:
                        continue
                    hypotheses.append((area_fraction, corners))

            hypotheses.sort(key=lambda item: item[0], reverse=True)
            hypotheses = hypotheses[:self.config.max_homography_candidates]
            best_score, _, best_H, best_inv_H = self._evaluate_hypotheses(
                hypotheses,
                [self.court_ref.corners_meters],
                distance_map,
                lab_frame,
            )

        if best_H is None or best_score < acceptance_threshold:
            general_hypotheses = self._build_general_hypotheses(
                all_long,
                frame.shape,
                min_separation,
            )
            if general_hypotheses:
                gen_score, _, gen_H, gen_inv_H = self._evaluate_hypotheses(
                    general_hypotheses,
                    self._subcourt_target_rects(),
                    distance_map,
                    lab_frame,
                )
                if gen_H is not None and gen_score > best_score:
                    best_score = gen_score
                    best_H = gen_H
                    best_inv_H = gen_inv_H

        self.confidence = float(best_score)
        if best_H is None or best_inv_H is None or best_score < acceptance_threshold:
            self.failure_reason = "low_confidence"
            return False

        projected_corners = cv2.perspectiveTransform(
            self.court_ref.corners_meters.reshape(1, -1, 2),
            best_inv_H,
        )[0]
        if not np.isfinite(projected_corners).all():
            self.failure_reason = "low_confidence"
            return False

        self.homography = best_H
        self.inv_homography = best_inv_H
        self.corners_cam = projected_corners.astype(np.float32)
        return True

    @staticmethod
    def _select_video_consensus(
        corners: List[np.ndarray],
        tolerance: float
    ) -> Optional[Tuple[int, ...]]:
        """Chọn cụm góc cùng một góc máy; trả None nếu các ứng viên mâu thuẫn."""
        if not corners:
            return None

        distances = np.zeros((len(corners), len(corners)), dtype=np.float32)
        for i, first in enumerate(corners):
            for j in range(i + 1, len(corners)):
                distance = float(np.mean(np.linalg.norm(
                    first - corners[j],
                    axis=1
                )))
                distances[i, j] = distance
                distances[j, i] = distance

        clusters = []
        for i in range(len(corners)):
            cluster = tuple(
                j for j in range(len(corners))
                if distances[i, j] <= tolerance
            )
            if cluster not in clusters:
                clusters.append(cluster)
        clusters.sort(key=lambda cluster: len(cluster), reverse=True)
        best_cluster = clusters[0]
        if len(clusters) > 1 and len(clusters[1]) == len(best_cluster):
            return None
        if len(corners) > 1 and len(best_cluster) == 1:
            return None
        return best_cluster

    def detect_video(
        self,
        video_path: str,
        max_samples: int = 24,
        corner_tolerance_fraction: float = 0.03,
        frame_limit: Optional[int] = None
    ) -> bool:
        """Hiệu chuẩn camera cố định bằng các hypothesis đồng thuận trên video."""
        self.homography = None
        self.inv_homography = None
        self.corners_cam = None
        self.confidence = 0.0
        self.failure_reason = None
        self.video_sample_count = 0
        self.video_consensus_count = 0
        if max_samples < 1:
            raise ValueError("max_samples phải lớn hơn 0")
        if not 0.0 < corner_tolerance_fraction <= 1.0:
            raise ValueError("corner_tolerance_fraction phải nằm trong (0, 1]")
        if frame_limit is not None and frame_limit < 1:
            raise ValueError("frame_limit phải lớn hơn 0")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Không mở được video: {video_path}")
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_limit is not None:
            frame_count = min(frame_count, frame_limit)
        if frame_count < 1:
            cap.release()
            raise RuntimeError(f"Video không có frame hợp lệ: {video_path}")

        sample_indices = np.unique(
            np.linspace(
                0,
                frame_count - 1,
                min(max_samples, frame_count),
                dtype=np.int64
            )
        )
        detections = []
        frame_shape = None
        candidate_confidence = min(
            self.config.min_confidence,
            max(0.54, self.config.min_confidence - 0.11)
        )
        try:
            for frame_index in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
                read_ok, frame = cap.read()
                if not read_ok or frame is None:
                    continue
                frame_shape = frame.shape
                self.video_sample_count += 1
                if self.detect(frame, min_confidence=candidate_confidence):
                    if (
                        self.homography is None
                        or self.inv_homography is None
                        or self.corners_cam is None
                    ):
                        raise RuntimeError(
                            "detect() trả True nhưng không lưu homography và góc sân"
                        )
                    detections.append({
                        "homography": self.homography.copy(),
                        "inverse": self.inv_homography.copy(),
                        "corners": self.corners_cam.copy(),
                        "confidence": self.confidence,
                    })
        finally:
            cap.release()

        if not detections:
            self.failure_reason = "video_no_valid_frame"
            return False

        tolerance = max(8.0, min(frame_shape[:2]) * corner_tolerance_fraction)
        best_cluster = self._select_video_consensus(
            [detection["corners"] for detection in detections],
            tolerance
        )
        if best_cluster is None:
            self.failure_reason = "video_inconsistent_court"
            return False

        self.video_consensus_count = len(best_cluster)
        highest_consensus_confidence = max(
            detections[index]["confidence"] for index in best_cluster
        )
        if (
            len(best_cluster) < 2
            and highest_consensus_confidence < self.config.min_confidence
        ):
            self.failure_reason = "video_weak_single_candidate"
            return False
        medoid_index = min(
            best_cluster,
            key=lambda index: (
                sum(
                    float(np.mean(np.linalg.norm(
                        detections[index]["corners"]
                        - detections[other]["corners"],
                        axis=1
                    )))
                    for other in best_cluster
                ),
                -detections[index]["confidence"]
            )
        )
        selected = detections[medoid_index]
        self.homography = selected["homography"]
        self.inv_homography = selected["inverse"]
        self.corners_cam = selected["corners"]
        self.confidence = selected["confidence"]
        self.failure_reason = None
        return True

    def manual_region_corners(self, region: str = "full") -> np.ndarray:
        """Trả 4 góc chuẩn (mét) theo thứ tự TL, TR, BR, BL cho vùng sân đã chọn."""
        W = self.court_ref.WIDTH
        L = self.court_ref.LENGTH
        s_near = self.court_ref.NET_Y - self.court_ref.SHORT_SERVICE_DIST
        s_far = self.court_ref.NET_Y + self.court_ref.SHORT_SERVICE_DIST
        regions = {
            "full": (0.0, L),
            "top_half": (0.0, self.court_ref.NET_Y),
            "bottom_half": (self.court_ref.NET_Y, L),
            "inner_service": (s_near, s_far),
            "top_to_near_service": (0.0, s_near),
            "top_to_far_service": (0.0, s_far),
            "far_service_to_bottom": (s_near, L),
        }
        if region not in regions:
            valid = ", ".join(regions.keys())
            raise ValueError(f"region không hợp lệ '{region}'. Chọn một trong: {valid}")
        y1, y2 = regions[region]
        return np.array(
            [[0.0, y1], [W, y1], [W, y2], [0.0, y2]],
            dtype=np.float32,
        )

    def calibrate_from_points(
        self,
        image_points: List[Tuple[float, float]] | np.ndarray,
        region: str = "full",
        target_meters: Optional[np.ndarray] = None,
    ) -> bool:
        """Tính Homography từ 4 điểm do người dùng chọn (góc sân hoặc góc vùng cạnh thấy được)."""
        src_pts = np.asarray(image_points, dtype=np.float32)
        if src_pts.shape != (4, 2) or not np.isfinite(src_pts).all():
            raise ValueError("Cần đúng 4 điểm tọa độ ảnh (4, 2) hợp lệ")

        dst_pts = (
            self.manual_region_corners(region)
            if target_meters is None
            else np.asarray(target_meters, dtype=np.float32)
        )
        if dst_pts.shape != (4, 2) or not np.isfinite(dst_pts).all():
            raise ValueError("target_meters cần có dạng (4, 2) hợp lệ")

        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        if H is None or not np.isfinite(H).all():
            self.failure_reason = "invalid_manual_homography"
            return False
        try:
            inv_H = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            self.failure_reason = "singular_manual_homography"
            return False

        projected_corners = cv2.perspectiveTransform(
            self.court_ref.corners_meters.reshape(1, -1, 2),
            inv_H,
        )[0]
        if not np.isfinite(projected_corners).all():
            self.failure_reason = "invalid_manual_projection"
            return False

        self.homography = H
        self.inv_homography = inv_H
        self.corners_cam = projected_corners.astype(np.float32)
        self.confidence = 1.0
        self.failure_reason = None
        return True

    def calibrate_from_edges(
        self,
        edge_points: List[Tuple[float, float]] | np.ndarray,
        region: str = "full",
        target_meters: Optional[np.ndarray] = None,
    ) -> bool:
        """Tính Homography từ 8 điểm nằm trên 4 cạnh (Trên, Phải, Dưới, Trái) khi góc bị che khuất."""
        pts = np.asarray(edge_points, dtype=np.float32)
        if pts.shape != (8, 2) or not np.isfinite(pts).all():
            raise ValueError("Cần đúng 8 điểm tọa độ ảnh (8, 2): 2 điểm mỗi cạnh (Trên, Phải, Dưới, Trái)")

        edges = []
        for idx in range(4):
            p1 = pts[2 * idx]
            p2 = pts[2 * idx + 1]
            if float(np.linalg.norm(p2 - p1)) < 1.0:
                self.failure_reason = "degenerate_manual_edge"
                return False
            edges.append((float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])))

        top_edge, right_edge, bottom_edge, left_edge = edges
        tl = _line_intersection(top_edge, left_edge)
        tr = _line_intersection(top_edge, right_edge)
        br = _line_intersection(bottom_edge, right_edge)
        bl = _line_intersection(bottom_edge, left_edge)
        if None in (tl, tr, br, bl):
            self.failure_reason = "parallel_manual_edges"
            return False

        return self.calibrate_from_points(
            [tl, tr, br, bl],
            region=region,
            target_meters=target_meters,
        )

    def draw_detected_court(self, frame: np.ndarray) -> np.ndarray:
        """Vẽ toàn bộ vạch sân chuẩn được chiếu ngược lên ảnh camera để kiểm chứng."""
        vis = frame.copy()
        if self.inv_homography is None:
            return vis

        for x1, y1, x2, y2 in self.court_ref.lines_meters:
            pts = np.array([[[x1, y1]], [[x2, y2]]], dtype=np.float32)
            proj_pts = cv2.perspectiveTransform(pts, self.inv_homography)
            if not np.isfinite(proj_pts).all():
                continue
            p1 = tuple(np.rint(proj_pts[0, 0]).astype(int))
            p2 = tuple(np.rint(proj_pts[1, 0]).astype(int))
            visible, p1, p2 = cv2.clipLine(
                (0, 0, frame.shape[1], frame.shape[0]),
                p1,
                p2
            )
            if not visible:
                continue
            cv2.line(vis, p1, p2, (0, 255, 0), 2, cv2.LINE_AA)

        if self.corners_cam is not None:
            for idx, (cx, cy) in enumerate(self.corners_cam):
                cv2.circle(vis, (int(cx), int(cy)), 7, (0, 0, 255), -1, cv2.LINE_AA)
                cv2.putText(vis, f"C{idx+1}", (int(cx) + 8, int(cy) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        return vis


MANUAL_REGION_CHOICES = (
    ("1", "full", "Toan san (4 goc ngoai)"),
    ("2", "top_half", "Nua san tren (bien tren -> luoi)"),
    ("3", "bottom_half", "Nua san duoi (luoi -> bien duoi)"),
    ("4", "inner_service", "Giua 2 vach giao cau ngan"),
    ("5", "top_to_near_service", "Bien tren -> vach giao cau ngan tren"),
    ("6", "top_to_far_service", "Bien tren -> vach giao cau ngan duoi"),
    ("7", "far_service_to_bottom", "Vach giao cau ngan tren -> bien duoi"),
)


def select_points_interactively(
    frame: np.ndarray,
    initial_region: str = "full",
    initial_mode: str = "corners",
    window_name: str = "Hieu chuan san thu cong",
) -> Optional[Tuple[List[Tuple[float, float]], str, str]]:
    """Mở cửa sổ OpenCV cho người dùng chọn 4 điểm góc hoặc 8 điểm trên 4 cạnh."""
    if initial_mode not in ("corners", "edges"):
        raise ValueError("initial_mode phải là 'corners' hoặc 'edges'")

    points: List[Tuple[float, float]] = []
    region = initial_region
    mode = initial_mode
    preview_detector = CourtDetector()
    key_to_region = {ord(k): name for k, name, _ in MANUAL_REGION_CHOICES}
    edge_names = ("Canh tren", "Canh phai", "Canh duoi", "Canh trai")
    edge_colors = ((0, 255, 255), (255, 180, 0), (255, 0, 255), (0, 165, 255))

    def required_count() -> int:
        return 4 if mode == "corners" else 8

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < required_count():
            points.append((float(x), float(y)))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)

    try:
        while True:
            canvas = frame.copy()
            target_n = required_count()
            if len(points) == target_n:
                ok = (
                    preview_detector.calibrate_from_points(points, region=region)
                    if mode == "corners"
                    else preview_detector.calibrate_from_edges(points, region=region)
                )
                if ok:
                    canvas = preview_detector.draw_detected_court(canvas)

            for idx, (px, py) in enumerate(points):
                color = (0, 255, 255) if mode == "corners" else edge_colors[idx // 2]
                label = (
                    f"C{idx + 1}"
                    if mode == "corners"
                    else f"E{idx // 2 + 1}.{idx % 2 + 1}"
                )
                cv2.circle(canvas, (int(px), int(py)), 6, color, -1, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    label,
                    (int(px) + 8, int(py) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            if mode == "corners" and len(points) >= 2:
                poly = np.array(points, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(canvas, [poly], len(points) == 4, (0, 200, 255), 2, cv2.LINE_AA)
            elif mode == "edges":
                for e_idx in range(len(points) // 2):
                    p1 = (int(points[2 * e_idx][0]), int(points[2 * e_idx][1]))
                    p2 = (int(points[2 * e_idx + 1][0]), int(points[2 * e_idx + 1][1]))
                    cv2.line(canvas, p1, p2, edge_colors[e_idx], 2, cv2.LINE_AA)

            region_label = next(
                (desc for _, name, desc in MANUAL_REGION_CHOICES if name == region),
                region,
            )
            if mode == "corners":
                step_hint = f"Che do [4 goc]: da chon {len(points)}/4 (TL -> TR -> BR -> BL)"
            else:
                cur_edge = edge_names[min(3, len(points) // 2)]
                step_hint = f"Che do [8 diem 4 canh]: {len(points)}/8 - Dang chon: {cur_edge}"
            lines_hud = [
                f"Vung [{region}]: {region_label} (phim 1-7 doi vung | M doi che do)",
                step_hint,
                "Click trai: chon | Click phai/R: xoa | Enter/Space: Xac nhan | Esc/Q: Huy",
            ]
            for i, text in enumerate(lines_hud):
                cv2.putText(
                    canvas,
                    text,
                    (14, 28 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 0, 0),
                    3,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    canvas,
                    text,
                    (14, 28 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(20) & 0xFF
            if key in key_to_region:
                region = key_to_region[key]
            elif key in (ord("m"), ord("M")):
                mode = "edges" if mode == "corners" else "corners"
                points.clear()
            elif key in (ord("r"), ord("R")):
                points.clear()
            elif key in (13, 32) and len(points) == required_count():
                return points, region, mode
            elif key in (27, ord("q"), ord("Q")):
                return None
    finally:
        cv2.destroyWindow(window_name)


def _parse_points_arg(raw_points: List[str]) -> List[Tuple[float, float]]:
    if len(raw_points) not in (4, 8):
        raise ValueError("--points cần đúng 4 điểm (góc) hoặc 8 điểm (2 điểm/cạnh) dạng x,y")
    parsed: List[Tuple[float, float]] = []
    for item in raw_points:
        parts = item.split(",")
        if len(parts) != 2:
            raise ValueError(f"Điểm không hợp lệ '{item}', cần dạng x,y")
        parsed.append((float(parts[0]), float(parts[1])))
    return parsed


def main():
    parser = argparse.ArgumentParser(description="Test Badminton Court Detector")
    parser.add_argument("--video", type=str, default="Dataset/Test/match1/video/1_05_02.mp4")
    parser.add_argument("--output", type=str, default="output/court_detected.jpg")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--manual", action="store_true", help="Mở giao diện chọn điểm thủ công ngay")
    parser.add_argument(
        "--manual-mode",
        type=str,
        default="corners",
        choices=("corners", "edges"),
        help="Chế độ chọn tay: corners (4 điểm góc) hoặc edges (8 điểm trên 4 cạnh khi góc bị khuất)",
    )
    parser.add_argument(
        "--manual-region",
        type=str,
        default="full",
        choices=[name for _, name, _ in MANUAL_REGION_CHOICES],
        help="Vùng sân tương ứng với 4 điểm/4 cạnh chọn tay (mặc định: full)",
    )
    parser.add_argument(
        "--points",
        nargs="+",
        type=str,
        default=None,
        help="Truyền trực tiếp 4 điểm góc hoặc 8 điểm trên 4 cạnh dạng x,y",
    )
    parser.add_argument(
        "--no-manual-fallback",
        action="store_true",
        help="Không mở giao diện chọn tay khi tự động nhận diện thất bại",
    )
    args = parser.parse_args()
    if args.samples < 1:
        raise ValueError("--samples phải lớn hơn 0")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.video}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_count = min(args.samples, frame_count) if frame_count > 0 else args.samples
    detector = CourtDetector()
    best_frame = None
    fallback_frame = None
    best_confidence = -1.0
    best_seen_confidence = 0.0
    read_frames = 0
    for frame_index in np.linspace(
        0,
        max(0, frame_count - 1),
        sample_count,
        dtype=np.int64
    ):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ret, frame = cap.read()
        if not ret or frame is None:
            continue
        read_frames += 1
        if fallback_frame is None:
            fallback_frame = frame.copy()
        if args.manual or args.points is not None:
            break
        detected = detector.detect(frame)
        best_seen_confidence = max(best_seen_confidence, detector.confidence)
        if detected and detector.confidence > best_confidence:
            best_frame = frame.copy()
            best_confidence = detector.confidence
            best_detector = CourtDetector(detector.config)
            best_detector.homography = detector.homography.copy()
            best_detector.inv_homography = detector.inv_homography.copy()
            best_detector.corners_cam = detector.corners_cam.copy()
            best_detector.confidence = detector.confidence
    cap.release()
    if read_frames == 0 or fallback_frame is None:
        raise RuntimeError(f"Không đọc được frame hợp lệ từ video: {args.video}")

    if best_frame is None:
        if args.points is not None:
            pts = _parse_points_arg(args.points)
            region = args.manual_region
            mode = "edges" if len(pts) == 8 else "corners"
        elif args.manual or (not args.no_manual_fallback and sys.stdin.isatty()):
            print(
                f"Không tự động nhận diện được sân (cao nhất: {best_seen_confidence:.2f}). "
                "Đang mở cửa sổ chọn điểm thủ công..."
            )
            selection = select_points_interactively(
                fallback_frame,
                initial_region=args.manual_region,
                initial_mode=args.manual_mode,
            )
            if selection is None:
                raise RuntimeError("Người dùng đã hủy chọn điểm thủ công")
            pts, region, mode = selection
        else:
            raise RuntimeError(
                f"Không phát hiện được sân đạt ngưỡng tin cậy "
                f"({detector.config.min_confidence:.2f}) trong {read_frames} frame mẫu "
                f"(độ tin cậy cao nhất: {best_seen_confidence:.2f}, "
                f"lý do cuối: {detector.failure_reason})"
            )

        best_detector = CourtDetector(detector.config)
        ok = (
            best_detector.calibrate_from_points(pts, region=region)
            if mode == "corners"
            else best_detector.calibrate_from_edges(pts, region=region)
        )
        if not ok:
            raise RuntimeError(f"Không thể tính homography từ các điểm đã chọn: {best_detector.failure_reason}")
        best_frame = fallback_frame
        best_confidence = best_detector.confidence

    print(f"--> Độ tin cậy court detector: {best_confidence:.2f}")
    vis = best_detector.draw_detected_court(best_frame)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(args.output, vis):
        raise RuntimeError(f"Không lưu được ảnh kết quả: {args.output}")
    print(f"--> Đã lưu ảnh kết quả tại: {args.output}")


if __name__ == "__main__":
    main()
