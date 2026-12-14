"""
Định nghĩa kích thước chuẩn quốc tế của sân cầu lông (BWF) và hàm vẽ sân 2D (Bird's-Eye View).
Kích thước chuẩn (tính bằng mét):
- Chiều dài toàn sân: 13.40 m
- Chiều rộng đánh đôi: 6.10 m (biên ngoài)
- Chiều rộng đánh đơn: 5.18 m (biên trong, cách biên ngoài 0.46 m mỗi bên)
- Khoảng cách từ lưới tới vạch giao cầu ngắn: 1.98 m
- Khoảng cách từ biên cuối tới vạch giao cầu dài (đánh đôi): 0.76 m
"""
from typing import Dict, List, Tuple
import cv2
import numpy as np


class BadmintonCourtReference:
    """Hệ tọa độ chuẩn sân cầu lông 2D (đơn vị: mét) với gốc (0, 0) ở góc trên-trái."""

    LENGTH = 13.40
    WIDTH = 6.10
    SINGLES_OFFSET = 0.46
    NET_Y = 6.70
    SHORT_SERVICE_DIST = 1.98
    DOUBLE_BACK_DIST = 0.76

    def __init__(self):
        # 4 góc ngoài cùng của sân (theo chiều kim đồng hồ: Top-Left, Top-Right, Bottom-Right, Bottom-Left)
        self.corners_meters = np.array([
            [0.0, 0.0],
            [self.WIDTH, 0.0],
            [self.WIDTH, self.LENGTH],
            [0.0, self.LENGTH],
        ], dtype=np.float32)

        # Danh sách các đoạn thẳng (x1, y1, x2, y2) theo mét cấu thành sân cầu lông
        self.lines_meters: List[Tuple[float, float, float, float]] = [
            # Biên dọc ngoài (đánh đôi)
            (0.0, 0.0, 0.0, self.LENGTH),
            (self.WIDTH, 0.0, self.WIDTH, self.LENGTH),
            # Biên dọc trong (đánh đơn)
            (self.SINGLES_OFFSET, 0.0, self.SINGLES_OFFSET, self.LENGTH),
            (self.WIDTH - self.SINGLES_OFFSET, 0.0, self.WIDTH - self.SINGLES_OFFSET, self.LENGTH),
            # Biên ngang cuối sân
            (0.0, 0.0, self.WIDTH, 0.0),
            (0.0, self.LENGTH, self.WIDTH, self.LENGTH),
            # Vạch giao cầu dài (đánh đôi)
            (0.0, self.DOUBLE_BACK_DIST, self.WIDTH, self.DOUBLE_BACK_DIST),
            (0.0, self.LENGTH - self.DOUBLE_BACK_DIST, self.WIDTH, self.LENGTH - self.DOUBLE_BACK_DIST),
            # Vạch giao cầu ngắn
            (0.0, self.NET_Y - self.SHORT_SERVICE_DIST, self.WIDTH, self.NET_Y - self.SHORT_SERVICE_DIST),
            (0.0, self.NET_Y + self.SHORT_SERVICE_DIST, self.WIDTH, self.NET_Y + self.SHORT_SERVICE_DIST),
            # Vạch chia ô giao cầu giữa sân
            (self.WIDTH / 2.0, 0.0, self.WIDTH / 2.0, self.NET_Y - self.SHORT_SERVICE_DIST),
            (self.WIDTH / 2.0, self.NET_Y + self.SHORT_SERVICE_DIST, self.WIDTH / 2.0, self.LENGTH),
        ]

    def build_2d_court_image(self, scale: int = 40, padding: int = 30) -> Tuple[np.ndarray, Dict[str, float]]:
        """
        Vẽ hình ảnh sân cầu lông 2D chuẩn (Bird's-Eye View).
        Args:
            scale: Số pixel cho 1 mét (mặc định 40 px/m -> sân ~244x536 px).
            padding: Lề xung quanh sân (pixel).
        Returns:
            (img, meta): Ảnh BGR và thông số scale/padding để chiếu điểm lên ảnh 2D.
        """
        court_w = int(round(self.WIDTH * scale))
        court_h = int(round(self.LENGTH * scale))
        img_w = court_w + 2 * padding
        img_h = court_h + 2 * padding

        # Nền thảm xanh lá đặc trưng của sân cầu lông
        img = np.full((img_h, img_w, 3), (45, 110, 40), dtype=np.uint8)
        cv2.rectangle(img, (padding, padding), (padding + court_w, padding + court_h), (60, 140, 50), -1)

        # Vẽ các vạch sân màu trắng
        for x1, y1, x2, y2 in self.lines_meters:
            pt1 = (int(round(padding + x1 * scale)), int(round(padding + y1 * scale)))
            pt2 = (int(round(padding + x2 * scale)), int(round(padding + y2 * scale)))
            cv2.line(img, pt1, pt2, (245, 245, 245), 2, cv2.LINE_AA)

        # Vẽ đường lưới ở giữa sân (nét đứt / màu vàng nhạt)
        net_y_px = int(round(padding + self.NET_Y * scale))
        cv2.line(img, (padding - 8, net_y_px), (padding + court_w + 8, net_y_px), (0, 220, 255), 2, cv2.LINE_AA)

        return img, {"scale": float(scale), "padding": float(padding)}
