# Badminton Analyst 🏸

Hệ thống phân tích video cầu lông tự động từ góc quay trận đấu: nhận diện sân & biến đổi Homography 2D, theo dõi quỹ đạo cầu lông (TrackNetV3 + nội suy + làm mượt), theo dõi vị trí chân hai vận động viên (YOLO Pose), phát hiện pha chạm cầu, phân loại cú đánh theo chuẩn ShuttleSet (6 lớp), ước lượng tốc độ cầu, xuất ảnh Heatmap di chuyển và cung cấp giao diện Web Demo bằng Streamlit.

## Giao diện minh họa (Web Demo)

![Badminton Match Analyst Dashboard](docs/images/dashboard_demo.jpg)

## Tính năng chính

1. **Nhận diện sân & Homography (`src/pose_and_court/court_detector.py`)**
   - Tiền xử lý Top-Hat kết hợp lọc nhiễu Otsu + Canny + HoughLinesP, chặn ghép nối đoạn thẳng quá xa và kiểm tra đồng nhất bề mặt sân để tính ma trận biến đổi phối cảnh `H` sang sân chuẩn BWF (`6.10 m x 13.40 m`).
   - Hỗ trợ hiệu chuẩn thủ công khi góc máy bị khuất hoặc góc thấp: chọn **4 điểm góc** hoặc **8 điểm trên 4 cạnh** (`--manual-mode edges`).
2. **Theo dõi cầu lông (`src/shuttlecock_tracker/predict.py`)**
   - Sử dụng **TrackNetV3** (tối ưu chạy qua **OpenVINO CPU** hoặc PyTorch).
   - Tích hợp `postprocess_trajectory`: lọc điểm ngoại lai, nội suy tuyến tính các đoạn mất cầu ngắn (`--max_interp_gap`) và làm mượt quỹ đạo theo cửa sổ tam giác (`--smooth_window`).
3. **Theo dõi vận động viên (`src/pose_and_court/player_pose.py`)**
   - Dùng YOLOv8-Pose để tách `P1` (sân trên) và `P2` (sân dưới) dựa trên tọa độ chân trong không gian sân chuẩn.
4. **Phân loại cú đánh ShuttleSet & ước lượng tốc độ (`src/shot_classifier/`)**
   - Phát hiện thời điểm chạm cầu (`event_detector.py`) từ biến thiên vận tốc cầu và vị trí cổ tay.
   - Quy đổi tọa độ sân sang 16 ô ShuttleSet (`court_meters_to_area`) và phân loại 6 loại cú đánh (`smash`, `clear`, `drop`, `drive`, `net shot`, `lob/lift`) bằng mạng MLP huấn luyện trên ShuttleSet (`train.py`).
   - Ước lượng tốc độ cầu chiếu mặt sân (`km/h`) ngay sau khi rời vợt.
5. **Pipeline tổng hợp & Web Demo (`src/analyze_video.py`, `src/app.py`)**
   - Xuất video phân tích chuẩn **H.264** phát trực tiếp trên trình duyệt (quỹ đạo cầu mượt, vòng tròn dưới chân VĐV, banner cú đánh + tốc độ và bảng `SHOT HISTORY`).
   - Xuất ảnh **Heatmap** di chuyển của hai VĐV trên sân 2D và báo cáo JSON chi tiết từng pha cầu.
   - Giao diện **Streamlit** hiển thị thanh tiến độ `%` theo từng bước, trình phát video trực tiếp, biểu đồ phân bố cú đánh và bảng chi tiết có bộ lọc.

## Cấu trúc thư mục

```text
Badminton_Analyst/
├── src/
│   ├── app.py                        # Giao diện Web Demo (Streamlit)
│   ├── analyze_video.py              # Pipeline tổng hợp (video + heatmap + JSON)
│   ├── pose_and_court/
│   │   ├── court_detector.py         # Nhận diện sân & hiệu chuẩn tay 4 góc / 8 cạnh
│   │   ├── court_reference.py        # Hệ tọa độ sân chuẩn BWF 2D
│   │   ├── player_pose.py            # Theo dõi 2 VĐV (YOLO Pose)
│   │   └── court_pose_trajectory.py  # Chiếu quỹ đạo di chuyển lên minimap 2D
│   ├── shuttlecock_tracker/
│   │   ├── predict.py                # Suy luận TrackNetV3, nội suy & làm mượt cầu
│   │   └── tracknet_v3.py            # Kiến trúc TrackNetV3 & AttentionTrackNet
│   └── shot_classifier/
│       ├── shot_classifier.py        # Mạng MLP ShuttleSet & quy đổi 16 ô sân
│       ├── train.py                  # Huấn luyện từ các file CSV ShuttleSet
│       ├── event_detector.py         # Phát hiện pha chạm cầu
│       ├── recognize_video.py        # Chạy phân loại cú đánh & tốc độ trên video
│       └── visualization.py          # Vẽ bảng Shot History & banner lên video
├── tests/                            # Bộ unit tests
├── docs/                             # Tài liệu kỹ thuật chi tiết
├── weights/                          # Checkpoint mô hình (ignored trên git)
├── Dataset/                          # Dữ liệu video & ShuttleSet CSV (ignored trên git)
└── requirements.txt
```

## Cài đặt môi trường

Yêu cầu Python 3.10+. Tại thư mục gốc của project:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Đảm bảo các trọng số mô hình được đặt trong `weights/`:
- `weights/yolov8n-pose.pt`
- `weights/tracknetv3/ckpts/TrackNet_best.pt`
- `weights/shot_classifier.pt` (tạo bằng bước train ShuttleSet bên dưới)

## Hướng dẫn sử dụng

### 1. Chạy Web Demo (Streamlit)

```powershell
.\.venv\Scripts\streamlit.exe run src\app.py
```

Mở trình duyệt theo địa chỉ hiển thị (mặc định `http://localhost:8501`), tải lên video `.mp4` hoặc chọn video mẫu trong `Dataset/` và nhấn **Bắt đầu phân tích**.

### 2. Chạy pipeline tổng hợp qua CLI

```powershell
.\.venv\Scripts\python.exe src\analyze_video.py --video "Dataset\Test\match1\video\1_05_02.mp4" --output-dir "output"
```

Kết quả tạo ra trong `output/`:
- `<ten_video>_analyzed.mp4`: video tổng hợp chuẩn H.264.
- `<ten_video>_heatmap.jpg`: ảnh heatmap di chuyển của VĐV.
- `<ten_video>_analysis.json`: báo cáo JSON toàn bộ các pha cầu.

### 3. Huấn luyện lại bộ phân loại ShuttleSet

```powershell
.\.venv\Scripts\python.exe src\shot_classifier\train.py --dataset-root "Dataset\ShuttleSet" --output "weights\shot_classifier.pt"
```

### 4. Chạy từng module riêng lẻ

```powershell
# Kiểm tra nhận diện sân (hỗ trợ chọn tay 4 góc hoặc 8 điểm trên 4 cạnh khi góc bị khuất)
.\.venv\Scripts\python.exe src\pose_and_court\court_detector.py --video "Dataset\Test\match1\video\1_05_02.mp4"

# Theo dõi cầu lông (có nội suy & làm mượt)
.\.venv\Scripts\python.exe src\shuttlecock_tracker\predict.py --video "Dataset\Test\match1\video\1_05_02.mp4" --output_dir "output"
```

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```
