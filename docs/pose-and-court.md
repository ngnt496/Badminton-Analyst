# Phát hiện người chơi và sân cầu lông

Tài liệu mô tả pipeline YOLO Pose, cách gán mỗi người chơi vào một nửa sân,
phát hiện court bằng hình học ảnh và các tham số có thể điều chỉnh.

## Luồng tổng thể

1. Đọc video theo từng frame.
2. Khi `--court_detection auto`, thử phát hiện bốn góc sân bằng đường thẳng và
   chấm điểm hình học. Nếu court được xác nhận, lưu homography và dùng lại cho
   các frame tiếp theo. Nếu chưa tìm được, thử lại sau khoảng hai giây.
3. Gọi YOLO Pose để tìm người và 17 keypoint COCO.
4. Ước lượng điểm chân bằng trung điểm hai mắt cá chân; nếu chỉ một mắt cá đủ
   confidence thì dùng nó, nếu không thì dùng giữa cạnh dưới bounding box.
5. Gán người theo nửa sân, ghép với vị trí gần nhất ở frame trước, làm mượt
   vị trí chân và vẽ khung xương/vệt di chuyển.
6. Ghi video overlay và JSON theo từng frame.

## Player pose

`BadmintonPlayerTracker` dùng API `ultralytics.YOLO` với model pose pretrained
(mặc định `weights/yolov8n-pose.pt`). YOLO trả bounding box, confidence, 17
điểm khớp và confidence từng keypoint. Mỗi player được biểu diễn bằng bounding
box, confidence, điểm chân, 17 keypoint COCO cùng phía sân (`top` hoặc
`bottom`).

### Chọn và theo dõi người chơi

- Bỏ detection có confidence thấp hơn `--conf`, hoặc tâm bounding box nằm trong
  lề ngang `edge_margin_fraction` (mặc định 2% ảnh).
- Gán nửa sân dựa trên tọa độ chân. Có homography thì đổi tọa độ camera sang
  sân chuẩn `6,10 x 13,40 m`, phân chia tại đường lưới; nếu không có homography
  thì dùng nửa trên/dưới khung hình.
- Khi có nhiều người trong cùng nửa sân, chọn detection gần vị trí chân trước
  nhất, có điều chỉnh theo confidence. Nếu chưa có lịch sử, ưu tiên confidence
  và diện tích bounding box.
- Chuyển động được chuẩn hóa theo đường chéo ảnh; mặc định bước lớn hơn
  `--max_track_distance 0.20` bị bỏ. Sau 15 frame mất dấu, vị trí cũ được xóa.
  Vị trí chân được làm mượt theo tỷ lệ 65% vị trí trước, 35% detection mới.

Đây là ghép vị trí theo từng nửa sân, không phải tracker ID như ByteTrack. Khi
hai người đổi sân, bị che lâu hoặc YOLO bỏ sót, danh tính player có thể bị đổi.
Ngưỡng keypoint `--kpt_conf` chỉ quyết định dùng keypoint nào để tính/vẽ; nếu
hai mắt cá không đủ tin cậy, đáy hộp người là phương án dự phòng.

### Chạy

```powershell
python src\pose_and_court\player_pose.py --video "Dataset\Test\match1\video\1_05_02.mp4" --model "weights\yolov8n-pose.pt" --max_frames 150
```

Kết quả mặc định là `output/<ten_video>_pose.mp4` và
`output/<ten_video>_pose.json`. Mỗi phần tử JSON có `frame`, `player1_top` và
`player2_bottom`; detection chứa bbox, confidence, keypoints và `feet_pos` ở
tọa độ pixel của frame gốc.

Các giá trị `--conf`, `--kpt_conf`, `--max_track_distance`, `--device` đều có
thể điều chỉnh. Dùng `--court_detection off` để bỏ detector sân và luôn chia
theo nửa ảnh. `--max_frames` giới hạn số frame đầu vào để thử nhanh.

## Court detector

`CourtDetector` tìm tứ giác sân bằng các họ đường ngang/dọc trong ảnh. Nó trả
về:

- `corners_cam`: bốn góc ảnh theo thứ tự TL, TR, BR, BL.
- `homography`: ma trận biến đổi từ camera sang hệ tọa độ sân chuẩn (mét).
- `inv_homography`: phép biến đổi ngược dùng để vẽ court lên frame.
- `confidence`: điểm tổng hợp từ độ phủ các vạch và độ nhất quán bề mặt sân;
  đây là điểm heuristic, không phải xác suất đã hiệu chuẩn.
- `failure_reason`: lý do từ chối, ví dụ frame không hợp lệ, thiếu họ đường,
  không đủ đường dài hoặc confidence thấp.

### Các bước xử lý

1. Chuyển BGR sang grayscale và dùng morphological top-hat để tăng tương phản
   vạch sáng.
2. Tính ngưỡng Canny thích ứng từ các pixel top-hat khác 0, chạy Canny trực
   tiếp trên ảnh top-hat. Nếu có ROI, bỏ các cạnh bên ngoài ROI. Không tạo mask
   nhị phân bằng Otsu hay mask vàng HSV.
3. HoughLinesP tìm đoạn thẳng. Phân loại hướng theo góc; chỉ gom hai đoạn khi
   chúng gần thẳng hàng, gần nhau theo phương vuông góc và khoảng hở dọc theo
   đường không vượt `max_collinear_gap_fraction` (mặc định 4% cạnh ngắn ảnh).
   Sau đó bộ chọn lấy đường dài nhất trong từng vùng ảnh theo trục dọc/ngang,
   rồi bổ sung các đường dài tiếp theo cho đến giới hạn ứng viên. Bước này ưu
   tiên độ dài và phân bố không gian, không tự xác định đường nào thuộc sân.
4. Ghép hai cặp đường thuộc hai họ gần ngang/dọc theo ảnh, lấy giao điểm thành
   bốn góc. Bỏ tứ giác không lồi, nằm quá xa ảnh hoặc có diện tích quá nhỏ.
5. Chiếu các đường sân chuẩn lên ảnh. Ngoài điểm tổng hợp, kiểm tra riêng cả
   hai biên dọc đánh đơn để tránh nhầm vạch biên đơn thành biên ngoài sân đôi;
   kiểm tra bốn vạch giao cầu để tránh nhận một nửa sân thành toàn sân; kiểm
   tra thêm độ phủ biên và màu bề mặt trong/gần góc.
6. Chọn hypothesis tốt nhất; chỉ chấp nhận khi đạt ngưỡng `min_confidence`.
   Nếu không đạt, không dùng homography đó để phân người.

Thời gian khởi tạo detection có thể vài chục giây trên CPU vì detector đánh giá
các tổ hợp đường ở tối đa 24 mẫu rải đều trên phần video sẽ xử lý. Pipeline
chọn một homography từ các phát hiện có góc sân đồng thuận (sai khác trung bình
không quá 3% cạnh ngắn ảnh). Ngưỡng phát hiện đơn-frame được nới tới 0.54 trong
bước tìm ứng viên; ứng viên dưới `min_confidence` chỉ được dùng nếu có ít nhất
hai mẫu đồng thuận. Với camera cố định, homography được dùng từ frame đầu tới
frame cuối, không cần phát hiện sân lại trên từng frame. Nếu các mẫu cho góc
sân mâu thuẫn, pipeline không áp dụng một homography duy nhất cho toàn video;
nếu không có mẫu nào hợp lệ, pipeline thử lại trong khi đọc video.

### Điều chỉnh theo camera

Các tỉ lệ hình học được gom vào `CourtDetectorConfig` thay vì gắn với một độ
phân giải duy nhất: kích thước top-hat, chiều dài tối thiểu của đường, ngưỡng
Hough, khoảng nối của Hough, khoảng cách vuông góc khi gom và khoảng hở dọc
đường tối đa khi gom (`max_collinear_gap_fraction`, mặc định `0.04`), độ lệch
hướng, khoảng cách cặp đường, diện tích tứ giác, độ phủ đường biên, độ phủ tối
thiểu của cả hai biên đơn và bốn vạch giao cầu (mặc định
`min_service_line_support=0.45`), dung sai màu, số ứng viên và confidence tối
thiểu. `roi` có dạng `(x1, y1, x2, y2)` chuẩn hóa trong `[0, 1]`.

Các tham số quan trọng có thể truyền ngay từ CLI:

```powershell
# Chỉ tìm court trong vùng giữa ảnh; ROI theo tỉ lệ [0,1]
python src\pose_and_court\player_pose.py --video "match.mp4" --court_roi 0.05 0.15 0.95 0.98

# Cho phép confidence thấp hơn khi camera khó, cần kiểm tra overlay thủ công
python src\pose_and_court\player_pose.py --video "match.mp4" --court_min_confidence 0.55
```

Có thể tinh chỉnh các tham số khác trong code:

```python
from src.pose_and_court.court_detector import CourtDetector, CourtDetectorConfig

config = CourtDetectorConfig(
    roi=(0.05, 0.15, 0.95, 0.98),
    min_confidence=0.65,
    min_service_line_support=0.45,
    max_collinear_gap_fraction=0.04,
    max_candidates_per_direction=12,
    max_homography_candidates=2048,
)
detector = CourtDetector(config)
```

ROI phải bao quanh cả đường biên cần tìm. Confidence thấp hơn tăng khả năng
chấp nhận court nhầm; ROI quá hẹp có thể loại đường biên thật. Cần xác nhận
`corners_cam`/overlay trên video thực tế trước khi dùng homography để thống kê
di chuyển. Nếu detector từ chối, pipeline pose tự fallback về chia nửa ảnh.

Các vị trí lấy mẫu bề mặt và một số ngưỡng nội bộ vẫn là giả định heuristic.
Vì màu sân, ánh sáng, quảng cáo và góc máy khác nhau, `CourtDetectorConfig`
không thể thay thế kiểm thử trên từng camera.

## Hạn chế và khuyến nghị

- Detector đường thẳng giả định camera tương đối cố định và court nhìn thấy đủ
  rõ. Chuyển động camera, che khuất lớn, phản sáng, quảng cáo có đường thẳng
  mạnh hoặc court bị crop có thể làm sai kết quả.
- Ngưỡng kiểm chứng các vạch giao cầu được bổ sung để ưu tiên từ chối hơn là
  ánh xạ nhầm một phần sân thành toàn sân. Trên bộ kiểm tra hồi quy 15 frame,
  detector chấp nhận 3 frame; overlay cả 3 frame này bám các biên ngoài, nhưng
  nhiều frame sân nhìn thấy vẫn bị từ chối. Đây là trade-off recall có chủ đích,
  chưa phải độ đo tổng quát cho mọi video.
- Hiệu chuẩn đồng thuận video giả định góc máy không đổi. Thử nghiệm 24 mẫu trên
  5 clip đại diện hiệu chuẩn được 3 clip; 2 clip còn lại không có đủ detection
  đạt ngưỡng. Vì vậy không thể đảm bảo nhận diện mọi video/frame chỉ bằng Hough;
  các clip còn lại cần hiệu chỉnh góc máy hoặc một detector keypoint được huấn
  luyện/kiểm chứng trên dữ liệu tương ứng.
- Điểm confidence là heuristic; không nên hiểu là xác suất. Hạ ngưỡng chỉ sau
  khi kiểm tra overlay, không chỉ dựa vào việc hàm trả `True`.
- Dùng `--court_detection off` khi court detector không phù hợp góc máy. Cách
  fallback chia đôi ảnh nhanh hơn nhưng kém chính xác nếu phối cảnh hoặc camera
  bị nghiêng.
- YOLO Pose là mô hình pretrained tổng quát; người nhỏ/xa, motion blur, che
  khuất và tư thế cầu lông có thể làm giảm chất lượng keypoint. Tỷ lệ phát hiện
  được in cuối tác vụ là thống kê đầu ra, không phải đánh giá ground-truth.
