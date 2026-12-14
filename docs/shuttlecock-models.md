# TrackNet: nhận diện và theo dõi cầu lông

Tài liệu mô tả hai checkpoint nhận diện cầu đang có trong dự án, cách tiền xử
lý, kiến trúc, tensor vào/ra và quy trình chạy dự đoán. Đây là các mạng dự đoán
heatmap theo từng frame, không phải detector COCO tổng quát.

## Mô hình khuyến nghị

| Backend | Checkpoint | Cửa sổ thời gian | Số liệu được báo cáo | Công dụng |
|---|---|---:|---|---|
| `tracknetv3` | `weights/tracknetv3/ckpts/TrackNet_best.pt` | 8 frame + ảnh nền | F1 98,56%; 25,11 FPS | Checkpoint pretrained được khuyến nghị |
| `attention` | `weights/tracknetv3_attention/model_best.pt` | 3 frame | Accuracy 90,53% | Mốc so sánh kiến trúc; chậm hơn trong đo tại máy này |

Hai bộ số liệu đến từ repository và cách đánh giá khác nhau, không phải phép
so sánh trực tiếp. FPS 25,11 là số upstream công bố; không phải cam kết tốc độ
trên phần cứng của dự án.

## TrackNetV3

Checkpoint chính dựa trên bản MIT của
[TrackNetV3 chính thức](https://github.com/qaz812345/TrackNetV3). Mã mạng trong
dự án ở [tracknet_v3.py](../src/shuttlecock_tracker/tracknet_v3.py), còn giải
mã checkpoint và tiền xử lý nằm ở
[predict.py](../src/shuttlecock_tracker/predict.py).

### Tensor đầu vào và đầu ra

Checkpoint chính có `seq_len=8`, `bg_mode=concat`:

1. Tám frame liên tiếp được giải mã ở BGR, đổi sang RGB, resize về `512 x 288`
   (rộng x cao).
2. Ảnh nền RGB được ước lượng bằng median theo thời gian từ tối đa 64 frame lấy
   mẫu trên toàn video. Mỗi frame mẫu cũng được resize về cùng kích thước.
3. Các ảnh được chuyển sang CHW, nối kênh và chuẩn hóa về `[0, 1]`. Ảnh nền
   được nối trước tám frame:

   - Input: `(B, 27, 288, 512)` — 3 kênh nền + 8 x 3 kênh frame.
   - Output: `(B, 8, 288, 512)` — một heatmap xác suất cho mỗi frame.

Nền median biểu diễn các vùng tĩnh và giúp mạng phân biệt cầu đang bay với sân,
khán đài và các thành phần ít di chuyển. Chế độ background được đọc từ metadata
checkpoint; predictor cũng hỗ trợ `subtract` và `subtract_concat`, nhưng chỉ
khi cấu hình checkpoint tương ứng được hỗ trợ.

### Kiến trúc mạng

TrackNet là encoder-decoder dạng U-Net:

| Tầng | Đầu ra kênh | Phép xử lý |
|---|---:|---|
| Encoder 1 | 64 | 2 khối Conv2D + BatchNorm + ReLU |
| Encoder 2 | 128 | MaxPool 2x, 2 khối Conv |
| Encoder 3 | 256 | MaxPool 2x, 3 khối Conv |
| Bottleneck | 512 | MaxPool 2x, 3 khối Conv |
| Decoder 1 | 256 | Phóng to nearest-neighbor, nối skip 256, 3 khối Conv |
| Decoder 2 | 128 | Phóng to, nối skip 128, 2 khối Conv |
| Decoder 3 | 64 | Phóng to, nối skip 64, 2 khối Conv |
| Predictor | 8 | Conv 1x1 và sigmoid |

Mỗi khối Conv gồm convolution 3x3, BatchNorm và ReLU. Ba lần max-pooling lần
lượt giảm độ phân giải không gian; skip connection đưa đặc trưng chi tiết trở
lại decoder. Kết quả sigmoid có cùng chiều cao/rộng với ảnh vào.

### Từ heatmap sang tọa độ cầu

Với mỗi frame, predictor lấy giá trị cực đại của heatmap làm confidence. Nếu
confidence đạt ngưỡng, vị trí cực đại `(x, y)` được đổi về kích thước video gốc
và vẽ lên ảnh. Nếu không đạt ngưỡng, frame được ghi là không thấy cầu và tọa
độ `X`, `Y` được ghi bằng 0 trong CSV. Phần đuôi video có ít hơn tám frame được
bù bằng cách lặp frame cuối để chạy đủ cửa sổ; chỉ các frame thật mới được
xuất.

Mã dự án không nạp InpaintNet. InpaintNet của upstream là một mạng 1D riêng để
sửa các đoạn quỹ đạo bị mất; vì vậy đường chạy mặc định không nội suy các lần
không phát hiện được cầu.

## TrackNet attention (tùy chọn)

Checkpoint thứ hai dựa trên fork MIT
[alenzenx/TrackNetV3](https://github.com/alenzenx/TrackNetV3):

- Đầu vào: ba frame BGR `512 x 288`, nối thành `(B, 9, 288, 512)`, chuẩn hóa
  về `[0, 1]`.
- Đầu ra: `(B, 3, 288, 512)`, ba heatmap.
- Encoder có 64, 128, 256 kênh và bottleneck 512 kênh. Các khối encoder gồm
  ba nhánh convolution 1x1, 3x3, 5x5, sau đó hợp nhất đặc trưng.
- Decoder dùng skip connection. Các khối attention trong `forward` áp dụng
  channel attention; lớp spatial-attention có định nghĩa trong mã nhưng không
  được gọi trong `CBAM.forward`.

Repository báo accuracy 90,53% trên bộ đánh giá riêng và không công bố FPS có
thể so sánh trực tiếp. Dù dùng cửa sổ ngắn hơn, mô hình này chạy chậm hơn trong
đo thử tại dự án do các nhánh convolution song song và attention.

## Đo tốc độ và độ chính xác tại máy dự án

Máy thử: Intel Core i5-1334U, Iris Xe tích hợp. Throughput chỉ tính phần mô
hình, batch size 1, độ phân giải gốc:

| Mô hình / runtime | Tốc độ mô hình |
|---|---:|
| TrackNetV3 / PyTorch CPU | 4,08 frame/s |
| TrackNetV3 / OpenVINO CPU | 5,29 frame/s |
| TrackNetV3 / OpenVINO Intel GPU | 0,31 frame/s |
| Attention TrackNet / PyTorch CPU | 0,83 frame/s |
| Attention TrackNet / OpenVINO CPU | 1,32 frame/s |

Đây là phép đo cục bộ đơn giản, không phải benchmark chuẩn hóa. TrackNetV3 chạy
16 frame end-to-end ở `512 x 288` đạt 5,19 FPS sau khi cache chuyển đổi
OpenVINO. Lần đầu còn phải chuyển model sang IR. GPU chậm hơn CPU trên máy này;
`--engine auto` ưu tiên OpenVINO CPU. Ở `256 x 144`, chạy fast-mode 64 frame
đạt 13,03 FPS end-to-end sau khi cache. Không cấu hình nào trong các phép đo
này đạt real-time 30 FPS.

Đo trên `Dataset/Test/match1/video/1_05_02.mp4` (517 frame), so với nhãn CSV:

| Kích thước vào | Ngưỡng | Precision | Recall | F1 | Thời gian xử lý thử* |
|---|---:|---:|---:|---:|---:|
| 512 x 288 | 0,50 | 99,57% | 95,09% | 97,28% | không ghi nhận |
| 384 x 216 | 0,50 | 98,29% | 94,07% | 96,13% | 78 giây |
| 256 x 144 | 0,15 | 97,46% | 94,27% | 95,84% | 38 giây |

Ở kích thước `512 x 288`, nhãn thấy cầu ở 489 frame; mô hình bỏ sót 24 frame
và có 2 false positive. Sai số vị trí trung bình trên 465 frame phát hiện đúng
là 2,36 pixel; tất cả nằm trong 25 pixel. Các phép thử giảm kích thước tính cả
chuyển model, ước lượng nền, giải mã và inference, nhưng không tính ghi video.
Đây là kết quả một clip, không đảm bảo tổng quát. Thời gian chạy toàn clip ở
512 bị ảnh hưởng bởi đồng hồ hệ thống thay đổi.

64 frame đầu là đoạn khó hơn do cầu nhỏ và xa: recall lần lượt 74,6%, 61,9% và
58,7% ở các độ phân giải 512, 384 và 256. Ưu tiên `512` khi cầu nhỏ/xa hoặc
recall quan trọng hơn tốc độ; hạ kích thước làm giảm chi tiết.

## Chạy dự đoán

```powershell
python -m pip install -r requirements.txt
python src\shuttlecock_tracker\predict.py --video "path\to\match.mp4" --backend tracknetv3
```

Mặc định predictor dùng độ phân giải `512 x 288`, nền median tối đa 64 mẫu,
batch 1 với OpenVINO CPU nếu cài được; video được xử lý theo luồng. Kết quả nằm
trong `output/`: `<ten_video>_tracked.mp4` và `<ten_video>_ball_predict.csv`.
CSV có các cột `Frame`, `Visibility`, `X`, `Y`; `Frame` bắt đầu từ 0.

Tùy chọn thường dùng:

```powershell
# Ưu tiên tốc độ, đánh đổi khả năng bắt cầu nhỏ/xa
python src\shuttlecock_tracker\predict.py --video "path\to\match.mp4" --resolution 256

# Độ phân giải trung gian hoặc chỉ chạy 300 frame đầu
python src\shuttlecock_tracker\predict.py --video "path\to\match.mp4" --resolution 384 --max_frames 300

# Chạy model thay thế hoặc ép PyTorch
python src\shuttlecock_tracker\predict.py --video "path\to\match.mp4" --backend attention
python src\shuttlecock_tracker\predict.py --video "path\to\match.mp4" --engine torch
```

Ngưỡng mặc định TrackNetV3 là `0.15` ở resolution 256 và `0.5` ở các mức cao
hơn; Attention TrackNet dùng `0.5`. Có thể ghi đè bằng `--threshold`. Có thể
chọn `--device GPU` để thử OpenVINO GPU, nhưng GPU chậm hơn trong benchmark
cục bộ. OpenVINO hiện dùng batch tĩnh 1.

## Checkpoint và giấy phép

- Checkpoint TrackNetV3 chính thức: [Google Drive](https://drive.google.com/file/d/1CfzE87a0f6LhBp0kniSl1-89zaLCZ8cA/view).
- Checkpoint Attention TrackNet: [Google Drive](https://drive.google.com/file/d/1NDe_Wsl6n9l8qLBywjzCnBHcWAQ_Bqq5/view).
- Hai repository upstream công bố giấy phép MIT. Hãy xem thông tin giấy phép
  và điều kiện phân phối checkpoint tại repository nguồn trước khi tái phân phối.
- Hai checkpoint được huấn luyện ngoài dự án cho đầu vào `512 x 288`. Predictor
  có thể resize xuống 256 hoặc 384; thứ tự màu khác nhau giữa hai backend, vì
  vậy không trộn lẫn pipeline tiền xử lý.
- Cần kiểm định trên các trận đấu độc lập trước khi xem metric công bố là kết
  quả kỳ vọng của dữ liệu riêng.
