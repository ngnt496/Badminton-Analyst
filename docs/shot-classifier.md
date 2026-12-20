# Nhận diện cú đánh cầu lông

## Hai luồng phân loại

Luồng khuyến nghị cho video là VideoMAE đã fine-tune sẵn trên Hugging Face.
Checkpoint có 11 nhãn, gồm các lớp mục tiêu `smash`, `clear`, `drop`, `flatdrive`,
`lift`, `netkeep` và `nettap`; module gộp chúng về sáu tag yêu cầu. Nhãn khác
như `defense`, `push`, `serve` và `Silence` được giữ là “ngoài phạm vi”, không
ép vào một trong sáu lớp.

Checkpoint là VideoMAE-base nhận một clip 16 frame. Model card báo accuracy
84,42% trên evaluation split nhưng không công bố dataset huấn luyện; con số này
không phải benchmark cho video của dự án. Trọng số khoảng 345 MB được tải vào
Hugging Face cache ở lần chạy đầu, không được copy vào repository. Video được
xử lý cục bộ; không upload video hay frame lên dịch vụ inference.

License của checkpoint là **CC-BY-NC-4.0**: chỉ dùng phi thương mại, cần ghi
nhận tác giả và tuân thủ điều khoản license. Nếu cần dùng thương mại, không dùng
checkpoint này khi chưa có quyền riêng.

MLP structured từ phiên bản trước vẫn có thể dùng nếu người gọi đã có mã vùng
sân. Nó dùng ShuttleSet và cần train riêng; pipeline video mới không gọi MLP đó.

## Ánh xạ nhãn của VideoMAE

| Nhãn module | Nhãn checkpoint |
| --- | --- |
| `smash` | smash |
| `clear` | clear |
| `drop` | drop |
| `drive` | flatdrive |
| `net shot` | netkeep, nettap |
| `lob/lift` | lift |

Nếu xác suất lớn nhất thuộc một lớp ngoài phạm vi, hoặc confidence của lớp mục
tiêu thấp hơn ngưỡng, nhãn trả về là `None`; module không “đoán ép” một trong sáu
nhãn.

## Tự động tìm thời điểm chạm cầu

Không nên phân loại một frame tùy ý: cần clip có động tác quanh cú đánh. Pipeline
đọc quỹ đạo TrackNet và pose người chơi, tìm thay đổi hướng/tốc độ cầu, rồi ưu
tiên ứng viên gần cổ tay. Mỗi ứng viên được dùng làm tâm clip 16 frame cho
VideoMAE. Thời gian xuất ra là `contact_frame / fps`.

Đây là ước lượng heuristic của frame chạm cầu, chưa được hiệu chuẩn như ground
truth. Góc chiếu, cầu bị mất detection, cổ tay bị che và nội suy quỹ đạo có thể
làm lệch hoặc bỏ sót thời điểm. Confidence của contact khác confidence phân lớp
shot; cần kiểm tra JSON/overlay trên video thực tế trước khi dùng cho thống kê.

## Chạy trực tiếp trên video

PyTorch, OpenCV, Ultralytics và Transformers được khai báo trong
`requirements.txt`. Ví dụ:

```powershell
python -m src.shot_classifier.recognize_video --video "Dataset\Professional\match1\video\1_01_00.mp4"
```

Pipeline dùng mặc định `weights/tracknetv3/ckpts/TrackNet_best.pt` và
`weights/yolov8n-pose.pt`, sau đó tự tải checkpoint VideoMAE lần đầu. Có thể
chỉnh model/weights, thiết bị, ngưỡng shot hoặc giới hạn frame bằng `--help`.
Kết quả JSON mặc định là `output/<video>_shot_events.json`, mỗi event có
`contact_frame`, `time_seconds`, `player_side`, `shot`, confidence và xác suất.
Video có bảng lịch sử cú đánh được xuất kèm ở
`output/<video>_shot_overlay.mp4`.

Nếu đã có JSON shot-events và chỉ cần dựng lại video overlay:

```powershell
python -m src.shot_classifier.visualization --video "Dataset\Professional\match1\video\1_01_00.mp4" --events-json "output\1_01_00_shot_events.json"
```

Bảng ghim ở góc trên bên phải, giữ tối đa 5 event gần nhất, gồm thời gian,
player, nhãn cú đánh và confidence. Event chưa đủ confidence hiện `UNKNOWN`
thay vì gán một tag sai.

Để chỉ thử một đoạn ngắn, thêm `--max-frames 1200`. Lần đầu cần internet để tải
model; những lần sau dùng cache cục bộ. Không cần chạy trainer để dùng luồng này.

## Dùng trong Python

API VideoMAE nhận **đúng 16 frame RGB** ở quanh candidate contact:

```python
from src.shot_classifier.pretrained_video import PretrainedVideoShotClassifier

classifier = PretrainedVideoShotClassifier()
prediction = classifier.predict_clip(rgb_frames_16, min_confidence=0.35)
```

Trong đó `rgb_frames_16` là list 16 mảng NumPy `H×W×3`. Constructor tải model và
processor từ Hugging Face ở revision đã pin. `transformers` được cài cùng project
dependencies.

## Luồng MLP có cấu trúc (tùy chọn)

Luồng này chỉ nhận thông tin của một stroke đã được xác định, không nhận video,
chuỗi frame hay contact time. Nó cần:

- `player_area`, `opponent_area` và `landing_area` là mã vùng 1–16 theo cùng quy
  ước vùng của dữ liệu ShuttleSet/BLSR. `landing_height` dùng 1 hoặc 2; `backhand`
  và `aroundhead` dùng 0 hoặc 1. Trường không có sẵn có thể để `None`.

Muốn dùng luồng MLP thì vẫn cần tải ShuttleSet và train:

```powershell
python -m src.shot_classifier.train --dataset-root "D:\datasets\ShuttleSet\set" --output "weights\shot_classifier.pt"
```

```python
from src.shot_classifier import ShotClassifier, ShotFeatures

classifier = ShotClassifier("weights/shot_classifier.pt")
prediction = classifier.predict(
    ShotFeatures(
        player_area=8,
        opponent_area=9,
        landing_area=3,
        landing_height=1,
        backhand=False,
        aroundhead=True,
    ),
    min_confidence=0.45,
)
print(prediction.label, prediction.confidence, prediction.probabilities)
```

Luồng này giữ lại để thử nghiệm đặc trưng structured; không cần thiết khi dùng
pipeline VideoMAE trực tiếp trên video.

## Phạm vi và giới hạn

Checkpoint hiện có không phát hiện bounding box của người đánh và không xuất
contact frame; pipeline dùng TrackNet + pose để sinh candidate, rồi phân lớp
clip. Candidate này là suy luận từ quỹ đạo, không phải annotation ground-truth.
VideoMAE không nhận các mã vùng hoặc feature của MLP.

## Nguồn tham khảo

1. [VideoMAE badminton strokes fine-tuned model](https://huggingface.co/yexter/videomae-base-Badminton_strokes-finetuned-stroke-classification):
   config liệt kê 11 nhãn; model card công bố evaluation accuracy 0.8442 nhưng
   không nêu dataset huấn luyện. License CC-BY-NC-4.0.
2. Tong et al., “VideoMAE: Masked Autoencoders are Data-Efficient Learners for
   Self-Supervised Video Pre-Training,” 2022.
   [Bài báo](https://arxiv.org/abs/2203.12602).
3. Wang et al., “ShuttleSet: A Human-Annotated Stroke-Level Singles Dataset for
   Badminton Tactical Analysis,” KDD 2023.
   [Bài báo](https://arxiv.org/abs/2306.04948),
   [dataset và định nghĩa trường](https://github.com/wywyWang/CoachAI-Projects/tree/main/ShuttleSet).
4. Nokihara et al., “Future Prediction of Shuttlecock Trajectory in Badminton
   Using Player’s Information,” *Journal of Imaging*, 2023.
   [DOI: 10.3390/jimaging9050099](https://doi.org/10.3390/jimaging9050099).
5. Yamaoka & Aoki, “Towards Action Recognition for Shot Classification in
   Badminton Video using Skeleton-based Features,” ITE Technical Report
   ME2018-113, 2018. [Thông tin bài báo](https://www.ite.or.jp/ken/paper/20181218ZAhM/eng/).
