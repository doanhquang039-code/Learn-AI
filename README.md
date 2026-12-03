# Chủ đề 04: Nhận dạng hoạt động qua cảm biến smartphone (UCI HAR)

Bài tập lớn môn Nhập môn Trí tuệ nhân tạo.
Thành viên nhóm: Đặng Quang Doanh, Cao Bá Sơn, Nguyễn Đức Minh, Lê Tuấn Nghĩa, Trần Minh Tú.

## 1. Bài toán
Phân loại 6 hoạt động (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`) từ vector 561 đặc trưng cảm biến smartphone (gia tốc kế và con quay hồi chuyển) của bộ dữ liệu UCI Human Activity Recognition Using Smartphones.

- **Đầu vào:** vector 561 đặc trưng cho mỗi cửa sổ tín hiệu (2.56 giây, 128 mẫu đọc ở tần số 50 Hz, chồng lấn 50%).
- **Đầu ra:** nhãn hoạt động dự đoán và xác suất của từng lớp.
- **Baseline:** Logistic Regression có chuẩn hóa (`StandardScaler`, `C=1.0`).
- **Mô hình so sánh:** MLP nhỏ (`StandardScaler`, `hidden_layer_sizes=(128,)`, `alpha=0.01`).
- **Chỉ số đánh giá:** Accuracy, Macro-F1, kèm F1 từng lớp và ma trận nhầm lẫn (confusion matrix).

## 2. Dữ liệu
- **Nguồn:** https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones (DOI 10.24432/C54S4K)
- **Giấy phép:** CC BY 4.0 (được dùng và chỉnh sửa, phải ghi nguồn).
- **Quy mô:** 10.299 mẫu, 30 người; chia sẵn train (7.352 mẫu, 21 người) và test (2.947 mẫu, 9 người), không trùng người.
- **Trích dẫn:** D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition using Smartphones.* ESANN, 2013.

## 3. Kết quả đánh giá mô hình (Tập test, Seed 42)

| Mô hình | Accuracy | Macro-F1 | Ghi chú |
|---|---|---|---|
| **Logistic Regression (Baseline)** | **0,9498** | **0,9500** | Chuẩn hóa StandardScaler, C=1.0 |
| **MLP (Mạng Nơ-ron)** | **0,9477** | **0,9480** | StandardScaler, 1 lớp ẩn (128,) |

- Cả hai mô hình đạt hiệu năng xấp xỉ ~95%.
- Cặp **SITTING / STANDING** là cặp bị nhầm lẫn nhiều nhất ở cả hai mô hình (do góc nghiêng và véc-tơ trọng trường ở thắt lưng của hai tư thế tĩnh gần như trùng khớp).

## 4. Cấu trúc repo

```
├── README.md
├── requirements.txt
├── har_baseline_mlp (1).py
├── web_app.py
├── index.html
├── real_12_rows.csv              # 12 mẫu kiểm thử thực tế kèm nhãn thật (~80 KB)
├── sample_data/                  # Dữ liệu mẫu kiểm thử và kịch bản lỗi
│   ├── real_12_rows.csv
│   ├── real_12_rows.xlsx           # 12 mẫu có nhãn, dùng thử upload Excel
│   ├── real_12_rows_features_only.csv
│   ├── real_12_rows_labels.txt
│   ├── uci_har_60_rows_labeled.csv  # 60 mẫu × 561 đặc trưng và nhãn
│   ├── uci_har_60_rows_labeled.xlsx # Cùng dữ liệu ở định dạng Excel
│   ├── uci_har_120_rows_labeled.{csv,xlsx}
│   ├── uci_har_300_rows_labeled.{csv,xlsx}
│   ├── uci_har_600_rows_labeled.{csv,xlsx}
│   ├── uci_har_test_samples.zip     # Gói CSV/Excel các cỡ mẫu để tải một lần
│   ├── real_20_sequence.csv         # 20 mẫu gần cân bằng, đủ 6 hoạt động; không phải chuỗi thời gian
│   ├── real_20_sequence.json
│   ├── sensor_samples/             # 6 cửa sổ gia tốc mẫu từ UCI HAR, mỗi lớp một CSV
│   │   ├── WALKING/TotalAcceleration.csv
│   │   ├── WALKING_UPSTAIRS/TotalAcceleration.csv
│   │   ├── WALKING_DOWNSTAIRS/TotalAcceleration.csv
│   │   ├── SITTING/TotalAcceleration.csv
│   │   ├── STANDING/TotalAcceleration.csv
│   │   └── LAYING/TotalAcceleration.csv
│   ├── bad_column_count.csv
│   ├── bad_contains_text.csv
│   └── bad_empty_cell.csv
├── outputs/                      # Kết quả đánh giá khoa học và mô hình
│   ├── cm_LogisticRegression.png
│   ├── cm_MLP.png
│   ├── lr_har.joblib
│   ├── mlp_har.joblib
│   ├── model_metrics.json        # Test metrics và kết quả seed được chạy thực tế
│   └── generalization_evaluation.json # GroupKFold 5 fold, tách theo người
└── tests/
    └── test_web_app.py           # Kiểm thử parser và API
```

## 5. Các tính năng nổi bật trên Web App

1. **Thử nhanh mẫu có sẵn (Quick Predict):**
   - Tích hợp 12 mẫu kiểm thử thực tế từ tập test (`real_12_rows.csv` kèm nhãn thật).
   - Chọn mẫu từ menu thả xuống, bấm 1 nút là thấy ngay kết quả dự đoán và nhãn thật.
2. **Biểu đồ xác suất 6 lớp dạng thanh ngang:**
   - Trực quan hóa xác suất từng lớp cho `WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`.
   - Giúp nhận diện rõ ràng trạng thái mô hình phân vân giữa `SITTING` và `STANDING`.
3. **So sánh khoa học Logistic Regression và MLP:**
   - Tùy chọn so sánh trực tiếp cả 2 mô hình (LR vs MLP) trên cùng một mẫu dữ liệu.
4. **Dán trực tiếp 561 số:**
   - Ô văn bản dán vector 561 đặc trưng kèm bộ kiểm tra định dạng chặt chẽ (sai số lượng cột, chứa chữ, ô trống, NaN/Inf).
   - Có sẵn các nút bấm nhanh kịch bản kiểm tra lỗi (`bad_*.csv`).
5. **Đọc trực tiếp kết quả từ `outputs/`:**
   - Tab "Kết quả mô hình" nạp trực tiếp bảng Accuracy/Macro-F1, bảng F1 từng lớp, bảng 5 seed và 2 ảnh Confusion Matrix từ `outputs/`.
6. **Tải CSV/Excel hàng loạt & Mini-Colab:**
   - Cho phép tải CSV hoặc Excel (`.xlsx`) nhiều dòng (Excel đọc trang tính đầu tiên), kèm tệp nhãn thật tùy chọn. Nếu có nhãn, web tự động tính Accuracy, Macro-F1 và vẽ Ma trận nhầm lẫn tương tác ngay trên web!
   - Có bộ file mẫu CSV/Excel 60, 120, 300 và 600 dòng; mỗi dòng có 561 đặc trưng và nhãn từ tập test UCI HAR. Có thể tải toàn bộ dưới dạng ZIP để thử so sánh LR và MLP.
   - Cảnh báo độ tin cậy thấp khi xác suất cao nhất < 60%.
   - Nút tải kết quả dự đoán thành tệp CSV đầy đủ.
7. **Kiểm tra CSV cảm biến thô:**
   - Tải tối đa 6 CSV thuộc các loại Accelerometer, AccelerometerUncalibrated, Annotation, Metadata, Orientation và TotalAcceleration để xem số dòng, tên cột và 8 dòng dữ liệu đầu tiên.
   - Đây là chức năng kiểm tra/xem trước; không dự đoán hoạt động từ dữ liệu cảm biến thô.
   - Có 6 CSV mẫu TotalAcceleration, mỗi file là một cửa sổ 128 mẫu (2,56 giây) thuộc một lớp, trích từ tập test UCI HAR; nguồn và giấy phép được ghi tại mục 2.
8. **Xem lần lượt 20 mẫu kiểm thử minh họa:**
   - Chọn hoặc phát lần lượt 20 mẫu gần cân bằng để quan sát dự đoán của hai mô hình trên đủ sáu hoạt động.
   - Thứ tự mẫu chỉ để minh họa, không đại diện chuỗi thời gian liên tục hay cảm biến trực tiếp.
9. **Đánh giá tổng quát hóa & prototype giáo dục:**
   - Chạy 5-fold GroupKFold trên tập train, giữ các subject validation tách biệt khỏi subject train; báo cáo Accuracy/Macro-F1 từng fold và trung bình ± độ lệch chuẩn.
   - Bảng đánh giá này dùng người tham gia của UCI HAR, không phải đánh giá bên ngoài trên học sinh hoặc bệnh nhân; tập test chính thức vẫn được giữ riêng.
   - Prototype thu cảm biến dùng DeviceMotion trên trình duyệt điện thoại để ghi nhãn hoạt động cùng gia tốc và tốc độ quay; người nghiên cứu xác nhận đã có đồng ý, chọn vị trí đặt máy và tải CSV trực tiếp về thiết bị. Tín hiệu chỉ giữ trong bộ nhớ trình duyệt, không tải lên server.
   - Có thể chọn nhiều CSV lượt thu để kiểm tra cục bộ schema, nhãn nhất quán, thời gian, tần số lấy mẫu, khoảng mất mẫu và độ phủ gyroscope; file được xử lý trong trình duyệt, không gửi lên server.
   - CSV thu được là dữ liệu thô, tần số lấy mẫu phụ thuộc thiết bị; chưa thể đưa thẳng vào model 561 đặc trưng UCI HAR. Cần bước chuẩn hóa/đặc trưng hóa và kiểm định riêng trước khi dùng cho dự đoán.
   - Bộ đếm nhắc nghỉ học tập là prototype tự bật/tắt trên trình duyệt, không dùng dữ liệu cảm biến và không suy đoán sức khỏe/chú ý.
10. **Trang Hạn chế & Nguồn dữ liệu:**
   - Giấy phép CC BY 4.0, trích dẫn khoa học chính thức, quy trình trích xuất đặc trưng và các giới hạn thực tế của bài toán.

## 6. Hướng dẫn chạy

### Chạy trên máy nội bộ

```bash
pip install -r requirements.txt
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```

Mở trình duyệt tại: `http://127.0.0.1:8000`
Tài liệu API Swagger tại: `http://127.0.0.1:8000/docs`

### Chạy kiểm thử tự động (Unit Tests)

```bash
python -m unittest discover -s tests -v
```

### Cập nhật báo cáo nghiên cứu

```bash
python generate_analysis.py
```

Lệnh này tạo `outputs/generalization_evaluation.json` từ 5-fold GroupKFold theo người tham gia, tính lại bảng 5 seed bằng các lần huấn luyện thực tế và chạy ablation chỉ trên validation (không dùng tập test để chọn biến thể). Toàn bộ có thể mất vài phút tùy cấu hình máy.

### Chạy trên Google Colab

```python
!git clone https://github.com/doanhquang039-code/Learn-AI.git /content/Learn-AI
%cd /content/Learn-AI
!pip install -r requirements.txt
```

```python
import subprocess
import time
import urllib.request
from google.colab.output import eval_js

server = subprocess.Popen([
    "python", "-m", "uvicorn", "web_app:app",
    "--host", "0.0.0.0", "--port", "8000"
])
time.sleep(2)
print(eval_js("google.colab.kernel.proxyPort(8000)"))
```

## Realtime WebSocket and JWT/RBAC

`ws://127.0.0.1:8000/ws/predict` accepts one already-extracted UCI HAR window
at a time (exactly 561 finite numeric features) and responds on the same socket.
The protocol emits `ready`, `prediction`, or `error`; `request_id` is echoed so
a client can match responses while sending successive windows.

```json
{"request_id":"window-1","model_type":"mlp","features":[0.0, "... 560 more numbers"]}
```

Local development stays frictionless: no token is needed unless `JWT_SECRET` is
set. For a shared deployment set `JWT_SECRET`, `API_USERNAME`, and
`API_PASSWORD`. Obtain a token from `POST /api/auth/token` and pass it as
`/ws/predict?token=<access_token>`. The streaming route accepts only
`operator` and `admin` JWT roles; `viewer` cannot send inference requests.
