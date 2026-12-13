# VSL Connect

Website hỗ trợ giao tiếp hai chiều giữa người khiếm thính và người nghe, tập trung vào nhận diện **ký hiệu tiếng Việt đơn lẻ**. Đây là nền tảng đồ án 11 tuần gồm React/TypeScript, FastAPI, SQLite và khung tích hợp mô hình PyTorch.

> Trạng thái hiện tại: nền tảng web và API đã chạy được. Endpoint AI chủ động trả `model_unavailable` cho đến khi có artifact mô hình thật; dự án không sinh kết quả nhận diện giả.

## Phạm vi MVP

- Ký hiệu → quay một clip ngắn → gửi backend → nhận một nhãn hoặc trạng thái từ chối/chưa sẵn sàng.
- Giọng nói → phụ đề tiếng Việt bằng Web Speech API khi trình duyệt hỗ trợ; luôn có ô nhập tay dự phòng.
- Hội thoại hai chiều trên cùng thiết bị, chỉ lưu khi người dùng bật lựa chọn.
- Từ điển, câu nhanh, lịch sử cá nhân, góp ý có đồng ý riêng cho video.
- Đăng ký/đăng nhập, phân quyền người dùng/quản trị và API quản trị nền tảng.
- Công cụ kiểm kê dataset, pipeline huấn luyện/evaluation được triển khai ở giai đoạn 2.

Thiết kế chi tiết, màn hình, API, database và kế hoạch 11 tuần nằm trong [docs/PROJECT_PLAN.md](docs/PROJECT_PLAN.md). Kết quả kiểm tra nguồn dữ liệu nằm trong [docs/DATASET_AUDIT.md](docs/DATASET_AUDIT.md).

## Chạy nhanh trên Windows

Yêu cầu khuyến nghị: Python 3.11, Node.js 20.19+ (LTS). Mã nguồn đã build smoke-test được trên Node 18.20, nhưng Node 18 đã hết vòng đời bảo mật nên không nên dùng để triển khai.

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item ..\.env.example .env
notepad .env
python scripts\seed.py
python -m uvicorn app.main:app --reload --port 8000
```

Trong `.env`, đặt `SECRET_KEY` ngẫu nhiên và điền `ADMIN_EMAIL`, `ADMIN_PASSWORD` trước khi chạy `seed.py`. Mở tài liệu API tại <http://localhost:8000/docs>.

### 2. Frontend

Mở terminal khác:

```powershell
cd frontend
npm install
Copy-Item ..\.env.example .env
npm run dev
```

Mở <http://localhost:5173>. Camera và micro chỉ hoạt động trong secure context (`localhost` hoặc HTTPS).

## Kiểm tra

```powershell
cd backend
python -m pytest

cd ..\frontend
npm run lint
npm run build
```

## Dữ liệu của bản clone

`seed.py` tạo tài khoản quản trị và 6 câu nhanh cho cơ sở dữ liệu mới. Dataset, video và cơ sở dữ liệu cục bộ trong `backend/data/` cùng trọng số trong `backend/models/artifacts/` được lưu riêng. Để tạo lại 100 mục PTIT với video mẫu, chuẩn bị dữ liệu PTIT rồi chạy `python -m scripts.seed_ptit_dictionary` từ `backend`. Luyện tập qua camera cần thêm artifact PTIT trong `backend/models/artifacts/ptit_full/`.

## Pipeline dữ liệu và baseline

Sau khi giải nén VieSign-10K:

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ml.txt

python -m ml.inventory_dataset `
  --dataset-root data\raw\viesign10k\extracted\VieSign10K `
  --output-dir data\processed\viesign_si447_v0

python -m ml.extract_features `
  --manifest data\processed\viesign_si447_v0\selected_manifest.csv `
  --output data\processed\viesign_si447_v0\features_v1.npz

python -m ml.train_baseline `
  --features data\processed\viesign_si447_v0\features_v1.npz `
  --output-dir models\artifacts\baseline_v0

python -m pip install -r requirements-lstm.txt
python -m ml.train_lstm `
  --features data\processed\viesign_si447_v0\features_v1.npz `
  --output-dir models\artifacts\lstm_v0
```

Kết quả thực nghiệm sơ bộ được ghi tại [docs/EXPERIMENT_BASELINE_V0.md](docs/EXPERIMENT_BASELINE_V0.md).

### Benchmark đầy đủ theo split VieSign

Từ thư mục backend, dùng bản ZIP đã xác minh và thư mục giải nén để tái lập hai benchmark:

```powershell
python -m ml.prepare_viesign --dataset-root data/raw/viesign10k/extracted/VieSign10K --archive data/raw/viesign10k/VieSign10K.zip --output data/processed/viesign_full
python -m ml.extract_motion --manifest data/processed/viesign_full/viesign1182.csv --output data/processed/viesign_full --workers 4
python -m ml.train_viesign --data data/processed/viesign_full --output models/artifacts/viesign_full_motion
```

Pipeline trích đặc trưng luồng quang học theo lô từ tất cả 7.664 clip có nhãn trong bản ZIP. Có thể chạy lại lệnh trích nếu bị gián đoạn. Hai mô hình Ridge được huấn luyện riêng. SI447 dùng cột `split_signer_independent` trong manifest đầy đủ và dùng validation để chọn hệ số điều chuẩn. VieSign-1182 giữ split gốc và báo thêm kết quả trên các clip test không trùng byte với tập khác. Split gốc của 1182 cho phép trùng người biểu diễn. Báo cáo chứa Top-1/5/10, macro-F1 và ma trận nhầm lẫn; mô hình và bảng ánh xạ nhãn nằm cùng thư mục báo cáo. 2.889 video thô trong ZIP thiếu dòng dữ liệu nhãn đi kèm.

Kết quả chạy trên CPU với 7.664/7.664 clip giải mã thành công:

| Benchmark | Train / val / test | Test Top-1 | Test Top-5 | Test Top-10 | Test macro-F1 |
|---|---:|---:|---:|---:|---:|
| SI447 | 2.344 / 1.021 / 887 | 6,99% | 15,11% | 22,44% | 2,80% |
| VieSign-1182 gốc | 4.154 / 1.755 / 1.755 | 34,13% | 46,72% | 51,11% | 26,13% |

VieSign-1182 có 317 nhóm tệp trùng byte giữa các tập. Top-1 còn 31,54% khi loại 211 clip test trong các nhóm này. SI447 tách người biểu diễn và có độ chính xác thấp trên test. Đây là số đo đối chứng luồng quang học chạy ngoại tuyến, với cấu hình khác các thí nghiệm MediaPipe 20 nhãn.

Để chạy MediaPipe + BiLSTM trên đủ 447 nhãn, chuẩn bị manifest như trên, cài hai bộ dependency ML và LSTM, rồi chạy từ thư mục backend:

```powershell
.\scripts\run_si447_lstm.ps1
```

Mỗi clip được lấy 16 khung hình, giới hạn cạnh dài 384 px. Mạng học từ tọa độ thân trên, hai tay và hình dạng các ngón tay theo lòng bàn tay. Tiến trình lưu đặc trưng thành từng lô để có thể tiếp tục. Checkpoint được chọn bằng macro-F1 trên validation. Báo cáo tại `models/artifacts/si447_lstm_v1/metrics.json` chứa Top-1/5/10, macro-F1, điểm theo số mẫu train và ma trận nhầm lẫn.

Lượt chạy seed 42 xử lý đủ 4.252 clip và chọn checkpoint epoch 29. Validation đạt Top-1 32,91% và macro-F1 24,17%. Trên 887 clip test, Top-1 đạt 25,48%, Top-5 42,73%, Top-10 51,52% và macro-F1 19,22%. Các lớp có 1–2 clip train đạt Top-1 8,29%. MediaPipe phát hiện ít nhất một tay ở trung bình 55,92% khung mẫu, với 18 clip không bắt được tay ở khung mẫu nào.

### Thử chuyển trọng số SignBERT+ trên cùng split

Thí nghiệm dùng encoder thời gian từ checkpoint khôi phục bàn tay HANDS17 của [bản tái hiện SignBERT+](https://github.com/joshuasv/signbert_unofficial). Bộ trích đồ thị và bộ giải mã bàn tay của checkpoint không tham gia. Cả hai điều kiện học bộ chuyển đặc trưng MediaPipe và đầu phân loại 447 nhãn. Một điều kiện nạp trọng số encoder HANDS17, điều kiện còn lại khởi tạo encoder ngẫu nhiên. Hai điều kiện dùng cùng seed 42 và chỉ dùng validation macro-F1 để chọn checkpoint.

Tải [checkpoint HANDS17 tại commit cố định](https://github.com/joshuasv/signbert_unofficial/blob/8850e43b67ad42d66c9cbb7f194b8776b788a3f6/checkpoints/HANDS17/ckpts/epoch=epoch=4806-step=step=28842-val_PCK_20=0.9101.ckpt) vào `backend/data/processed/viesign_full/source_weights/hands17_signbert_unofficial.ckpt`. Script kiểm tra SHA-256 của checkpoint và đối chiếu mã băm manifest với kết quả của BiLSTM. Chạy từ thư mục backend:

```powershell
python -m ml.train_si447_signbert_transfer `
  --features data/processed/viesign_full/si447_landmarks.npz `
  --source data/processed/viesign_full/source_weights/hands17_signbert_unofficial.ckpt `
  --baseline models/artifacts/si447_lstm_v1/metrics.json `
  --output models/artifacts/si447_signbert_hands17
```

Kết quả test với cùng 887 clip:

| Mô hình | Epoch chọn qua validation | Top-1 | Top-5 | Top-10 | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| MediaPipe + BiLSTM | 29 | 25,48% | 42,73% | 51,52% | 19,22% |
| Transformer chuyển trọng số HANDS17 | 33 | 28,75% | 46,79% | 57,72% | 21,17% |
| Cùng Transformer, encoder ngẫu nhiên | 45 | 29,99% | 50,39% | 58,51% | 21,43% |

Chuyển encoder HANDS17 tăng 3,27 điểm phần trăm Top-1 so với BiLSTM, nhưng thấp hơn đối chứng Transformer 1,24 điểm phần trăm ở seed 42. Đây là phép thử chuyển một phần trọng số từ HANDS17, chưa đánh giá được checkpoint SignBERT+ hoàn chỉnh của nhóm tác giả. Hai checkpoint và kết quả chi tiết nằm ở `backend/models/artifacts/si447_signbert_hands17/`.

### Tiền huấn luyện Transformer với các nhãn VieSign bổ sung

Lệnh sau kiểm kê thêm 1.890 clip VieSign từ người đã thuộc SI447 train, trích MediaPipe theo lô, tiền huấn luyện 24 epoch cố định trên 4.234 clip của 963 nhãn rồi fine-tune trên 2.344 clip train SI447. Checkpoint cuối được chọn bằng macro-F1 validation và so sánh với Transformer khởi tạo ngẫu nhiên trên đúng 887 clip test.

```powershell
.\scripts\run_si447_aux_transfer.ps1
```

Chạy từ thư mục backend sau khi có đặc trưng SI447 và báo cáo Transformer ở trên. Audit lưu mã băm của hai manifest và kiểm tra video trùng tệp với validation/test. Artifact và báo cáo được lưu trong `models/artifacts/si447_aux_transformer_v1/`.

Lượt chạy seed 42 giải mã đủ 1.890 clip bổ sung. Checkpoint fine-tune được chọn ở epoch 16 theo macro-F1 validation. Trên cùng 887 clip test, Top-1 đạt 29,20% (259/887), Top-5 đạt 51,30%, Top-10 đạt 61,33% và macro-F1 đạt 21,27%. So với Transformer khởi tạo ngẫu nhiên, Top-1 giảm 0,79 điểm phần trăm, Top-5 tăng 0,90 và Top-10 tăng 2,82 điểm. Nhóm nhãn có 1–2 clip train đạt 13/193 dự đoán đúng, so với 10/193 ở mốc.

### Tổ hợp hai Transformer

Từ thư mục backend, chạy `python -m ml.evaluate_si447_ensemble`. Lệnh nạp hai checkpoint và chọn trọng số theo Top-1 trên 1.021 clip validation, với 21 tỷ lệ từ 0% đến 100% cho mô hình tiền huấn luyện. Khi đồng điểm, dùng macro-F1 rồi ưu tiên trọng số mô hình mốc cao hơn. Tỷ lệ **60% Transformer mốc và 40% Transformer tiền huấn luyện** đạt 38,98% trên validation và **31,68% Top-1** trên cùng 887 clip test, tăng 1,69 điểm phần trăm từ mốc 29,99%. Báo cáo và ma trận nhầm lẫn nằm ở `models/artifacts/si447_transformer_ensemble/metrics.json`.

Lệnh `python -m ml.evaluate_si447_three_model_ensemble` thử thêm BiLSTM. Trong 231 bộ trọng số cách nhau 5 điểm phần trăm, validation chọn tỷ lệ **45% Transformer mốc, 45% Transformer tiền huấn luyện và 10% BiLSTM**. Top-1 validation tăng từ 38,98% lên 39,28%, còn Top-1 trên 887 clip test giảm từ 31,68% xuống 31,12% (281 xuống 276 clip đúng). Báo cáo nằm ở `models/artifacts/si447_three_model_ensemble/metrics.json`.

Lệnh `python -m ml.evaluate_si447_ensemble --refine` thử 201 tỷ lệ quanh 60/40, với 50–70% cho Transformer mốc và bước 0,1 điểm phần trăm. Validation chọn **59,7% / 40,3%**, đạt 39,08% so với 38,98% của 60/40. Cả hai tỷ lệ đều đạt **31,68% Top-1 (281/887)** trên test. Báo cáo nằm ở `models/artifacts/si447_transformer_ensemble_refined/metrics.json`.

Từ thư mục backend, chạy `.\scripts\run_si447_aux_transfer.ps1 -Frames 32` để trích lại đặc trưng MediaPipe từ video, huấn luyện lại cả hai Transformer với 32 khung và thử 101 tỷ lệ trộn trên 1.021 clip validation. Clip ngắn hơn 32 khung được nội suy sau khi trích các khung có sẵn. Cả hai mô hình dùng split SI447 gốc. Lệnh lưu đặc trưng và checkpoint riêng cho 32 khung, sau đó so sánh Top-1, Top-5, Top-10 và macro-F1 trên 887 clip test với tổ hợp 16 khung. Báo cáo nằm ở `models/artifacts/si447_transformers_32_frames/metrics.json`.

Validation chọn 56% Transformer mốc và 44% Transformer tiền huấn luyện, đạt 42,41% Top-1. Trên cùng 887 clip test, tổ hợp 32 khung đạt **32,92% Top-1 (292/887)**, 55,02% Top-5 và 24,28% macro-F1. Tổ hợp 16 khung đạt 31,68% Top-1 (281/887), 52,20% Top-5 và 23,16% macro-F1. Trên 193 clip thuộc nhóm nhãn chỉ có 1–2 mẫu train, cả hai tổ hợp đều đúng 12 clip.

## Thu thêm dữ liệu bằng camera

Chạy backend và frontend như trên, đăng nhập tài khoản quản trị rồi mở [Thu dữ liệu](http://localhost:5173/collection). Hướng dẫn chia người, quay 20–30 clip mỗi nhãn, thu mẫu âm và xuất manifest nằm trong [docs/CAMERA_COLLECTION.md](docs/CAMERA_COLLECTION.md).

## Nguyên tắc dữ liệu và quyền riêng tư

- Clip nhận diện được lưu vào thư mục tạm và xóa sau khi xử lý; không lưu video thô mặc định.
- Video góp ý chỉ được nhận khi người dùng đánh dấu đồng ý riêng.
- Mẫu góp ý không tự động đi vào tập huấn luyện; quản trị viên phải duyệt.
- Tập train/validation/test phải chia theo người biểu diễn/phiên thu và không để video gốc rò rỉ giữa các tập.
- Mọi số liệu đánh giá phải do script sinh từ artifact và dataset cụ thể, không điền thủ công.

