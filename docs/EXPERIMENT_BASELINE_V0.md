# Thực nghiệm baseline v0

Ngày chạy: 10/12/2026. Đây là kết quả sơ bộ trên 20 nhãn tạm thời, không phải tuyên bố độ chính xác sản phẩm.

## Dữ liệu

- Nguồn: VieSign-SI447, giữ nguyên split signer-independent.
- 245 video: 112 train, 74 validation, 59 test.
- 20 nhãn giao tiếp/đời sống trong `backend/ml/configs/selected_labels_v0.json`.
- 50 signer trong benchmark đầy đủ; signer giữa ba split không giao nhau.
- Tập 20 nhãn vẫn rất thưa: một số lớp chỉ có 2 mẫu train.

## Tiền xử lý

- MediaPipe Holistic trên CPU, lấy 48 frame cách đều mỗi video.
- 9 điểm pose thân trên, 21 điểm mỗi bàn tay và ba mask phát hiện.
- Vector mỗi frame: 165 chiều; chuẩn hóa theo tâm và khoảng cách hai vai.
- Không dùng khuôn mặt trong baseline này.
- 245/245 video giải mã thành công.
- Tỷ lệ frame phát hiện ít nhất một tay trung bình 54,55%, trung vị 50%.
- 33 video có tỷ lệ phát hiện tay dưới 25%; 118 video dưới 50%.

## Mô hình baseline

Logistic Regression dùng mean/std/min/max theo thời gian của cùng chuỗi keypoint. `class_weight=balanced`; không dùng dữ liệu test để chỉnh tham số.

| Split | Accuracy | Macro F1 | Top-3 accuracy |
|---|---:|---:|---:|
| Train | 1,0000 | 1,0000 | 1,0000 |
| Validation | 0,5135 | 0,4763 | 0,7297 |
| Test signer-unseen | 0,4068 | 0,3853 | 0,5593 |

Train đạt 100% trong khi test thấp cho thấy overfit mạnh. Không được trình bày 100% train như hiệu năng nhận diện thực tế. Cần thu bổ sung dữ liệu theo signer, cải thiện phát hiện tay và so sánh LSTM trên cùng split.

## Artifact

- Features: `backend/data/processed/viesign_si447_v0/features_v1.npz`
- Chất lượng: `features_v1.quality.json`
- Baseline: `backend/models/artifacts/baseline_v0/baseline.joblib`
- Metrics đầy đủ: `backend/models/artifacts/baseline_v0/metrics.json`

## So sánh LSTM v0

LSTM hai chiều 64 hidden units được huấn luyện trên đúng feature và split nêu trên. Chỉ validation macro-F1 được dùng để chọn checkpoint; test không tham gia chọn epoch. Checkpoint tốt nhất ở epoch 33.

| Mô hình | Val accuracy | Val macro F1 | Test accuracy | Test macro F1 | Test top-3 |
|---|---:|---:|---:|---:|---:|
| Baseline thống kê + Logistic Regression | 0,5135 | 0,4763 | 0,4068 | 0,3853 | 0,5593 |
| BiLSTM v0 | 0,2432 | 0,2060 | 0,0847 | 0,0654 | 0,2712 |

Cả hai mô hình đều đạt 100% trên train, nhưng LSTM suy giảm mạnh trên signer chưa từng thấy. Với chỉ 2–14 video train mỗi lớp, mô hình chuỗi có quá nhiều tham số so với dữ liệu. Baseline là đối chứng tốt hơn trong thí nghiệm này, nhưng accuracy test 40,68% vẫn chưa đủ để kích hoạt nhận diện trên website.

Quyết định: giữ cả hai artifact để tái lập, không đánh dấu model nào là `current`. Ưu tiên thu thêm signer/thiết bị và dữ liệu ngoài từ vựng trước khi tuning tiếp.

