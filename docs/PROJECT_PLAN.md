# Thiết kế và kế hoạch đồ án

## 1. Phạm vi tối thiểu trong 11 tuần

MVP nhận diện 20 ký hiệu đơn lẻ có giá trị giao tiếp cao. Chỉ tăng lên tối đa 30 nhãn khi sau bước kiểm kê mỗi nhãn có đủ mẫu, đủ người biểu diễn và có ý nghĩa rõ ràng. Bản đầu dùng thao tác bấm bắt đầu/kết thúc một ký hiệu, không tuyên bố dịch câu liên tục.

Điều kiện chốt 20 nhãn:

- Có tối thiểu 5 người biểu diễn; mục tiêu ít nhất 40 clip/nhãn sau khi lọc, đồng thời báo cáo chính xác phân bố thật.
- Có thể tách người biểu diễn hoặc phiên thu giữa train/validation/test.
- Nhãn không mơ hồ, có mô tả và video mẫu được phép sử dụng.
- Có thêm dữ liệu `no_sign` và `out_of_vocabulary` để hiệu chỉnh từ chối.

Ngoài phạm vi: dịch ký hiệu liên tục thành câu tự nhiên, sinh video ký hiệu, ứng dụng mobile native, huấn luyện trực tiếp từ trang admin và mô hình ngôn ngữ tự đoán nội dung.

## 2. Kiến trúc

```text
Trình duyệt React
  ├─ MediaRecorder (clip ký hiệu) ─HTTP multipart─┐
  ├─ Web Speech API / nhập tay                  │
  └─ giao diện hội thoại, lịch sử, quản trị     ▼
                                             FastAPI
                              ┌──────────────────┼──────────────────┐
                              ▼                  ▼                  ▼
                        SQLite/SQLAlchemy   Prediction service  File tạm
                        người dùng, lượt    MediaPipe + model   xóa sau xử lý
                        thoại, metadata     baseline/LSTM
```

- React + TypeScript: camera/micro, accessibility, hội thoại responsive.
- FastAPI: xác thực, phân quyền, validation upload, API nghiệp vụ và tích hợp inference.
- SQLite: đủ cho demo một máy; schema không phụ thuộc SQLite để có thể chuyển PostgreSQL.
- MediaPipe: trích đặc trưng hai tay + pose; chỉ thêm mặt khi ablation cho thấy cần.
- PyTorch: baseline MLP/temporal pooling và LSTM dùng cùng split để so sánh.
- HTTP theo clip: đơn giản và đo độ trễ rõ; chỉ thêm WebSocket nếu chuyển sang streaming.

## 3. Màn hình và luồng

| Màn hình | Mục đích | Luồng chính |
|---|---|---|
| Trang chủ | Giới thiệu ngắn, vào giao tiếp nhanh | Chọn “Bắt đầu giao tiếp” |
| Giao tiếp | Hai tab Ký hiệu / Giọng nói, timeline chung | quay clip → dự đoán → sửa/xác nhận → đọc; hoặc nói/nhập → phụ đề |
| Câu nhanh | Phát/hiện câu thường dùng | chọn câu → sửa nếu cần → đọc |
| Từ điển | Tìm nhãn, xem nghĩa/video/vùng miền | tìm → xem chi tiết |
| Lịch sử | Phiên do chính người dùng chọn lưu | xem → xóa |
| Đăng nhập/đăng ký | Tài khoản cá nhân | nhận access token |
| Quản trị | Từ vựng, feedback, dataset metadata, model, thống kê | bắt buộc role `admin` |
| Hướng dẫn | quyền camera/micro, vùng biểu diễn, lỗi thường gặp | làm theo từng bước |

Luồng nhận diện có các trạng thái rõ: `idle`, `not_ready`, `recording`, `uploading`, `recognized`, `uncertain`, `rejected`, `model_unavailable`, `error`.

## 4. Database

| Bảng | Trường chính |
|---|---|
| `users` | email, password_hash, role, is_active, created_at |
| `vocabulary` | label, display_text, description, region, video_url, is_quick_phrase, active |
| `conversations` | user_id, title, save_enabled, created_at |
| `conversation_turns` | conversation_id, source, raw_text, final_text, confidence, model_version, latency_ms |
| `feedback` | user_id, turn_id, predicted_label, corrected_label, note, video_consent, video_path, status |
| `dataset_samples` | label, source, signer_id, session_id, original_group_id, split, checksum, consent_status |
| `model_versions` | version, model_type, artifact_path, preprocessing_json, label_map_json, metrics_json, rejection_threshold, active |

Foreign key và quyền sở hữu được kiểm tra ở backend. Video feedback không nằm chung trong DB mà chỉ lưu đường dẫn sau consent.

## 5. API v1

- `GET /health`
- `POST /auth/register`, `POST /auth/token`, `GET /auth/me`
- `GET /vocabulary`, `GET /vocabulary/{id}`
- `POST /conversations`, `GET /conversations`, `GET/DELETE /conversations/{id}`
- `POST /conversations/{id}/turns`
- `POST /recognition/predict` (multipart clip; không lưu mặc định)
- `POST /feedback`, `GET /feedback/mine`
- Admin: `GET /admin/stats`, CRUD vocabulary, duyệt feedback, xem model/dataset metadata.

## 6. Cấu trúc thư mục

```text
TTTN/
  backend/
    app/                 API, model DB, service
    scripts/             seed và công cụ vận hành
    tests/
    ml/                  inventory, features, train, evaluate (giai đoạn 2)
    data/                 SQLite, tmp, upload (không commit)
    models/artifacts/     artifact thật (không commit)
  frontend/
    src/components, pages, services, hooks
  docs/
```

## 7. Kế hoạch 11 tuần

| Tuần | Sản phẩm bàn giao | Tiêu chí hoàn thành |
|---:|---|---|
| 1 | Scope, kiến trúc, repo, schema, API health | frontend/backend chạy; CI/check cục bộ qua |
| 2 | Auth, từ điển, câu nhanh, hội thoại/lịch sử | quyền sở hữu và admin được test |
| 3 | Camera recorder, upload validation, UX lỗi/quyền | quay clip laptop + Android/iOS browser; file tạm bị xóa |
| 4 | Audit dataset + inventory + danh sách 20 nhãn | báo cáo số clip/nhãn/signer/session/license; chốt nhãn có căn cứ |
| 5 | Pipeline MediaPipe, kiểm tra lỗi/trùng, split group | manifest tái lập; không rò rỉ original/session/signer |
| 6 | Baseline + negative/OOV + camera tự thu | metrics validation/test và artifact có config/label map |
| 7 | LSTM, tuning trên validation, chọn threshold | so sánh cùng split: accuracy, macro F1, rejection metrics |
| 8 | Tích hợp inference thật và đo latency | không có model giả; p50/p95 AI và end-to-end riêng |
| 9 | STT tiếng Việt, fallback nhập tay, TTS | test ma trận Chrome/Edge/Android; lỗi có thông báo rõ |
| 10 | Admin/feedback, accessibility, bảo mật, E2E | role backend, consent video, xóa dữ liệu và WCAG cơ bản |
| 11 | Thực nghiệm tác vụ, đóng gói demo, báo cáo | script tái lập bảng/hình; rehearsal và checklist offline |

Mốc loại bỏ rủi ro: nếu cuối tuần 4 không có dataset đủ điều kiện thì giảm số nhãn, ưu tiên 15–20 nhãn và thu bổ sung; không giữ 30 nhãn bằng cách chấp nhận split rò rỉ.

## 8. Tiêu chí đánh giá

- Classification: accuracy, macro F1, per-class recall, confusion matrix trên signer-unseen test.
- Rejection: AUROC/PR khi phù hợp, FPR với OOV/no-sign, coverage–accuracy và threshold chọn từ validation.
- Robustness: ánh sáng, khoảng cách, thiết bị; báo cáo số mẫu từng ô.
- Hiệu năng: inference riêng; thời gian upload/chờ sau khi bấm kết thúc; không cộng thời gian người dùng biểu diễn vào latency AI.
- Tác vụ: tỷ lệ hoàn thành, số lần sửa, thời gian hoàn thành; nêu cỡ mẫu và hạn chế.

