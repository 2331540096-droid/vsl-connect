# Kiểm tra ban đầu các nguồn dataset

Kiểm tra ngày 09/12/2026. Đây mới là kiểm tra metadata và khả năng truy cập; chưa phải kiểm kê nội dung sau tải.

## VieSign-10K / VieSign-SI447

- Zenodo công khai một file ZIP khoảng 5,9 GB, giấy phép CC BY 4.0.
- Corpus ghi nhận 10.515 video/3.659 lớp; benchmark signer-independent có 4.252 video, 447 lớp, 50 signer với các nhóm train/validation/test tách nhau.
- Đây là ứng viên chính nhờ có split signer-independent, nhưng trung bình mẫu/lớp thấp; phải kiểm kê riêng 20 nhãn và xác minh label/video sau tải.
- Nguồn: https://zenodo.org/records/23610105

## VOYA_VSL

- Hugging Face hiển thị giấy phép MIT, dung lượng khoảng 56,3 GB, 161 file/lớp NPZ keypoint MediaPipe và `labels.json`.
- Mỗi sequence được mô tả `(60, 1605)`. Dataset card không chứng minh có signer/session metadata hay split signer-independent; script công bố chỉ tạo một split train.
- Có thể dùng để khảo sát label/khởi tạo, nhưng không được random-split từng sequence nếu các mẫu liên quan cùng signer/phiên. Cần mở NPZ/metadata thực tế trước khi dùng làm thực nghiệm chính.
- Nguồn: https://huggingface.co/datasets/Kateht/VOYA_VSL

## VSL400 multi-view

- Zenodo mô tả 74.259 clip, 400 gloss, 28 signer, ba góc quay đồng bộ và metadata signer; giấy phép hiển thị CC BY 4.0.
- File bị restricted; cần đăng nhập, xin quyền và đồng ý Data Usage Agreement. Vì vậy không đưa nguồn này vào critical path 11 tuần cho đến khi quyền tải đã được xác nhận.
- Nguồn: https://zenodo.org/records/17943574

## Quyết định tạm thời

1. Ưu tiên tải và inventory VieSign-10K/SI447; giữ nguyên benchmark split khi chọn được nhãn.
2. Chỉ dùng VOYA khi xác minh cấu trúc NPZ, số mẫu thực tế và group metadata; không coi 161 là số sample (card có cách diễn đạt mơ hồ giữa lớp/file/mẫu).
3. Gửi yêu cầu VSL400 song song, nhưng kế hoạch vẫn phải hoàn thành nếu không được duyệt.
4. Chưa chốt tên 20 nhãn trước khi script inventory xuất bảng `label × signer × session × source`.

## Checklist sau tải

- Hash file, decode video, fps/duration/resolution, clip hỏng/rỗng.
- Chuẩn hóa label Unicode, phát hiện alias/biến thể vùng miền.
- Đếm theo label/signer/session/original group; dò checksum và near-duplicate.
- Kiểm tra điều khoản trích video minh họa lên website khác với quyền dùng nghiên cứu.
- Sinh manifest bất biến; split group trước augmentation.

