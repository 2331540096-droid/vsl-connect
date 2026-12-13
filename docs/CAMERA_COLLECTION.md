# Thu dữ liệu bằng camera

Mở VSL Connect trên máy chạy đồ án tại `http://localhost:5173/collection` và đăng nhập tài khoản quản trị. Camera mở khi bấm **Mở camera**. Để quay trên điện thoại, frontend cần truy cập qua HTTPS và kết nối được backend qua HTTPS. Địa chỉ `localhost` trên điện thoại trỏ vào chính điện thoại. Khi chưa bố trí HTTPS, bắt đầu thu trên laptop.

## Một lượt quay

1. Xin đồng ý của người biểu diễn trước khi bật camera. Nhập mã người như `P01` và mã buổi như `S01`. Dùng cùng mã người ở mọi buổi của họ, tạo mã buổi mới khi đổi buổi hoặc cấu hình quay. Ghi thiết bị, ánh sáng và khoảng cách. Lưu thông tin liên hệ, nếu cần, riêng khỏi kho clip.
2. Chọn loại mẫu và nhãn. Với ký hiệu trong bộ, đối chiếu video gốc đã được gắn nhãn và xác nhận cách biểu diễn với người biết VSL. Với ký hiệu ngoài bộ, nhập tên ký hiệu đã làm.
3. Đánh dấu đồng ý, bật camera và nhìn thử khung hình. Đặt máy cố định, để đầu, vai và cả hai tay trong khung kể cả lúc giơ tay. Tránh ngược sáng, để nền gọn và tránh có người khác lọt vào khung.
4. Bấm **Quay clip**, giữ tư thế chuẩn bị một nhịp ngắn, làm một ký hiệu, giữ tư thế kết thúc một nhịp rồi dừng. Mục tiêu 2–4 giây/clip. Dừng trước 8 giây. Trang tự ngắt gần giới hạn.
5. Xem lại. Giữ clip đúng nhãn, đủ động tác, thấy tay rõ. Nếu sai nhãn, tay ra ngoài khung hoặc hình lỗi, bấm **Bỏ clip và quay lại**. Bấm **Lưu clip** cho lượt đạt. Bộ đếm cập nhật sau khi máy chủ lưu.

## Mục tiêu thu

| Nhóm | Mục tiêu | Cách chia |
|---|---:|---|
| 20 nhãn trong bộ | 20–30 clip mới mỗi nhãn, tổng 400–600 | Ví dụ 5 người × 5 lượt/nhãn = 25. Quay lại từ đầu mỗi lượt. |
| Không ký hiệu | 30–50 clip tổng | Đứng yên có người trong khung, hạ tay, chỉnh áo, cầm đồ vật, thỉnh thoảng quay khung trống. |
| Ký hiệu ngoài bộ | 30–50 clip tổng | Chọn 6–10 ký hiệu VSL đúng, xác minh vắng trong bộ 20 nhãn, thu từ nhiều người. |

Bắt đầu bằng một buổi thử với vài nhãn và cả hai nhóm âm. Sau đó thu theo từng người, chia lượt ra hai buổi nếu được. Dùng laptop và điện thoại khi đã có cấu hình HTTPS. Thay đổi ánh sáng, khoảng cách và thiết bị giữa các buổi, đồng thời giữ đủ vùng tay trong khung. Thu các nhóm âm với điều kiện tương tự clip có ký hiệu, để mô hình phải dựa vào động tác chứ không dựa vào bối cảnh.

## Chia tập và xuất manifest

Lập bảng chia theo người trước khi huấn luyện. Ví dụ với 5 người mới, giữ 3 người cho train, 1 cho validation, 1 cho test. Đây là cấu hình thử ban đầu. Tăng số người validation/test nếu có thể để tránh kết luận từ một người. Cùng một người và các buổi của họ luôn nằm trong cùng tập. Thu cả hai nhóm âm ở các người thuộc validation và test. Dùng validation để chọn ngưỡng từ chối, rồi đo trên test. Giữ nguyên split SI447 và dùng mã riêng cho người quay mới. Nếu cùng một người đã xuất hiện trong nguồn cũ, xác minh và giữ họ trong cùng tập.

Tạo `backend/data/collection/signer_splits.json` theo mã đã dùng và chỉnh phân công trước khi huấn luyện:

```json
{"P01":"train","P02":"train","P03":"train","P04":"val","P05":"test"}
```

Chạy từ thư mục backend:

```powershell
.\.venv\Scripts\python.exe -m ml.export_collection --signer-splits data\collection\signer_splits.json --output-dir data\processed\camera_v1
```

Lệnh xuất `signs.csv`, `no_sign.csv` và `out_of_vocabulary.csv`. Kiểm tra đủ mẫu từng nhãn và từng split trước khi huấn luyện. Các cột của `signs.csv` dùng được với `ml.extract_features`. Chạy kiểm tra giải mã và chất lượng tay/pose sau khi xuất. Hai manifest âm dùng cho đánh giá từ chối.

Máy chủ lưu video và metadata được đồng ý vào `backend/data/collection/<mã clip>/`. Thư mục được loại khỏi Git và chỉ truy cập bằng hệ thống tệp cục bộ. Mã clip hiện sau mỗi lần lưu để đối chiếu. Nếu người biểu diễn rút đồng ý hoặc lỡ lưu clip sai, dùng mã này để đưa đúng thư mục clip ra khỏi kho, xuất lại manifest và loại clip khỏi bộ đặc trưng đã tạo trước khi huấn luyện lại.
