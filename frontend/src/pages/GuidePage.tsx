export function GuidePage() {
  return <div className="page-width standard-page guide-page">
    <div className="page-heading"><h1>Hướng dẫn sử dụng</h1></div>
    <div className="guide-grid">
      <article><span>1</span><div><h2>Cấp quyền thiết bị</h2><p>Chọn “Cho phép” khi trình duyệt hỏi camera hoặc micro. Website cần chạy tại localhost hoặc HTTPS.</p></div></article>
      <article><span>2</span><div><h2>Quay một ký hiệu</h2><p>Đặt hai tay và phần thân trên trong khung, bấm bắt đầu, biểu diễn một ký hiệu rồi bấm kết thúc trong tối đa 8 giây.</p></div></article>
      <article><span>3</span><div><h2>Kiểm tra trước khi đọc</h2><p>Nếu hệ thống không chắc chắn, hãy biểu diễn lại. Luôn sửa và xác nhận nội dung trước khi phát giọng nói.</p></div></article>
      <article><span>4</span><div><h2>Tạo phụ đề</h2><p>Chọn tab lời nói, bấm bắt đầu nghe. Nếu trình duyệt không hỗ trợ, nhập trực tiếp vào ô văn bản.</p></div></article>
    </div>
    <section className="troubleshooting card"><h2>Khi thiết bị không hoạt động</h2><ul><li>Kiểm tra quyền camera và micro cạnh thanh địa chỉ.</li><li>Đóng ứng dụng khác đang dùng camera.</li><li>Trên điện thoại, mở trang qua HTTPS để bật camera và micro.</li><li>Nếu tính năng nhận diện tạm ngừng, bạn có thể nhập tay hoặc dùng câu nhanh.</li></ul></section>
  </div>
}

