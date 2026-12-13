import { Link } from '../context/RouterContext'

export function HomePage() {
  return (
    <>
      <section className="hero page-width">
        <div>
          <p className="eyebrow">Giao tiếp dễ dàng hơn</p>
          <h1>Hai cách diễn đạt.<br /><span>Một cuộc trò chuyện.</span></h1>
          <p className="lead">Quay một ký hiệu để chuyển thành chữ và giọng nói, hoặc chuyển lời nói thành phụ đề tiếng Việt rõ ràng.</p>
          <div className="button-row">
            <Link className="button primary" to="/communicate">Bắt đầu giao tiếp</Link>
            <Link className="button secondary" to="/guide">Xem hướng dẫn</Link>
          </div>
        </div>
        <div className="hero-visual" aria-label="Minh họa hai chiều giao tiếp">
          <div className="visual-card sign-card"><span>🤟</span><strong>Ký hiệu</strong><small>Quay từng ký hiệu</small></div>
          <div className="connector" aria-hidden="true">↔</div>
          <div className="visual-card speech-card"><span>💬</span><strong>Lời nói</strong><small>Hiện phụ đề rõ ràng</small></div>
        </div>
      </section>
      <section className="feature-section page-width">
        <article><span className="feature-icon">01</span><h2>Ký hiệu thành lời</h2><p>Chủ động bắt đầu và kết thúc clip. Bạn luôn được sửa nội dung trước khi phát âm thanh.</p></article>
        <article><span className="feature-icon">02</span><h2>Lời nói thành chữ</h2><p>Phụ đề lớn theo thời gian nói, kèm ô nhập tay nếu micro hoặc trình duyệt không hỗ trợ.</p></article>
        <article><span className="feature-icon">03</span><h2>Riêng tư theo lựa chọn</h2><p>Không lưu video mặc định. Lịch sử chỉ được lưu khi bạn bật lựa chọn và đã đăng nhập.</p></article>
      </section>
    </>
  )
}

