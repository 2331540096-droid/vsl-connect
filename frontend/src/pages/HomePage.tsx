import { Link } from '../context/RouterContext'

export function HomePage() {
  return (
    <div className="page-width home-page">
      <section className="hero" aria-labelledby="home-title">
        <div className="hero-copy">
          <h1 id="home-title">Giao tiếp bằng<br />ký hiệu và lời nói</h1>
          <p>Dùng camera để ghi ký hiệu hoặc micro để chuyển lời nói thành phụ đề tiếng Việt.</p>
          <Link className="hero-help" to="/guide">Hướng dẫn sử dụng <span aria-hidden="true">↗</span></Link>
        </div>
        <nav className="hero-options" aria-label="Bắt đầu giao tiếp">
          <Link className="hero-option" to="/communicate">
            <span className="channel-icon" aria-hidden="true"><span className="camera-icon" /></span>
            <span><strong>Ký hiệu sang lời nói</strong><small>Ghi từng ký hiệu bằng camera</small></span>
            <span className="hero-arrow" aria-hidden="true">↗</span>
          </Link>
          <Link className="hero-option" to="/communicate?mode=speech">
            <span className="channel-icon" aria-hidden="true">CC</span>
            <span><strong>Lời nói sang phụ đề</strong><small>Đọc nội dung khi người đối diện nói</small></span>
            <span className="hero-arrow" aria-hidden="true">↗</span>
          </Link>
        </nav>
      </section>
      <nav className="home-resources" aria-label="Tra cứu và học ký hiệu">
        <Link to="/dictionary"><span><strong>Từ điển ký hiệu</strong><small>Xem video mẫu và luyện từng ký hiệu.</small></span><span aria-hidden="true">→</span></Link>
        <Link to="/quick-phrases"><span><strong>Câu nhanh</strong><small>Hiển thị hoặc phát giọng nói cho các câu thường dùng.</small></span><span aria-hidden="true">→</span></Link>
      </nav>
    </div>
  )
}

