import { useEffect, useState, type ReactNode } from 'react'
import { Link, NavLink } from '../context/RouterContext'
import { useAuth } from '../context/AuthContext'

export function Layout({ children }: { children: ReactNode }) {
  const { user, logout } = useAuth()
  const [largeText, setLargeText] = useState(() => localStorage.getItem('large_text') === 'true')
  const [contrast, setContrast] = useState(() => localStorage.getItem('high_contrast') === 'true')

  useEffect(() => {
    document.documentElement.classList.toggle('large-text', largeText)
    document.documentElement.classList.toggle('high-contrast', contrast)
    localStorage.setItem('large_text', String(largeText))
    localStorage.setItem('high_contrast', String(contrast))
  }, [largeText, contrast])

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main">Bỏ qua đến nội dung chính</a>
      <header className="site-header">
        <Link className="brand" to="/" aria-label="VSL Connect - trang chủ">
          <span className="brand-mark" aria-hidden="true" />
          <span className="brand-name">VSL Connect</span>
        </Link>
        <nav aria-label="Điều hướng chính">
          <NavLink to="/communicate">Giao tiếp</NavLink>
          <NavLink to="/dictionary">Từ điển</NavLink>
          <NavLink to="/quick-phrases">Câu nhanh</NavLink>
          <NavLink to="/history">Lịch sử</NavLink>
          <NavLink to="/guide">Hướng dẫn</NavLink>
          {user?.role === 'admin' && <NavLink to="/admin">Quản trị</NavLink>}
          {user?.role === 'admin' && <NavLink to="/collection">Thu dữ liệu</NavLink>}
        </nav>
        <div className="header-actions">
          <button className="icon-button" onClick={() => setLargeText(!largeText)} aria-pressed={largeText} aria-label="Chữ lớn" title="Chữ lớn">Aa</button>
          <button className="icon-button" onClick={() => setContrast(!contrast)} aria-pressed={contrast} aria-label="Tương phản cao" title="Tương phản cao">◐</button>
          {user ? (
            <button className="text-button" onClick={logout}>Đăng xuất</button>
          ) : <Link className="button small ghost" to="/login">Đăng nhập</Link>}
        </div>
      </header>
      <main id="main">{children}</main>
      <footer className="site-footer">
        <div className="page-width footer-inner">
          <Link to="/">VSL Connect</Link>
          <p>Công cụ hỗ trợ giao tiếp. Hãy kiểm tra nội dung trước khi chia sẻ.</p>
        </div>
      </footer>
    </div>
  )
}

