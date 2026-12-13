import { useState, type FormEvent } from 'react'
import { useAuth } from '../context/AuthContext'
import { useRouter } from '../context/RouterContext'

export function LoginPage() {
  const { login, register } = useAuth()
  const { navigate } = useRouter()
  const [isRegister, setIsRegister] = useState(false)
  const [email, setEmail] = useState('')
  const [name, setName] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError('')
    try {
      if (isRegister) await register(email, name, password)
      else await login(email, password)
      navigate('/communicate')
    } catch (error) { setError(error instanceof Error ? error.message : 'Không thể tiếp tục.') }
    finally { setBusy(false) }
  }

  return <div className="auth-page"><form className="auth-card" onSubmit={submit}>
    <p className="eyebrow">Tài khoản cá nhân</p><h1>{isRegister ? 'Tạo tài khoản' : 'Chào mừng trở lại'}</h1>
    <p>Lịch sử chỉ được lưu khi bạn đăng nhập và bật lựa chọn lưu.</p>
    {error && <p className="error-text" role="alert">{error}</p>}
    {isRegister && <label>Tên hiển thị<input required minLength={2} value={name} onChange={event => setName(event.target.value)} /></label>}
    <label>Email<input required type="email" autoComplete="email" value={email} onChange={event => setEmail(event.target.value)} /></label>
    <label>Mật khẩu<input required minLength={8} type="password" autoComplete={isRegister ? 'new-password' : 'current-password'} value={password} onChange={event => setPassword(event.target.value)} /></label>
    <button className="button primary full" disabled={busy}>{busy ? 'Đang xử lý…' : isRegister ? 'Đăng ký' : 'Đăng nhập'}</button>
    <button type="button" className="text-button" onClick={() => setIsRegister(!isRegister)}>{isRegister ? 'Đã có tài khoản? Đăng nhập' : 'Chưa có tài khoản? Đăng ký'}</button>
  </form></div>
}

