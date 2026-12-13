import { useEffect, useState } from 'react'
import { useAuth } from '../context/AuthContext'
import { Link } from '../context/RouterContext'
import { api } from '../services/api'
import type { Conversation } from '../types'

export function HistoryPage() {
  const { user } = useAuth()
  const [items, setItems] = useState<Conversation[]>([])
  const [error, setError] = useState('')

  function load() {
    if (user) api<Conversation[]>('/conversations').then(setItems).catch(error => setError(error.message))
  }
  useEffect(load, [user])

  if (!user) return <div className="page-width standard-page"><div className="empty-state card"><span>🔐</span><h1>Lịch sử đang tắt</h1><p>Đăng nhập để xem những phiên bạn đã chủ động chọn lưu.</p><Link className="button primary" to="/login">Đăng nhập</Link></div></div>

  return <div className="page-width standard-page">
    <div className="page-heading"><div><p className="eyebrow">Dữ liệu của bạn</p><h1>Lịch sử hội thoại</h1></div></div>
    {error && <p className="error-text">{error}</p>}
    {items.length === 0 && <div className="empty-state card"><span>🕘</span><p>Chưa có phiên nào được lưu.</p></div>}
    <div className="history-list">{items.map(item => <article className="history-card" key={item.id}>
      <div><small>{new Date(item.created_at).toLocaleString('vi-VN')}</small><h2>{item.title}</h2><p>{item.turns.length} lượt giao tiếp</p></div>
      <div className="turn-preview">{item.turns.slice(0, 3).map(turn => <span key={turn.id}>{turn.final_text}</span>)}</div>
      <button className="button danger small" onClick={async () => { if (window.confirm('Xóa vĩnh viễn phiên này?')) { await api(`/conversations/${item.id}`, { method: 'DELETE' }); load() } }}>Xóa</button>
    </article>)}</div>
  </div>
}

