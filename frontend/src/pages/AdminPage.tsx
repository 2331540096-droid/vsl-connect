import { useEffect, useState } from 'react'
import { VocabularyEditor } from '../components/VocabularyEditor'
import { useAuth } from '../context/AuthContext'
import { Redirect } from '../context/RouterContext'
import { api } from '../services/api'
import { foldVocabularyText, samplePosterUrl, vocabularyAlphabet } from '../services/vocabulary'
import type { Vocabulary } from '../types'

type Stats = {
  users: number
  conversations: number
  turns: number
  feedback_pending: number
  vocabulary_active: number
  active_model: string | null
}

type Editing = { item: Vocabulary | null; quick: boolean }
type Visibility = 'all' | 'visible' | 'hidden'
const PAGE_SIZE = 12

export function AdminPage() {
  const { user, loading } = useAuth()
  if (loading) return <p className="page-width">Đang kiểm tra quyền…</p>
  if (user?.role !== 'admin') return <Redirect to="/login" />
  return <AdminDashboard />
}

function AdminDashboard() {
  const [stats, setStats] = useState<Stats | null>(null)
  const [items, setItems] = useState<Vocabulary[]>([])
  const [loading, setLoading] = useState(true)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const [quick, setQuick] = useState(false)
  const [query, setQuery] = useState('')
  const [visibility, setVisibility] = useState<Visibility>('all')
  const [page, setPage] = useState(1)
  const [editing, setEditing] = useState<Editing | null>(null)
  const [changing, setChanging] = useState<number | null>(null)

  useEffect(() => {
    const request = new AbortController()
    Promise.all([
      api<Stats>('/admin/stats', { signal: request.signal }),
      api<Vocabulary[]>('/admin/vocabulary', { signal: request.signal }),
    ]).then(([nextStats, nextItems]) => {
      setStats(nextStats)
      setItems(nextItems)
    }).catch(reason => {
      if (!request.signal.aborted) setError(reason.message)
    }).finally(() => {
      if (!request.signal.aborted) setLoading(false)
    })
    return () => request.abort()
  }, [])

  function apply(item: Vocabulary) {
    setItems(previous => [...previous.filter(row => row.id !== item.id), item])
  }

  function edit(item: Vocabulary | null) {
    setNotice('')
    setError('')
    setEditing({ item, quick })
  }

  function switchTab(nextQuick: boolean) {
    setQuick(nextQuick)
    setQuery('')
    setVisibility('all')
    setPage(1)
    setNotice('')
  }

  async function toggle(item: Vocabulary) {
    setChanging(item.id)
    setNotice('')
    setError('')
    try {
      const next = await api<Vocabulary>(`/admin/vocabulary/${item.id}/visibility`, {
        method: 'PATCH',
        body: JSON.stringify({ is_active: !item.is_active }),
      })
      apply(next)
      setNotice(next.is_active ? `Đã hiện “${next.display_text}”.` : `Đã ẩn “${next.display_text}”.`)
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Không đổi được trạng thái.')
    } finally {
      setChanging(null)
    }
  }

  const phraseCount = items.filter(item => item.is_quick_phrase).length
  const activeCount = items.filter(item => item.is_active).length
  const term = foldVocabularyText(query)
  const filtered = items
    .filter(item => item.is_quick_phrase === quick)
    .filter(item => visibility === 'all' || item.is_active === (visibility === 'visible'))
    .filter(item => foldVocabularyText(`${item.display_text} ${item.label}`).includes(term))
    .sort((a, b) => vocabularyAlphabet.compare(a.display_text, b.display_text))
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE))
  const currentPage = Math.min(page, pages)
  const rows = filtered.slice((currentPage - 1) * PAGE_SIZE, currentPage * PAGE_SIZE)

  return (
    <div className="page-width standard-page admin-dashboard">
      <div className="page-heading"><h1>Bảng quản trị</h1></div>
      <div className="stats-grid admin-stats">
        <article><strong>{stats?.users ?? '–'}</strong><span>Người dùng</span></article>
        <article><strong>{stats?.conversations ?? '–'}</strong><span>Hội thoại đã lưu</span></article>
        <article><strong>{stats?.turns ?? '–'}</strong><span>Lượt giao tiếp</span></article>
        <article><strong>{stats?.feedback_pending ?? '–'}</strong><span>Góp ý chờ duyệt</span></article>
        <article><strong>{stats ? activeCount : '–'}</strong><span>Mục từ hiển thị</span></article>
        <article><strong>{stats?.active_model ?? 'Chưa có'}</strong><span>Model giao tiếp</span></article>
      </div>

      <section className="card vocabulary-manager" aria-labelledby="vocabulary-manager-title">
        <div className="vocabulary-manager-heading">
          <h2 id="vocabulary-manager-title">Quản lý từ điển</h2>
          <button className="button primary" onClick={() => edit(null)} disabled={loading || !stats}>
            {quick ? 'Thêm câu nhanh' : 'Thêm ký hiệu'}
          </button>
        </div>
        <div className="vocabulary-manager-tabs" role="group" aria-label="Loại mục từ">
          <button aria-pressed={!quick} onClick={() => switchTab(false)}>
            Ký hiệu PTIT <span>{stats ? items.length - phraseCount : '–'}</span>
          </button>
          <button aria-pressed={quick} onClick={() => switchTab(true)}>
            Câu nhanh <span>{stats ? phraseCount : '–'}</span>
          </button>
        </div>
        <div className="vocabulary-manager-filters">
          <label>Tìm mục từ
            <input type="search" value={query} placeholder="Tìm theo tên hoặc nhãn"
              onChange={event => { setQuery(event.target.value); setPage(1) }} />
          </label>
          <label>Trạng thái
            <select value={visibility} onChange={event => {
              setVisibility(event.target.value as Visibility)
              setPage(1)
            }}>
              <option value="all">Tất cả</option>
              <option value="visible">Đang hiển thị</option>
              <option value="hidden">Đã ẩn</option>
            </select>
          </label>
        </div>
        {notice && <p className="vocabulary-notice" role="status">{notice}</p>}
        {error && <p className="error-text" role="alert">{error}</p>}
        {loading ? <p role="status">Đang tải mục từ…</p> : (
          <>
            <p className="vocabulary-result-count" role="status">{filtered.length} kết quả</p>
            {rows.length ? (
              <div className="vocabulary-table-wrap">
                <table className="vocabulary-table">
                  <thead><tr><th scope="col">Mục từ</th><th scope="col">Video mẫu</th>
                    <th scope="col">Trạng thái</th><th scope="col">Thao tác</th></tr></thead>
                  <tbody>
                    {rows.map(item => {
                      const poster = samplePosterUrl(item.video_url)
                      return <tr key={item.id}>
                        <th scope="row">
                          <strong>{item.display_text}</strong>
                          {item.label !== item.display_text && <small>{item.label}</small>}
                        </th>
                        <td>{item.video_url
                          ? <button className="vocabulary-video-link" disabled={changing !== null} onClick={() => edit(item)}
                            aria-label={`Xem video mẫu ${item.display_text}`}>
                            {poster && <img src={poster} alt="" loading="lazy" />}<span>Xem</span>
                          </button>
                          : <span className="field-hint">Chưa có</span>}</td>
                        <td><span className={`vocabulary-status ${item.is_active ? 'visible' : ''}`}>
                          {item.is_active ? 'Đang hiển thị' : 'Đã ẩn'}
                        </span></td>
                        <td><div className="vocabulary-row-actions">
                          <button className="button small secondary" aria-label={`Sửa ${item.display_text}`}
                            disabled={changing !== null} onClick={() => edit(item)}>Sửa</button>
                          <button className="button small ghost" disabled={changing !== null}
                            aria-label={`${item.is_active ? 'Ẩn' : 'Hiện'} ${item.display_text}`}
                            onClick={() => void toggle(item)}>
                            {changing === item.id ? 'Đang lưu…' : item.is_active ? 'Ẩn' : 'Hiện'}
                          </button>
                        </div></td>
                      </tr>
                    })}
                  </tbody>
                </table>
              </div>
            ) : !error && <p className="vocabulary-empty">Không có mục từ phù hợp.</p>}
            {pages > 1 && <div className="vocabulary-pagination">
              <button className="button small ghost" disabled={currentPage <= 1}
                onClick={() => setPage(currentPage - 1)}>Trang trước</button>
              <span>Trang {currentPage} / {pages}</span>
              <button className="button small ghost" disabled={currentPage >= pages}
                onClick={() => setPage(currentPage + 1)}>Trang sau</button>
            </div>}
          </>
        )}
      </section>
      {editing && <VocabularyEditor item={editing.item} quick={editing.quick}
        close={() => setEditing(null)} saved={item => {
          apply(item)
          setEditing(null)
          setNotice(`Đã lưu “${item.display_text}”.`)
        }} />}
    </div>
  )
}
