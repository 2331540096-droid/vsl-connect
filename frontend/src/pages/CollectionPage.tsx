import { useEffect, useRef, useState } from 'react'
import { StatusBanner } from '../components/StatusBanner'
import { useAuth } from '../context/AuthContext'
import { Link } from '../context/RouterContext'
import { api } from '../services/api'

type Kind = 'in_vocab' | 'no_sign' | 'out_of_vocabulary'
type CollectionStatus = {
  counts: Record<string, number>
  negatives: Record<Exclude<Kind, 'in_vocab'>, number>
  min_seconds: number
  max_seconds: number
  max_bytes: number
}
type Clip = { blob: Blob; url: string; seconds: number; id: string }
const display = (label: string) => label.replaceAll('_', ' ')
const codePattern = /^[a-z0-9][a-z0-9_-]{1,31}$/i
const mimeTypes = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4']

export function CollectionPage() {
  const { user, loading } = useAuth()
  if (loading) return <p className="page-width">Đang kiểm tra quyền…</p>
  if (user?.role !== 'admin') {
    return <section className="page-width standard-page">
      <h1>Thu dữ liệu nghiên cứu</h1>
      <p>Hãy đăng nhập bằng tài khoản quản trị để thu clip.</p>
      <Link className="button primary" to="/login">Đăng nhập</Link>
    </section>
  }
  return <CameraCollection />
}

function CameraCollection() {
  const [status, setStatus] = useState<CollectionStatus>()
  const [kind, setKind] = useState<Kind>('in_vocab')
  const [label, setLabel] = useState('')
  const [otherLabel, setOtherLabel] = useState('')
  const [signer, setSigner] = useState('')
  const [session, setSession] = useState('')
  const [device, setDevice] = useState('laptop')
  const [lighting, setLighting] = useState('normal')
  const [distance, setDistance] = useState('normal')
  const [consent, setConsent] = useState(false)
  const [facing, setFacing] = useState<'user' | 'environment'>('user')
  const [camera, setCamera] = useState(false)
  const [opening, setOpening] = useState(false)
  const [recording, setRecording] = useState(false)
  const [saving, setSaving] = useState(false)
  const [clip, setClip] = useState<Clip | null>(null)
  const [notice, setNotice] = useState('')
  const [error, setError] = useState('')
  const stream = useRef<MediaStream | null>(null)
  const recorder = useRef<MediaRecorder | null>(null)
  const timer = useRef<number>()
  const video = useRef<HTMLVideoElement>(null)
  const active = useRef(false)

  useEffect(() => {
    active.current = true
    const controller = new AbortController()
    api<CollectionStatus>('/collection', { signal: controller.signal })
      .then(setStatus)
      .catch(() => { if (!controller.signal.aborted) setError('Không tải được danh sách nhãn. Hãy tải lại trang.') })
    return () => {
      active.current = false
      controller.abort()
      window.clearTimeout(timer.current)
      if (recorder.current) {
        recorder.current.onstop = null
        if (recorder.current.state === 'recording') recorder.current.stop()
      }
      stream.current?.getTracks().forEach(track => track.stop())
    }
  }, [])

  useEffect(() => () => { if (clip) URL.revokeObjectURL(clip.url) }, [clip])

  function closeCamera() {
    stream.current?.getTracks().forEach(track => track.stop())
    stream.current = null
    if (video.current) video.current.srcObject = null
    setCamera(false)
  }

  async function openCamera() {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Cần trình duyệt hỗ trợ quay và địa chỉ localhost hoặc HTTPS.')
      return
    }
    setOpening(true)
    try {
      const next = await navigator.mediaDevices.getUserMedia({
        audio: false, video: { facingMode: facing, width: { ideal: 720 }, height: { ideal: 480 } },
      })
      if (!active.current) {
        next.getTracks().forEach(track => track.stop())
        return
      }
      stream.current = next
      if (video.current) video.current.srcObject = next
      next.getVideoTracks()[0]?.addEventListener('ended', () => {
        if (stream.current === next) {
          closeCamera()
          setError('Camera đã ngắt. Hãy mở lại để tiếp tục.')
        }
      })
      setCamera(true)
    } catch {
      setError('Không mở được camera. Kiểm tra quyền trình duyệt hoặc đóng ứng dụng đang dùng camera.')
    } finally {
      if (active.current) setOpening(false)
    }
  }

  function startClip() {
    if (!status || !stream.current || recorder.current) return
    setError('')
    setNotice('')
    try {
      const mimeType = mimeTypes.find(mime => MediaRecorder.isTypeSupported(mime))
      const next = new MediaRecorder(stream.current, {
        ...(mimeType ? { mimeType } : {}), videoBitsPerSecond: 1_500_000,
      })
      const id = crypto.randomUUID()
      const chunks: Blob[] = []
      let started = performance.now()
      let seconds = 0
      const stop = () => {
        seconds = (performance.now() - started) / 1000
        if (next.state === 'recording') next.stop()
      }
      next.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
      next.onerror = () => {
        next.onstop = null
        window.clearTimeout(timer.current)
        recorder.current = null
        setRecording(false)
        closeCamera()
        setError('Camera không ghi được clip. Hãy mở lại và thử lại.')
      }
      next.onstop = () => {
        window.clearTimeout(timer.current)
        recorder.current = null
        setRecording(false)
        const blob = new Blob(chunks, { type: next.mimeType || chunks[0]?.type })
        if (seconds < status.min_seconds || seconds > status.max_seconds ||
            !blob.size || blob.size > status.max_bytes || !/^video\/(mp4|webm)(;|$)/.test(blob.type)) {
          setError('Clip cần dài 1–8 giây, tối đa 12 MiB và ở định dạng WebM hoặc MP4. Hãy quay lại.')
          return
        }
        setClip({ blob, seconds, id, url: URL.createObjectURL(blob) })
      }
      next.start()
      started = performance.now()
      recorder.current = next
      stopRecording.current = stop
      timer.current = window.setTimeout(stop, (status.max_seconds - 0.3) * 1000)
      setRecording(true)
    } catch {
      setError('Không bắt đầu quay được. Hãy thử mở lại camera hoặc đổi trình duyệt.')
    }
  }

  const stopRecording = useRef<() => void>(() => undefined)

  async function save() {
    if (!clip || !consent || saving) return
    setSaving(true)
    setError('')
    const metadata = {
      clip_id: clip.id, kind, label: kind === 'in_vocab' ? label : kind === 'no_sign' ? '' : otherLabel,
      signer, session, device, lighting, distance, duration_seconds: clip.seconds, consent,
    }
    const form = new FormData()
    form.set('metadata', JSON.stringify(metadata))
    form.set('video', clip.blob, clip.blob.type.includes('mp4') ? 'clip.mp4' : 'clip.webm')
    try {
      const saved = await api<{ clip_id: string }>('/collection/clips', { method: 'POST', body: form })
      setClip(null)
      setNotice(`Đã lưu clip ${saved.clip_id}.`)
      try {
        setStatus(await api<CollectionStatus>('/collection'))
      } catch {
        setError('Clip đã lưu. Tải lại trang để cập nhật bộ đếm.')
      }
    } catch (failure) {
      setError(failure instanceof TypeError ? 'Mất kết nối. Clip vẫn ở phần xem lại, bạn có thể thử lưu lại.' : (failure as Error).message)
    } finally {
      setSaving(false)
    }
  }

  const locked = recording || clip !== null
  const ready = consent && codePattern.test(signer) && codePattern.test(session) &&
    (kind === 'no_sign' || (kind === 'in_vocab' ? !!label : !!otherLabel.trim()))

  return <section className="page-width standard-page collection-page">
    <h1>Thu dữ liệu nghiên cứu</h1>
    <p>Điền mã, quay một lượt, xem lại rồi lưu. Giữ cả hai tay và phần thân trên trong khung.</p>
    {error && <StatusBanner tone="error">{error}</StatusBanner>}
    {notice && <StatusBanner tone="success">{notice}</StatusBanner>}
    <div className="workspace-grid">
      <div className="capture-panel">
        <div className="camera-frame">
          <video ref={video} autoPlay muted playsInline hidden={!camera || !!clip} aria-label="Camera trực tiếp" />
          {clip && <video className="collection-preview" controls playsInline src={clip.url} aria-label="Xem lại clip" />}
          {!camera && !clip && <p className="camera-placeholder">Camera chưa bật</p>}
          {recording && <span className="recording-badge" role="status">Đang quay</span>}
        </div>
        <div className="button-row">
          {!camera && <button className="button secondary" onClick={() => void openCamera()} disabled={opening || !!clip}>Mở camera</button>}
          {camera && !locked && <button className="button ghost" onClick={closeCamera}>Tắt camera</button>}
          {camera && !locked && <button className="button primary" onClick={startClip} disabled={!status || !ready}>Quay clip</button>}
          {recording && <button className="button danger" onClick={() => stopRecording.current()}>Dừng quay</button>}
          {clip && <>
            <button className="button primary" onClick={() => void save()} disabled={saving || !consent}>{saving ? 'Đang lưu…' : 'Lưu clip'}</button>
            <button className="button ghost" onClick={() => setClip(null)} disabled={saving}>Bỏ clip và quay lại</button>
            <span>{clip.seconds.toFixed(1)} giây</span>
          </>}
        </div>
      </div>
      <div className="card collection-settings">
        <fieldset disabled={locked} className="collection-fields">
          <legend>Thông tin lượt quay</legend>
          <label>Mã người quay<input value={signer} placeholder="VD P01" maxLength={32} onChange={event => { setSigner(event.target.value); setConsent(false) }} /></label>
          <label>Mã buổi quay<input value={session} placeholder="VD S01" maxLength={32} onChange={event => { setSession(event.target.value); setConsent(false) }} /></label>
          <label>Thiết bị<select value={device} onChange={event => setDevice(event.target.value)}><option value="laptop">Laptop</option><option value="phone">Điện thoại</option><option value="other">Khác</option></select></label>
          <label>Camera<select disabled={camera || opening} value={facing} onChange={event => setFacing(event.target.value === 'user' ? 'user' : 'environment')}><option value="user">Trước</option><option value="environment">Sau (nếu có)</option></select></label>
          <label>Ánh sáng<select value={lighting} onChange={event => setLighting(event.target.value)}><option value="normal">Bình thường</option><option value="dim">Yếu</option><option value="bright">Sáng mạnh</option></select></label>
          <label>Khoảng cách<select value={distance} onChange={event => setDistance(event.target.value)}><option value="normal">Vừa</option><option value="near">Gần</option><option value="far">Xa</option></select></label>
          <label className="collection-wide">Loại mẫu<select value={kind} onChange={event => setKind(event.target.value as Kind)}>
            <option value="in_vocab">Ký hiệu trong bộ từ vựng</option>
            <option value="no_sign">Không ký hiệu</option>
            <option value="out_of_vocabulary">Ký hiệu ngoài bộ từ vựng</option>
          </select></label>
          {kind === 'in_vocab' && <label className="collection-wide">Nhãn<select value={label} onChange={event => setLabel(event.target.value)}>
            <option value="">Chọn nhãn</option>
            {Object.entries(status?.counts ?? {}).map(([key, count]) => <option key={key} value={key}>{display(key)} ({count} clip)</option>)}
          </select></label>}
          {kind === 'out_of_vocabulary' && <label className="collection-wide">Tên ký hiệu đã làm<input maxLength={100} value={otherLabel} onChange={event => setOtherLabel(event.target.value)} /></label>}
        </fieldset>
        <label className="collection-consent"><input type="checkbox" checked={consent} disabled={recording || saving} onChange={event => setConsent(event.target.checked)} /> Người biểu diễn đồng ý quay và lưu video để huấn luyện, đánh giá đồ án.</label>
        <p>Dùng mã như P01 và S01. Nhập mã từ 2–32 ký tự, gồm chữ không dấu, số, dấu gạch dưới hoặc gạch ngang.</p>
      </div>
    </div>
    <section className="card collection-settings collection-guide">
      <h2>Quay đủ ba nhóm</h2>
      <ul>
        <li><strong>Trong bộ từ vựng:</strong> 20–30 clip mới mỗi nhãn. Ví dụ, 5 người quay 5 clip/nhãn/người sẽ được 25 clip/nhãn.</li>
        <li><strong>Không ký hiệu ({status?.negatives.no_sign ?? '—'} clip):</strong> thử đứng yên, hạ tay, chỉnh áo hoặc cầm đồ vật. Quay 30–50 clip cho cả nhóm.</li>
        <li><strong>Ngoài bộ từ vựng ({status?.negatives.out_of_vocabulary ?? '—'} clip):</strong> chọn 6–10 ký hiệu VSL đã kiểm chứng, vắng trong danh sách, quay tổng cộng 30–50 clip.</li>
      </ul>
      <p>Mỗi clip thường dài 2–4 giây. Quay lại từ đầu cho mỗi clip. Đổi thiết bị, ánh sáng hoặc khoảng cách giữa các buổi, dùng cùng mã cho cùng một người.</p>
    </section>
  </section>
}
