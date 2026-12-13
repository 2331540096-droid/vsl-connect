import { useEffect, useRef, useState } from 'react'
import { StatusBanner } from '../components/StatusBanner'
import { useAuth } from '../context/AuthContext'
import { api, saveTurn, uploadSign } from '../services/api'
import { speakVietnamese } from '../services/speech'
import type { Turn, TurnSource, Vocabulary } from '../types'

type Mode = 'sign' | 'speech'

export function CommunicatePage() {
  const { user } = useAuth()
  const [mode, setMode] = useState<Mode>('sign')
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [recording, setRecording] = useState(false)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('Mở camera và đặt phần thân trên trong khung hướng dẫn.')
  const [draft, setDraft] = useState('')
  const [confidence, setConfidence] = useState<number | null>(null)
  const [turns, setTurns] = useState<Turn[]>([])
  const [saveEnabled, setSaveEnabled] = useState(false)
  const [conversationId, setConversationId] = useState<number | null>(null)
  const [phrases, setPhrases] = useState<Vocabulary[]>([])
  const [listening, setListening] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const startedAtRef = useRef(0)
  const recognitionRef = useRef<{ stop: () => void } | null>(null)

  useEffect(() => {
    const request = new AbortController()
    api<Vocabulary[]>('/vocabulary?quick_only=true', { signal: request.signal })
      .then(setPhrases)
      .catch(() => undefined)
    return () => request.abort()
  }, [])

  useEffect(() => () => stream?.getTracks().forEach(track => track.stop()), [stream])

  useEffect(() => {
    if (videoRef.current) videoRef.current.srcObject = stream
  }, [stream, mode])

  async function openCamera(facingMode: 'user' | 'environment' = 'user') {
    try {
      stream?.getTracks().forEach(track => track.stop())
      const next = await navigator.mediaDevices.getUserMedia({
        video: { facingMode, width: { ideal: 720 }, height: { ideal: 720 } }, audio: false,
      })
      setStream(next)
      setMessage('Camera đã sẵn sàng. Giữ hai tay và phần thân trên trong khung.')
    } catch {
      setMessage('Không mở được camera. Hãy cấp quyền camera hoặc dùng ô nhập tay bên dưới.')
    }
  }

  function startRecording() {
    if (!stream) return setMessage('Bạn cần mở camera trước.')
    const type = MediaRecorder.isTypeSupported('video/webm;codecs=vp9') ? 'video/webm;codecs=vp9' : 'video/webm'
    const recorder = new MediaRecorder(stream, { mimeType: type })
    chunksRef.current = []
    recorder.ondataavailable = event => event.data.size && chunksRef.current.push(event.data)
    recorder.onstop = () => void submitClip(new Blob(chunksRef.current, { type: recorder.mimeType }))
    recorder.start(200)
    recorderRef.current = recorder
    startedAtRef.current = performance.now()
    setRecording(true)
    setDraft('')
    setConfidence(null)
    setMessage('Đang ghi… biểu diễn một ký hiệu rồi bấm Kết thúc.')
  }

  function stopRecording() {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
    setRecording(false)
  }

  async function submitClip(blob: Blob) {
    const duration = Math.max(0.1, (performance.now() - startedAtRef.current) / 1000)
    if (duration > 8) {
      setMessage('Clip dài quá 8 giây. Hãy biểu diễn lại một ký hiệu ngắn.')
      return
    }
    setBusy(true)
    setMessage('Đang gửi clip và chờ nhận diện…')
    try {
      const result = await uploadSign(blob, duration)
      setConfidence(result.confidence)
      if (result.status === 'recognized' || result.status === 'uncertain') {
        setDraft(result.display_text || result.label || '')
      }
      setMessage(result.message)
    } catch (error) {
      setMessage(error instanceof Error ? error.message : 'Không thể nhận diện clip.')
    } finally {
      setBusy(false)
    }
  }

  async function persistTurn(turn: Turn) {
    if (!saveEnabled || !user) return
    try {
      let id = conversationId
      if (!id) {
        const created = await api<{ id: number }>('/conversations', {
          method: 'POST', body: JSON.stringify({ title: 'Cuộc trò chuyện mới', save_enabled: true }),
        })
        id = created.id
        setConversationId(id)
      }
      await saveTurn(id, turn)
    } catch {
      setMessage('Lượt nói vẫn hiển thị nhưng chưa lưu được vào lịch sử.')
    }
  }

  function addTurn(text: string, source: TurnSource) {
    const clean = text.trim()
    if (!clean) return
    const turn: Turn = { source, final_text: clean, confidence }
    setTurns(current => [...current, turn])
    void persistTurn(turn)
    setDraft('')
    setConfidence(null)
  }

  function speak(text: string) {
    if (!speakVietnamese(text)) setMessage('Trình duyệt chưa hỗ trợ phát giọng nói.')
  }

  function startSpeech() {
    const SpeechRecognition = (window as unknown as { webkitSpeechRecognition?: new () => {
      lang: string; interimResults: boolean; continuous: boolean
      onresult: (event: { results: ArrayLike<{ 0: { transcript: string }; isFinal: boolean }> }) => void
      onerror: () => void; onend: () => void; start: () => void; stop: () => void
    } }).webkitSpeechRecognition
    if (!SpeechRecognition) {
      setMessage('Trình duyệt chưa hỗ trợ nhận dạng giọng nói. Vui lòng nhập nội dung bằng bàn phím.')
      return
    }
    const recognition = new SpeechRecognition()
    recognition.lang = 'vi-VN'
    recognition.interimResults = true
    recognition.continuous = true
    recognition.onresult = event => {
      let text = ''
      for (let index = 0; index < event.results.length; index += 1) text += event.results[index][0].transcript
      setDraft(text)
    }
    recognition.onerror = () => setMessage('Micro hoặc dịch vụ nhận dạng giọng nói đang không hoạt động.')
    recognition.onend = () => setListening(false)
    recognition.start()
    recognitionRef.current = recognition
    setListening(true)
    setMessage('Đang nghe… phụ đề sẽ xuất hiện trong ô văn bản.')
  }

  function stopAllMedia() {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
    recognitionRef.current?.stop()
    stream?.getTracks().forEach(track => track.stop())
    setStream(null)
    setListening(false)
    window.speechSynthesis.cancel()
    setMessage('Camera, micro và âm thanh đã dừng.')
  }

  return (
    <div className="page-width communicate-page">
      <div className="page-heading">
        <div><p className="eyebrow">Cùng một thiết bị</p><h1>Giao tiếp hai chiều</h1></div>
        <label className="save-toggle">
          <input type="checkbox" checked={saveEnabled} disabled={!user} onChange={event => setSaveEnabled(event.target.checked)} />
          Lưu lịch sử {user ? '' : '(cần đăng nhập)'}
        </label>
      </div>

      <div className="mode-tabs" role="tablist" aria-label="Chọn cách giao tiếp">
        <button role="tab" aria-selected={mode === 'sign'} onClick={() => setMode('sign')}>🤟 Ký hiệu → Lời nói</button>
        <button role="tab" aria-selected={mode === 'speech'} onClick={() => setMode('speech')}>🎙️ Lời nói → Phụ đề</button>
      </div>

      <StatusBanner tone={message.includes('Không') || message.includes('chưa') ? 'warning' : 'info'}>{message}</StatusBanner>

      <div className="workspace-grid">
        <section className="capture-panel" aria-label={mode === 'sign' ? 'Ghi hình ký hiệu' : 'Thu giọng nói'}>
          {mode === 'sign' ? (
            <>
              <div className="camera-frame">
                {stream ? <video ref={videoRef} autoPlay muted playsInline /> : <div className="camera-placeholder"><span>📷</span><p>Camera chưa bật</p></div>}
                <div className="guide-frame" aria-hidden="true"><span>Đặt phần thân trên ở đây</span></div>
                {recording && <span className="recording-badge">● Đang ghi</span>}
              </div>
              <div className="button-row centered">
                {!stream && <button className="button secondary" onClick={() => openCamera('user')}>Mở camera</button>}
                {stream && !recording && <button className="button primary" onClick={startRecording} disabled={busy}>Bắt đầu ký hiệu</button>}
                {recording && <button className="button danger" onClick={stopRecording}>Kết thúc</button>}
                {stream && !recording && <button className="button ghost" onClick={() => openCamera('environment')}>Đổi camera</button>}
              </div>
            </>
          ) : (
            <div className="speech-capture">
              <div className={`mic-orb ${listening ? 'active' : ''}`} aria-hidden="true">🎙️</div>
              <h2>{listening ? 'Đang nghe bạn nói…' : 'Sẵn sàng tạo phụ đề'}</h2>
              <p>Nói rõ, từng câu ngắn. Bạn có thể sửa phụ đề trước khi thêm vào cuộc trò chuyện.</p>
              <div className="button-row centered">
                {!listening ? <button className="button primary" onClick={startSpeech}>Bắt đầu nghe</button> : <button className="button danger" onClick={() => recognitionRef.current?.stop()}>Dừng nghe</button>}
              </div>
            </div>
          )}

          <div className="result-editor">
            <label htmlFor="result-text">{mode === 'sign' ? 'Nội dung sau nhận diện (hãy kiểm tra)' : 'Phụ đề / nội dung nhập tay'}</label>
            <textarea id="result-text" value={draft} onChange={event => setDraft(event.target.value)} rows={3} placeholder="Bạn luôn có thể nhập nội dung tại đây…" />
            {confidence !== null && <p className="confidence">Độ tin cậy mô hình: {Math.round(confidence * 100)}%</p>}
            <div className="button-row">
              <button className="button primary" disabled={!draft.trim()} onClick={() => addTurn(draft, mode === 'sign' ? 'sign' : (listening ? 'speech' : 'typed'))}>Xác nhận</button>
              {mode === 'sign' && <button className="button secondary" disabled={!draft.trim()} onClick={() => speak(draft)}>Phát giọng nói</button>}
              <button className="button ghost" onClick={() => { setDraft(''); window.speechSynthesis.cancel() }}>Xóa / dừng đọc</button>
            </div>
          </div>
        </section>

        <aside className="conversation-panel">
          <div className="panel-title"><div><p className="eyebrow">Theo lượt</p><h2>Cuộc trò chuyện</h2></div><button className="text-button" onClick={() => setTurns([])}>Xóa màn hình</button></div>
          <div className="turn-list" aria-live="polite">
            {turns.length === 0 && <div className="empty-state"><span>💬</span><p>Các lượt giao tiếp sẽ xuất hiện ở đây.</p></div>}
            {turns.map((turn, index) => (
              <article className={`turn ${turn.source === 'sign' || turn.source === 'quick_phrase' ? 'from-sign' : 'from-speech'}`} key={`${turn.final_text}-${index}`}>
                <small>{turn.source === 'sign' ? 'Từ ký hiệu' : turn.source === 'quick_phrase' ? 'Câu nhanh' : 'Từ lời nói / nhập tay'}</small>
                <p>{turn.final_text}</p>
                <button className="speak-button" onClick={() => speak(turn.final_text)} aria-label={`Đọc: ${turn.final_text}`}>🔊</button>
              </article>
            ))}
          </div>
        </aside>
      </div>

      {!!phrases.length && <section className="quick-phrases">
        <div><p className="eyebrow">Chạm để dùng ngay</p><h2>Câu giao tiếp nhanh</h2></div>
        <div className="phrase-list">{phrases.map(phrase => <button key={phrase.id} onClick={() => {
          addTurn(phrase.display_text, 'quick_phrase')
          speak(phrase.display_text)
        }}>{phrase.display_text}</button>)}</div>
      </section>}

      <button className="button danger stop-session" onClick={stopAllMedia}>Dừng camera, micro và kết thúc phiên</button>
    </div>
  )
}

