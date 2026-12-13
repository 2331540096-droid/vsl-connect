import { useEffect, useRef, useState } from 'react'
import { practiceSign } from '../services/api'
import type { PracticeResult } from '../types'

const CLIP_SECONDS = 4

export function SignPractice({ label, name }: { label: string; name: string }) {
  const shownVideo = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const timerRef = useRef(0)
  const requestRef = useRef<AbortController | null>(null)
  const active = useRef(false)
  const [stream, setStream] = useState<MediaStream | null>(null)
  const [opening, setOpening] = useState(false)
  const [recording, setRecording] = useState(false)
  const [scoring, setScoring] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState<PracticeResult | null>(null)

  useEffect(() => {
    active.current = true
    return () => {
      active.current = false
      window.clearTimeout(timerRef.current)
      requestRef.current?.abort()
      if (recorderRef.current?.state === 'recording') {
        recorderRef.current.onstop = null
        recorderRef.current.stop()
      }
      streamRef.current?.getTracks().forEach(track => track.stop())
    }
  }, [])

  useEffect(() => {
    if (shownVideo.current) shownVideo.current.srcObject = stream
  }, [stream])

  async function openCamera() {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setError('Trình duyệt cần hỗ trợ camera và ghi hình. Hãy mở trang bằng localhost hoặc HTTPS.')
      return
    }
    setOpening(true)
    try {
      const camera = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 640 } },
        audio: false,
      })
      if (!active.current) {
        camera.getTracks().forEach(track => track.stop())
        return
      }
      streamRef.current = camera
      setStream(camera)
    } catch {
      if (active.current) setError('Không mở được camera. Kiểm tra quyền camera rồi thử lại.')
    } finally {
      if (active.current) setOpening(false)
    }
  }

  function stopRecording() {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop()
  }

  async function send(blob: Blob, seconds: number) {
    if (!blob.size) {
      setError('Không ghi được hình. Hãy thử quay lại.')
      return
    }
    const request = new AbortController()
    requestRef.current = request
    setScoring(true)
    try {
      setResult(await practiceSign(blob, seconds, label, request.signal))
    } catch (reason) {
      if (!request.signal.aborted) {
        setError(reason instanceof Error ? reason.message : 'Không chấm được lượt tập.')
      }
    } finally {
      if (!request.signal.aborted) setScoring(false)
    }
  }

  function record() {
    if (!stream || recorderRef.current?.state === 'recording') return
    setResult(null)
    setError('')
    try {
      const type = ['video/webm;codecs=vp8', 'video/webm', 'video/mp4']
        .find(value => MediaRecorder.isTypeSupported(value))
      if (!type) {
        setError('Trình duyệt này chưa hỗ trợ quay video WebM hoặc MP4.')
        return
      }
      const recorder = new MediaRecorder(stream, { mimeType: type })
      const chunks: Blob[] = []
      const started = performance.now()
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
      recorder.onstop = () => {
        window.clearTimeout(timerRef.current)
        if (!active.current) return
        setRecording(false)
        const seconds = Math.max(0.1, (performance.now() - started) / 1000)
        void send(new Blob(chunks, { type: recorder.mimeType }), seconds)
      }
      recorderRef.current = recorder
      recorder.start()
      setRecording(true)
      timerRef.current = window.setTimeout(stopRecording, CLIP_SECONDS * 1000)
    } catch {
      setError('Không bắt đầu ghi được. Hãy mở lại camera.')
    }
  }

  return (
    <section className="sign-practice" aria-label={`Tập ký hiệu ${name}`}>
      <p>Giữ rõ vai và hai tay trong khung. Làm ký hiệu “{name}” một lần.</p>
      {stream && (
        <video ref={shownVideo} className="practice-camera" autoPlay muted playsInline
          aria-label="Xem trước camera luyện ký hiệu" />
      )}
      <div className="button-row">
        {!stream && (
          <button className="button secondary" disabled={opening} onClick={() => void openCamera()}>
            {opening ? 'Đang mở camera…' : 'Mở camera'}
          </button>
        )}
        {stream && !recording && (
          <button className="button primary" disabled={scoring} onClick={record}>Bắt đầu quay</button>
        )}
        {recording && <button className="button danger" onClick={stopRecording}>Kết thúc và kiểm tra</button>}
      </div>
      {recording && <p role="status">Đang quay, tự dừng sau {CLIP_SECONDS} giây.</p>}
      {scoring && <p role="status">Đang kiểm tra ký hiệu…</p>}
      {error && <p className="error-text" role="alert">{error}</p>}
      {result && <p className={`practice-result ${result.status}`} role="status">{result.message}</p>}
    </section>
  )
}
