import { useEffect, useRef, useState, type FormEvent } from 'react'
import { api } from '../services/api'
import { samplePosterUrl, sampleVideoUrl } from '../services/vocabulary'
import type { Vocabulary } from '../types'

type Props = {
  item: Vocabulary | null
  quick: boolean
  close: () => void
  saved: (item: Vocabulary) => void
}

export function VocabularyEditor({ item, quick, close, saved }: Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const [label, setLabel] = useState(item?.label ?? '')
  const [name, setName] = useState(item?.display_text ?? '')
  const [description, setDescription] = useState(item?.description ?? '')
  const [region, setRegion] = useState(item?.region ?? '')
  const [steps, setSteps] = useState(item?.practice_steps?.join('\n') ?? '')
  const [url, setUrl] = useState(item?.video_url ?? '')
  const [visible, setVisible] = useState(item?.is_active ?? true)
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const kind = quick ? 'câu nhanh' : 'ký hiệu'

  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal()
  }, [])

  useEffect(() => {
    if (!file) {
      setPreview('')
      return
    }
    const objectUrl = URL.createObjectURL(file)
    setPreview(objectUrl)
    return () => URL.revokeObjectURL(objectUrl)
  }, [file])

  function clearFile() {
    setFile(null)
    if (fileInput.current) fileInput.current.value = ''
  }

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    const text = name.trim()
    const code = label.trim()
    if (!text || !code) {
      setError('Nhập tên hiển thị và nhãn kỹ thuật.')
      return
    }
    const changes = {
      label: code,
      display_text: text,
      description: description.trim(),
      region: region.trim() || null,
      is_quick_phrase: quick,
      is_active: visible,
      video_url: file ? null : url.trim() || null,
      ...(steps !== (item?.practice_steps?.join('\n') ?? '') && {
        practice_steps: steps.split('\n').map(step => step.trim()).filter(Boolean),
      }),
    }
    const body = new FormData()
    body.append('metadata', JSON.stringify(changes))
    if (item) body.append('item_id', String(item.id))
    if (file) body.append('video', file)
    setError('')
    setBusy(true)
    try {
      saved(await api<Vocabulary>('/admin/vocabulary/save', { method: 'POST', body }))
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : 'Không lưu được mục từ.')
    } finally {
      setBusy(false)
    }
  }

  const currentUrl = url.trim()
  const currentVideo = /^(https?:\/\/|\/vocabulary\/media\/)/.test(currentUrl)
    ? sampleVideoUrl(currentUrl) : undefined
  const video = preview || currentVideo

  return (
    <dialog ref={dialog} className="vocabulary-editor" aria-labelledby="vocabulary-editor-title"
      onClose={close} onCancel={event => { if (busy) event.preventDefault() }}>
      <form onSubmit={event => void save(event)}>
        <div className="vocabulary-editor-heading">
          <h2 id="vocabulary-editor-title">{item ? `Sửa ${kind}` : `Thêm ${kind}`}</h2>
          <button type="button" className="button small ghost" disabled={busy}
            onClick={() => dialog.current?.close()}>Đóng</button>
        </div>
        <fieldset className="vocabulary-editor-fields" disabled={busy}>
          <div className="vocabulary-editor-text">
            <label>Tên hiển thị
              <input required maxLength={255} value={name} onChange={event => setName(event.target.value)} />
            </label>
            <label>Nhãn kỹ thuật
              <input required maxLength={100} value={label} readOnly={item?.practice_supported}
                onChange={event => setLabel(event.target.value)} />
            </label>
            {item?.practice_supported && <small className="field-hint">Nhãn cố định để liên kết với bài luyện tập PTIT.</small>}
            <label>Mô tả
              <textarea rows={3} maxLength={4000} value={description}
                onChange={event => setDescription(event.target.value)} />
            </label>
            <label>Vùng miền
              <input maxLength={50} value={region} onChange={event => setRegion(event.target.value)} />
            </label>
            <label>Các bước hướng dẫn
              <textarea rows={5} value={steps} onChange={event => setSteps(event.target.value)}
                placeholder="Mỗi dòng là một bước" />
            </label>
            <label className="admin-visibility-toggle">
              <input type="checkbox" checked={visible} onChange={event => setVisible(event.target.checked)} />
              Hiển thị cho người dùng
            </label>
          </div>
          <div className="vocabulary-editor-media">
            <h3>Video mẫu</h3>
            {video ? (
              <video key={video} src={video} poster={preview ? undefined : samplePosterUrl(currentUrl)}
                controls playsInline preload={preview ? 'metadata' : 'none'}
                aria-label={preview ? 'Video mới đã chọn' : 'Video mẫu'} />
            ) : <p className="editor-media-empty">Chưa có video mẫu</p>}
            <label>Tải video lên
              <input ref={fileInput} type="file" accept=".mp4,.webm,.mov,video/mp4,video/webm,video/quicktime"
                onChange={event => setFile(event.target.files?.[0] ?? null)} />
            </label>
            {file && <button type="button" className="text-button" onClick={clearFile}>Bỏ tệp đã chọn</button>}
            <label>Hoặc dùng đường dẫn video
              <input value={url} disabled={!!file} maxLength={500} placeholder="https://..."
                onChange={event => setUrl(event.target.value)} />
            </label>
            {(url || file) && <button type="button" className="button small ghost"
              onClick={() => { clearFile(); setUrl('') }}>Gỡ video khi lưu</button>}
          </div>
        </fieldset>
        {error && <p role="alert" className="error-text">{error}</p>}
        <div className="vocabulary-editor-actions">
          <button type="button" className="button ghost" disabled={busy}
            onClick={() => dialog.current?.close()}>Hủy</button>
          <button type="submit" className="button primary" disabled={busy}>
            {busy ? (file ? 'Đang tải và lưu…' : 'Đang lưu…') : 'Lưu mục từ'}
          </button>
        </div>
      </form>
    </dialog>
  )
}
