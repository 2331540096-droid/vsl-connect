import { useEffect, useRef, useState } from 'react'
import { SignPractice } from '../components/SignPractice'
import { Link } from '../context/RouterContext'
import { api } from '../services/api'
import { foldVocabularyText, samplePosterUrl, sampleVideoUrl, vocabularyAlphabet } from '../services/vocabulary'
import type { Vocabulary } from '../types'

const PAGE_SIZE = 12
const datasetSource = 'https://huggingface.co/datasets/star092304/ViSignLanguage-Video'
const licenseUrl = 'https://creativecommons.org/licenses/by/4.0/deed.vi'

function SignSteps({ steps }: { steps: string[] }) {
  return <ol>{steps.map((step, index) => <li key={index}>{step}</li>)}</ol>
}

function SignPreview({ item, close }: { item: Vocabulary; close: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  const video = useRef<HTMLVideoElement>(null)
  const [videoError, setVideoError] = useState(false)
  const [slow, setSlow] = useState(false)
  const [practicing, setPracticing] = useState(false)
  const canPractice = item.practice_supported ?? Boolean(item.practice_steps?.length)

  useEffect(() => {
    const element = dialog.current
    if (element && !element.open) element.showModal()
  }, [])

  return (
    <dialog ref={dialog} className="dictionary-preview" aria-labelledby="sign-title" onClose={close}>
      <div className="dictionary-preview-heading">
        <h2 id="sign-title">{item.display_text}</h2>
        <button className="button small ghost" onClick={() => dialog.current?.close()}>Đóng</button>
      </div>
      {item.video_url && <video
        ref={video}
        src={sampleVideoUrl(item.video_url)}
        poster={samplePosterUrl(item.video_url)}
        aria-label={`Video ký hiệu ${item.display_text}`}
        controls
        playsInline
        muted
        autoPlay
        onError={() => setVideoError(true)}
      />}
      {item.video_url && <div className="dictionary-preview-actions">
        <button
          className="button small secondary"
          aria-pressed={slow}
          disabled={videoError}
          onClick={() => {
            const player = video.current
            if (player) {
              player.playbackRate = slow ? 1 : 0.65
              if (player.ended) player.currentTime = 0
              if (player.paused) void player.play().catch(() => undefined)
            }
            setSlow(!slow)
          }}
        >
          Phát chậm
        </button>
        {item.video_url.startsWith('/vocabulary/media/ptit-') && <small>Mẫu PTIT</small>}
      </div>}
      {videoError && <p className="error-text" role="alert">Không phát được video mẫu.</p>}
      {item.description && <p>{item.description}</p>}
      {!!item.practice_steps?.length && (
        <section className="dictionary-guide" aria-labelledby="guide-title">
          <h3 id="guide-title">Cách thực hiện</h3>
          <SignSteps steps={item.practice_steps} />
        </section>
      )}
      {canPractice && (
        <div className="dictionary-guide">
          <button className="button primary" aria-expanded={practicing}
            onClick={() => {
              video.current?.pause()
              setPracticing(!practicing)
            }}>
            {practicing ? 'Đóng phần luyện tập' : 'Tập ký hiệu'}
          </button>
          {practicing && <SignPractice label={item.label} name={item.display_text} />}
        </div>
      )}
    </dialog>
  )
}

export function DictionaryPage() {
  const [query, setQuery] = useState('')
  const [items, setItems] = useState<Vocabulary[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [limit, setLimit] = useState(PAGE_SIZE)
  const [selected, setSelected] = useState<Vocabulary | null>(null)
  const search = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const request = new AbortController()
    api<Vocabulary[]>('/vocabulary?kind=sign', { signal: request.signal })
      .then(rows => setItems(rows.sort((a, b) => vocabularyAlphabet.compare(a.display_text, b.display_text))))
      .catch(error => {
        if (!request.signal.aborted) setError(error.message)
      })
      .finally(() => {
        if (!request.signal.aborted) setLoading(false)
      })
    return () => request.abort()
  }, [])

  const term = foldVocabularyText(query)
  const matches = items.filter(item => foldVocabularyText(`${item.display_text} ${item.label}`).includes(term))

  return (
    <div className="page-width standard-page dictionary-page">
      <div className="page-heading">
        <h1>Từ điển ký hiệu</h1>
        <Link className="button ghost" to="/quick-phrases">Câu giao tiếp nhanh</Link>
      </div>
      <div className="dictionary-toolbar">
        <label htmlFor="sign-search">Tìm ký hiệu</label>
        <div className="dictionary-search">
          <input
            ref={search}
            id="sign-search"
            type="search"
            value={query}
            onChange={event => {
              setQuery(event.target.value)
              setLimit(PAGE_SIZE)
            }}
            placeholder="Ví dụ: xe đạp, cảm ơn, xin lỗi"
          />
          {query && <button className="text-button" onClick={() => {
            setQuery('')
            setLimit(PAGE_SIZE)
            search.current?.focus()
          }}>Xóa</button>}
        </div>
      </div>
      <div className="dictionary-meta">
        <p role="status">
          {loading ? 'Đang tải từ điển…' : !error && (
            term ? `${matches.length} kết quả` : `${items.length} ký hiệu`
          )}
        </p>
        <p>
          Nguồn video mẫu PTIT.{' '}
          <a href={datasetSource} target="_blank" rel="noreferrer">Nguồn PTIT AI Challenge</a>
          {' · '}
          <a href={licenseUrl} target="_blank" rel="noreferrer">CC BY 4.0</a>
        </p>
      </div>
      {error && <p className="error-text" role="alert">Không tải được từ điển. {error}</p>}
      {!loading && !error && matches.length === 0 && (
        <div className="empty-state card">
          <p>{query ? `Không tìm thấy ký hiệu cho “${query}”.` : 'Chưa có ký hiệu trong từ điển.'}</p>
        </div>
      )}
      <div className="dictionary-grid">
        {matches.slice(0, limit).map(item => (
          <article className="dictionary-card" key={item.id}>
            <div className="dictionary-card-media">
              {samplePosterUrl(item.video_url) && <img src={samplePosterUrl(item.video_url)} alt="" loading="lazy" />}
              {(item.video_url || item.practice_steps?.length || item.practice_supported) ? (
                <button
                  className="dictionary-play"
                  aria-label={`Xem ký hiệu ${item.display_text}`}
                  onClick={() => setSelected(item)}
                >
                  <span aria-hidden="true">▶</span>
                </button>
              ) : <p>Chưa có video mẫu</p>}
            </div>
            <div className="dictionary-card-info">
              <h2>{item.display_text}</h2>
              {item.region && <small>{item.region}</small>}
              {item.description && <p>{item.description}</p>}
              {term && matches.length === 1 && !!item.practice_steps?.length && (
                <div className="dictionary-guide">
                  <h3>Cách thực hiện</h3>
                  <SignSteps steps={item.practice_steps} />
                  <button className="button secondary" onClick={() => setSelected(item)}>
                    Xem video và tập
                  </button>
                </div>
              )}
            </div>
          </article>
        ))}
      </div>
      {limit < matches.length && (
        <div className="dictionary-more">
          <button className="button secondary" onClick={() => setLimit(limit + PAGE_SIZE)}>
            Xem thêm ký hiệu
          </button>
        </div>
      )}
      {selected && <SignPreview item={selected} close={() => setSelected(null)} />}
    </div>
  )
}
