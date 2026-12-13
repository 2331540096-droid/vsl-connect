import { useEffect, useState } from 'react'
import { Link } from '../context/RouterContext'
import { api } from '../services/api'
import { speakVietnamese } from '../services/speech'
import { samplePosterUrl, sampleVideoUrl } from '../services/vocabulary'
import type { Vocabulary } from '../types'

export function QuickPhrasesPage() {
  const [phrases, setPhrases] = useState<Vocabulary[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [display, setDisplay] = useState('')

  useEffect(() => {
    const request = new AbortController()
    api<Vocabulary[]>('/vocabulary?quick_only=true', { signal: request.signal })
      .then(setPhrases)
      .catch(error => {
        if (!request.signal.aborted) setError(error.message)
      })
      .finally(() => {
        if (!request.signal.aborted) setLoading(false)
      })
    return () => request.abort()
  }, [])

  function speak(text: string) {
    setDisplay(text)
    if (!speakVietnamese(text)) setError('Trình duyệt chưa hỗ trợ phát giọng nói.')
  }

  return (
    <div className="page-width standard-page">
      <div className="page-heading">
        <h1>Câu giao tiếp nhanh</h1>
        <Link className="button ghost" to="/dictionary">Mở từ điển</Link>
      </div>
      {loading && <p role="status">Đang tải các câu giao tiếp…</p>}
      {error && <p className="error-text" role="alert">{error}</p>}
      {display && <p className="quick-phrase-display" role="status">{display}</p>}
      {!loading && !error && !phrases.length && <p>Chưa có câu giao tiếp nhanh.</p>}
      <div className="phrase-card-grid">
        {phrases.map(phrase => (
          <article className="card phrase-card" key={phrase.id}>
            <h2>{phrase.display_text}</h2>
            {phrase.description && <p>{phrase.description}</p>}
            {phrase.video_url && (
              <video className="phrase-sample"
                aria-label={`Video mẫu ${phrase.display_text}`}
                src={sampleVideoUrl(phrase.video_url)}
                poster={samplePosterUrl(phrase.video_url)}
                controls
                playsInline
                preload="none"
              />
            )}
            {!!phrase.practice_steps?.length && (
              <details>
                <summary>Hướng dẫn</summary>
                <ol>{phrase.practice_steps.map((step, index) => <li key={index}>{step}</li>)}</ol>
              </details>
            )}
            <div className="button-row">
              <button className="button small ghost" onClick={() => setDisplay(phrase.display_text)}>
                Hiện chữ lớn
              </button>
              <button className="button small secondary" onClick={() => speak(phrase.display_text)}>
                Đọc câu
              </button>
            </div>
          </article>
        ))}
      </div>
    </div>
  )
}
