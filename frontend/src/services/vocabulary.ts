import { API_URL } from './api'

const mediaPath = '/vocabulary/media/'
export const vocabularyAlphabet = new Intl.Collator('vi')

export function foldVocabularyText(text: string) {
  return text.toLocaleLowerCase('vi').normalize('NFD').replace(/\p{M}/gu, '').replace(/đ/g, 'd').trim()
}

export function sampleVideoUrl(path: string | null | undefined) {
  if (!path) return undefined
  if (!path.startsWith(mediaPath)) return path
  const revision = path.startsWith(`${mediaPath}ptit-`) ? '?v=2' : ''
  return `${API_URL.replace(/\/$/, '')}${path}${revision}`
}

export function samplePosterUrl(path: string | null | undefined) {
  return path?.startsWith(mediaPath)
    ? sampleVideoUrl(path)?.replace(/\.mp4(?=\?|$)/, '.jpg')
    : undefined
}
