import type { PracticeResult, RecognitionResult, Turn, User } from '../types'

export const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api/v1'

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
  }
}

export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const token = localStorage.getItem('access_token')
  const headers = new Headers(options.headers)
  if (!(options.body instanceof FormData) && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }
  if (token) headers.set('Authorization', `Bearer ${token}`)
  const response = await fetch(`${API_URL}${path}`, { ...options, headers })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    const detail = body?.detail
    const message = typeof detail === 'string' ? detail : Array.isArray(detail) ? detail[0]?.msg : null
    throw new ApiError(response.status, message || 'Không thể kết nối máy chủ.')
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export async function login(email: string, password: string) {
  const form = new URLSearchParams({ username: email, password })
  const response = await fetch(`${API_URL}/auth/token`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
    body: form,
  })
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw new ApiError(response.status, body?.detail || 'Đăng nhập thất bại.')
  }
  return response.json() as Promise<{ access_token: string; user: User }>
}

function signForm(blob: Blob, durationSeconds: number) {
  const data = new FormData()
  const extension = blob.type.includes('mp4') ? 'mp4' : 'webm'
  data.append('video', blob, `sign-${Date.now()}.${extension}`)
  data.append('duration_seconds', durationSeconds.toFixed(2))
  return data
}

export async function uploadSign(blob: Blob, durationSeconds: number): Promise<RecognitionResult> {
  return api<RecognitionResult>('/recognition/predict', {
    method: 'POST', body: signForm(blob, durationSeconds),
  })
}

export function practiceSign(blob: Blob, seconds: number, label: string, signal: AbortSignal) {
  const data = signForm(blob, seconds)
  data.append('target_label', label)
  return api<PracticeResult>('/recognition/practice', { method: 'POST', body: data, signal })
}

export async function saveTurn(conversationId: number, turn: Turn): Promise<Turn> {
  return api<Turn>(`/conversations/${conversationId}/turns`, {
    method: 'POST', body: JSON.stringify(turn),
  })
}

