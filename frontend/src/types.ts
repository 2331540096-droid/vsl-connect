export type User = {
  id: number
  email: string
  display_name: string
  role: 'user' | 'admin'
  is_active: boolean
}

export type Vocabulary = {
  id: number
  label: string
  display_text: string
  description: string
  region: string | null
  video_url: string | null
  is_quick_phrase: boolean
  is_active: boolean
  practice_steps?: string[]
  practice_supported?: boolean
}

export type PracticeResult = {
  status: 'correct' | 'incorrect' | 'retry' | 'model_unavailable'
  target_label: string
  recognized_label: string | null
  message: string
}

export type TurnSource = 'sign' | 'speech' | 'typed' | 'quick_phrase'

export type Turn = {
  id?: number
  source: TurnSource
  raw_text?: string
  final_text: string
  confidence?: number | null
  model_version?: string | null
  latency_ms?: number | null
  created_at?: string
}

export type Conversation = {
  id: number
  title: string
  save_enabled: boolean
  created_at: string
  updated_at: string
  turns: Turn[]
}

export type RecognitionResult = {
  status: 'recognized' | 'uncertain' | 'rejected' | 'model_unavailable'
  label: string | null
  display_text: string | null
  confidence: number | null
  alternatives: Array<{ label: string; confidence: number }>
  model_version: string | null
  inference_ms: number | null
  message: string
}

