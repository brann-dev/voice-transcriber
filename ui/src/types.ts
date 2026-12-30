export interface HardwareInfo {
  os: string
  platform_tag: string
  arch: string
  cpu_cores: number
  ram_gb: number
  backend: 'cuda' | 'metal' | 'cpu'
  tier: 'gpu_full' | 'gpu_compact' | 'cpu_light'
  gpu_label: string
  vram_gb: number
  llama_server: string
  /** The small program that runs TinyASR, part of the app itself; '' in a copy that came without it. */
  tinyasr: string
  ffmpeg: string
  diarize_runtime: { available: boolean; source: 'app' | 'bundled' | ''; missing: string[] }
  windows_loopback_ready: boolean
  data_dir: string
}

export interface ModelItem {
  id: string
  kind: 'asr' | 'llm' | 'diarize'
  family: 'cohere' | 'qwen_asr' | 'tinyasr' | 'llm' | 'nemotron_diarize'
  name: string
  tagline: string
  repo_id: string
  size_gb: number
  min_vram_gb: number
  languages: string
  license: string
  supports_clean: boolean
  supports_language_pin: boolean
  supports_context_prompt: boolean
  /** The languages a TinyASR pack writes, as [code, name]; empty for every other model. */
  language_options: [string, string][]
  installed: boolean
  recommended: boolean
}

export interface AppSettings {
  asr_model: string
  llm_model: string
  clean_mode: boolean
  language: string
  context_prompt: string
  listen_mode: 'both' | 'speakers' | 'mic'
  diarize: boolean
  keep_audio: boolean
  mic_device: string
  speaker_device: string
  my_name: string
}

export interface AudioDevice {
  id: string
  label: string
}

export interface DevicesInfo {
  mics: AudioDevice[]
  speakers: AudioDevice[]
  note?: string
}

export interface DownloadState {
  active: boolean
  target: string
  label: string
  phase: 'idle' | 'downloading' | 'extracting' | 'installing' | 'done' | 'error' | 'cancelled'
  file: string
  downloaded: number
  total: number
  percent: number
  indeterminate: boolean
  message: string
  error: string
  queue: { target: string; label: string }[]
  batch_done: number
  batch_total: number
  updated: number
}

export interface QuickItem {
  target: string
  label: string
  detail: string
  size_gb: number
  done: boolean
}

export interface QuickSetup {
  ready: boolean
  items: QuickItem[]
  optional: (QuickItem & { suggested: boolean })[]
  total_gb: number
}

export interface TranscriptLine {
  time: string
  who: string
  text: string
}

/** Loudness for the meters, 0 to 1; null when that source is not in use. */
export interface Levels {
  mic: number | null
  speakers: number | null
}

export interface LiveSession {
  id: number
  kind: 'live' | 'file'
  phase: 'starting' | 'listening' | 'stopping' | 'done' | 'error'
  about: string
  began: number
  seconds: number
  file: string
  transcript: string
  title: string
  count: number
  from: number
  lines: TranscriptLine[]
  messages: string[]
  error: string
  pending: number
  audio_seconds: number
  total_seconds: number
  levels: Levels
}

export interface MeetingSummary {
  file: string
  title: string
  lines: number
  people: string[]
  notes: boolean
  summary: boolean
  audio: boolean
  changed: number
  when: string
}

export interface OpenedMeeting {
  file: string
  path: string
  title: string
  lines: TranscriptLine[]
  sections: Record<string, string>
  people: string[]
  audio: boolean
}

export interface AppStateSnapshot {
  version: string
  can_quit: boolean
  hardware: HardwareInfo
  catalog: ModelItem[]
  quick_setup: QuickSetup
  settings: AppSettings
  devices: DevicesInfo
  download: DownloadState
  live: LiveSession | null
  meetings: MeetingSummary[]
  voices: string[]
  notes_prompt: string
  busy: string
}

export interface RamMetric {
  used_gb: number
  total_gb: number
  free_gb: number
  percent: number
}

export interface GpuMetric {
  index: number
  name: string
  used_gb: number
  total_gb: number
  free_gb: number
  percent: number
  util_pct: number | null
  temp_c: number | null
}

export interface SystemMetrics {
  ram: RamMetric
  gpus: GpuMetric[]
  backend: 'cuda' | 'metal' | 'cpu'
  models_bytes: number
  disk_free_bytes: number
  engine_status: string
}

export type TabId = 'record' | 'history' | 'setup' | 'settings'
