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
  ffmpeg: string
  diarize_runtime: { available: boolean; missing: string[] }
  windows_loopback_ready: boolean
  data_dir: string
}

export interface ModelItem {
  id: string
  kind: 'asr' | 'llm' | 'diarize'
  family: 'cohere' | 'qwen_asr' | 'llm' | 'nemotron_diarize'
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
  phase: 'idle' | 'downloading' | 'extracting' | 'done' | 'error' | 'cancelled'
  file: string
  downloaded: number
  total: number
  percent: number
  message: string
  error: string
  updated: number
}

export interface TranscriptLine {
  time: string
  who: string
  text: string
}

export interface LiveSession {
  id: number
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
  hardware: HardwareInfo
  catalog: ModelItem[]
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
