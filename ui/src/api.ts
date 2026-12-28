import type { AppSettings, AppStateSnapshot, DevicesInfo, LiveSession, MeetingSummary, OpenedMeeting, SystemMetrics } from './types'

async function req<T>(path: string, body?: unknown): Promise<T> {
  const init: RequestInit =
    body === undefined
      ? { headers: { 'X-VT': '1' } }
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-VT': '1' },
          body: JSON.stringify(body),
        }
  const res = await fetch(path, init)
  const data = (await res.json().catch(() => ({ error: 'Server returned an unreadable response.' }))) as T & { error?: string }
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`)
  return data
}

export const api = {
  state: () => req<AppStateSnapshot>('/api/state'),
  metrics: () => req<SystemMetrics>('/api/metrics'),
  refreshDevices: () => req<DevicesInfo>('/api/devices?refresh=1'),
  meetings: (q = '') => req<MeetingSummary[]>(`/api/meetings?q=${encodeURIComponent(q)}`),
  meeting: (file: string) => req<OpenedMeeting>(`/api/meeting?file=${encodeURIComponent(file)}`),
  startSession: (opts: Partial<AppSettings> & { file_path?: string }) => req<LiveSession>('/api/session/start', opts),
  stopSession: () => req<LiveSession>('/api/session/stop', {}),
  async uploadFile(file: File, opts: Partial<AppSettings>): Promise<LiveSession> {
    const qs = new URLSearchParams({
      asr_model: opts.asr_model || '',
      clean_mode: opts.clean_mode ? '1' : '0',
      language: opts.language || '',
      context_prompt: opts.context_prompt || '',
      diarize: opts.diarize ? '1' : '0',
      keep_audio: opts.keep_audio ? '1' : '0',
    })
    const res = await fetch(`/api/session/upload?${qs.toString()}`, {
      method: 'POST',
      headers: {
        'X-VT': '1',
        'X-VT-Filename': encodeURIComponent(file.name),
        'Content-Type': 'application/octet-stream',
      },
      body: file,
    })
    const data = (await res.json().catch(() => ({ error: 'Upload failed.' }))) as LiveSession & { error?: string }
    if (!res.ok) throw new Error(data.error || 'Upload failed.')
    return data
  },
  renameSpeakers: (file: string, names: Record<string, string>) => req<{ changed: Record<string, number> }>('/api/meeting/rename', { file, names }),
  summarize: (file: string, llm_model: string) => req<{ text: string }>('/api/meeting/summarize', { file, llm_model }),
  notes: (file: string, llm_model: string) => req<{ text: string }>('/api/meeting/notes', { file, llm_model }),
  saveVoices: (file: string) => req<{ messages: string[]; voices: string[] }>('/api/meeting/save-voices', { file }),
  deleteMeeting: (file: string) => req<{ deleted: string }>('/api/meeting/delete', { file }),
  downloadModel: (model_id: string) => req('/api/models/download', { model_id }),
  deleteModel: (model_id: string) => req('/api/models/delete', { model_id }),
  installRuntime: (runtime: 'llama-server' | 'ffmpeg') => req('/api/runtime/install', { runtime }),
  cancelDownload: () => req('/api/download/cancel', {}),
  saveSettings: (updates: Partial<AppSettings> & { notes_prompt?: string }) =>
    req<{ settings: AppSettings; notes_prompt: string }>('/api/settings', updates),
  deleteVoice: (name: string) => req<{ voices: string[] }>('/api/voices/delete', { name }),
  openFolder: (which: 'meetings' | 'models') => req<{ opened: boolean; path: string }>('/api/open-folder', { which }),
}
