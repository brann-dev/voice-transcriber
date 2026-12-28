import type {
  AppSettings,
  AppStateSnapshot,
  DevicesInfo,
  DownloadState,
  LiveSession,
  MeetingSummary,
  OpenedMeeting,
  SystemMetrics,
} from './types'

/** The app itself does not answer: it was closed, or the computer was asleep. */
export class OfflineError extends Error {
  constructor() {
    super('Voice Transcriber is not running. Start it again from your apps, then try once more.')
    this.name = 'OfflineError'
  }
}

/** The user stopped an upload: nothing went wrong. */
export class UploadCancelled extends Error {}

async function req<T>(path: string, body?: unknown): Promise<T> {
  const init: RequestInit =
    body === undefined
      ? { headers: { 'X-VT': '1' } }
      : {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-VT': '1' },
          body: JSON.stringify(body),
        }
  let res: Response
  try {
    res = await fetch(path, init)
  } catch {
    throw new OfflineError()
  }
  const data = (await res.json().catch(() => ({ error: 'Voice Transcriber gave an answer this page cannot read.' }))) as T & {
    error?: string
  }
  if (!res.ok) throw new Error(data.error || `The request failed (${res.status}).`)
  return data
}

export interface Upload {
  done: Promise<LiveSession>
  cancel: () => void
}

/** Sends a recording. XMLHttpRequest and not fetch: only it says how much has been sent. */
function uploadFile(file: File, opts: Partial<AppSettings>, onProgress: (sent: number, total: number) => void): Upload {
  const qs = new URLSearchParams({
    asr_model: opts.asr_model || '',
    clean_mode: opts.clean_mode ? '1' : '0',
    language: opts.language || '',
    context_prompt: opts.context_prompt || '',
    diarize: opts.diarize ? '1' : '0',
    keep_audio: opts.keep_audio ? '1' : '0',
  })
  const xhr = new XMLHttpRequest()
  const done = new Promise<LiveSession>((resolve, reject) => {
    xhr.upload.onprogress = (e) => onProgress(e.loaded, e.lengthComputable ? e.total : file.size)
    xhr.onload = () => {
      let data: (LiveSession & { error?: string }) | null = null
      try {
        data = JSON.parse(xhr.responseText) as LiveSession & { error?: string }
      } catch {
        /* answered below */
      }
      if (xhr.status >= 200 && xhr.status < 300 && data) resolve(data)
      else reject(new Error(data?.error || 'The recording could not be opened.'))
    }
    xhr.onerror = () => reject(new Error('The recording could not be sent to Voice Transcriber. Try once more.'))
    xhr.onabort = () => reject(new UploadCancelled())
    xhr.open('POST', `/api/session/upload?${qs.toString()}`)
    xhr.setRequestHeader('X-VT', '1')
    xhr.setRequestHeader('X-VT-Filename', encodeURIComponent(file.name))
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')
    xhr.send(file)
  })
  return { done, cancel: () => xhr.abort() }
}

export const api = {
  state: () => req<AppStateSnapshot>('/api/state'),
  metrics: () => req<SystemMetrics>('/api/metrics'),
  refreshDevices: () => req<DevicesInfo>('/api/devices?refresh=1'),
  meetings: (q = '') => req<MeetingSummary[]>(`/api/meetings?q=${encodeURIComponent(q)}`),
  meeting: (file: string) => req<OpenedMeeting>(`/api/meeting?file=${encodeURIComponent(file)}`),
  startSession: (opts: Partial<AppSettings> & { file_path?: string }) => req<LiveSession>('/api/session/start', opts),
  stopSession: () => req<LiveSession>('/api/session/stop', {}),
  uploadFile,
  renameSpeakers: (file: string, names: Record<string, string>) =>
    req<{ changed: Record<string, number> }>('/api/meeting/rename', { file, names }),
  renameTitle: (file: string, title: string) => req<{ title: string }>('/api/meeting/title', { file, title }),
  summarize: (file: string, llm_model: string) => req<{ text: string }>('/api/meeting/summarize', { file, llm_model }),
  notes: (file: string, llm_model: string) => req<{ text: string }>('/api/meeting/notes', { file, llm_model }),
  saveVoices: (file: string) => req<{ messages: string[]; voices: string[] }>('/api/meeting/save-voices', { file }),
  deleteMeeting: (file: string) => req<{ deleted: string }>('/api/meeting/delete', { file }),
  quickSetup: (include: string[]) => req<DownloadState>('/api/setup/quick', { include }),
  downloadModel: (model_id: string) => req<DownloadState>('/api/models/download', { model_id }),
  deleteModel: (model_id: string) => req<{ ok: boolean }>('/api/models/delete', { model_id }),
  installRuntime: (runtime: 'llama-server' | 'ffmpeg') => req<DownloadState>('/api/runtime/install', { runtime }),
  cancelDownload: () => req<{ cancelled: boolean }>('/api/download/cancel', {}),
  saveSettings: (updates: Partial<AppSettings> & { notes_prompt?: string }) =>
    req<{ settings: AppSettings; notes_prompt: string }>('/api/settings', updates),
  deleteVoice: (name: string) => req<{ voices: string[] }>('/api/voices/delete', { name }),
  openFolder: (which: 'meetings' | 'models') => req<{ opened: boolean; path: string }>('/api/open-folder', { which }),
  quit: () => req<{ ok: boolean; finishing?: boolean }>('/api/quit', {}),
}
