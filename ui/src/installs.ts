import { api } from './api'
import type { DownloadState } from './types'

/** Something the user asked to have installed, in a form that can be asked for again after an error. */
export type Install =
  | { kind: 'quick'; include: string[] }
  | { kind: 'model'; id: string }
  | { kind: 'runtime'; which: 'llama-server' | 'ffmpeg' }

const KEY = 'vt.lastInstall'

export async function startInstall(install: Install): Promise<void> {
  try {
    sessionStorage.setItem(KEY, JSON.stringify(install))
  } catch {
    /* a browser that keeps nothing: "Try again" then works from what failed */
  }
  if (install.kind === 'quick') await api.quickSetup(install.include)
  else if (install.kind === 'model') await api.downloadModel(install.id)
  else await api.installRuntime(install.which)
}

/** What "Try again" should do: the same as last time, or, after a restart of the browser, whatever failed. */
export function installToRepeat(dl: DownloadState, fallback: Install): Install {
  try {
    const saved = sessionStorage.getItem(KEY)
    if (saved) return JSON.parse(saved) as Install
  } catch {
    /* fall through */
  }
  if (dl.target === 'runtime:llama-server') return { kind: 'runtime', which: 'llama-server' }
  if (dl.target === 'runtime:ffmpeg') return { kind: 'runtime', which: 'ffmpeg' }
  if (dl.target.startsWith('model:')) return { kind: 'model', id: dl.target.slice('model:'.length) }
  return fallback
}
