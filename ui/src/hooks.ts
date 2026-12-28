import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { OfflineError, UploadCancelled, api } from './api'
import type { Upload } from './api'
import { publishLevels } from './levels'
import { formatHash, keepNewerLive, mergeLive, parseHash, route } from './logic'
import type { Route } from './logic'
import type { AppSettings, AppStateSnapshot, DownloadState, Levels, LiveSession } from './types'

const RETRY_MS = 3000

export function errorText(err: unknown, fallback: string): string {
  return err instanceof Error && err.message ? err.message : fallback
}

export interface Backend {
  state: AppStateSnapshot | null
  offline: boolean
  error: string
  refresh: () => Promise<void>
}

/** Everything the server knows, kept up to date by its events. Asks nothing more once `closed`. */
export function useBackend(closed: boolean): Backend {
  const [state, setState] = useState<AppStateSnapshot | null>(null)
  const [offline, setOffline] = useState(false)
  const [error, setError] = useState('')
  const stateRef = useRef<AppStateSnapshot | null>(null)
  const askingRef = useRef(false)
  const askAgainRef = useRef(false)
  const liveEvents = useRef(0)
  const downloadEvents = useRef(0)
  const versionRef = useRef('')

  const put = useCallback((next: AppStateSnapshot) => {
    stateRef.current = next
    setState(next)
  }, [])

  const refresh = useCallback(async () => {
    if (askingRef.current) {
      askAgainRef.current = true
      return
    }
    askingRef.current = true
    try {
      do {
        askAgainRef.current = false
        const liveBefore = liveEvents.current
        const downloadsBefore = downloadEvents.current
        try {
          const next = await api.state()
          if (versionRef.current && versionRef.current !== next.version) {
            window.location.reload()        // the app was updated while this page was open
            return
          }
          versionRef.current = next.version
          const now = stateRef.current
          // An event that came in while this answer was under way is newer than the answer.
          put({
            ...next,
            live: now && liveEvents.current !== liveBefore ? keepNewerLive(now.live, next.live) : next.live,
            download: now && downloadEvents.current !== downloadsBefore ? now.download : next.download,
          })
          publishLevels(next.live?.levels)
          setOffline(false)
          setError('')
        } catch (err) {
          if (err instanceof OfflineError) setOffline(true)
          else setError(errorText(err, 'Voice Transcriber could not answer.'))
        }
      } while (askAgainRef.current)
    } finally {
      askingRef.current = false
    }
  }, [put])

  useEffect(() => {
    if (closed) return
    let events: EventSource | null = null
    let retry = 0
    let recheck = 0

    const connect = () => {
      events = new EventSource('/api/events')
      events.addEventListener('update', () => void refresh())
      events.addEventListener('download', (e) => {
        const now = stateRef.current
        if (!now) return
        downloadEvents.current += 1
        put({ ...now, download: JSON.parse((e as MessageEvent<string>).data) as DownloadState })
      })
      events.addEventListener('live', (e) => {
        const now = stateRef.current
        if (!now) return
        liveEvents.current += 1
        const live = mergeLive(now.live, JSON.parse((e as MessageEvent<string>).data) as LiveSession)
        if (live) put({ ...now, live })
        else void refresh()
      })
      events.addEventListener('levels', (e) => publishLevels(JSON.parse((e as MessageEvent<string>).data) as Levels))
      events.onerror = () => {
        // Asking says whether the app is gone or only the stream was cut. An app that is just
        // closing may still answer the first time.
        void refresh()
        window.clearTimeout(recheck)
        recheck = window.setTimeout(() => void refresh(), 1000)
        if (events?.readyState === EventSource.CLOSED) {
          window.clearTimeout(retry)
          retry = window.setTimeout(connect, RETRY_MS)
        }
      }
    }

    void refresh()
    connect()
    return () => {
      window.clearTimeout(retry)
      window.clearTimeout(recheck)
      events?.close()
    }
  }, [closed, put, refresh])

  useEffect(() => {
    if (!offline || closed) return
    const timer = window.setInterval(() => void refresh(), RETRY_MS)
    return () => window.clearInterval(timer)
  }, [offline, closed, refresh])

  return { state, offline, error, refresh }
}

/** The page's address after the "#", so that reload, back and a link all lead to the same place. */
export function useRoute(): [Route | null, (to: Route, replace?: boolean) => void] {
  const [current, setCurrent] = useState<Route | null>(() => parseHash(window.location.hash))

  useEffect(() => {
    const onChange = () => setCurrent(parseHash(window.location.hash) ?? route('record'))
    window.addEventListener('popstate', onChange)
    window.addEventListener('hashchange', onChange)
    return () => {
      window.removeEventListener('popstate', onChange)
      window.removeEventListener('hashchange', onChange)
    }
  }, [])

  const go = useCallback((to: Route, replace = false) => {
    const hash = formatHash(to)
    if (hash !== window.location.hash) {
      if (replace) window.history.replaceState(null, '', hash)
      else window.history.pushState(null, '', hash)
    }
    setCurrent(to)
  }, [])

  return [current, go]
}

export interface UploadState {
  name: string
  sent: number
  total: number
}

export interface Uploader {
  upload: UploadState | null
  error: string
  clearError: () => void
  start: (file: File, opts: Partial<AppSettings>) => void
  cancel: () => void
}

/** A recording on its way to the app. It lives above the tabs: looking at another one does not stop it. */
export function useUploader(refresh: () => Promise<void>): Uploader {
  const [upload, setUpload] = useState<UploadState | null>(null)
  const [error, setError] = useState('')
  const running = useRef<Upload | null>(null)

  const start = useCallback(
    (file: File, opts: Partial<AppSettings>) => {
      if (running.current) return
      setError('')
      setUpload({ name: file.name, sent: 0, total: file.size })
      const sending = api.uploadFile(file, opts, (sent, total) => setUpload({ name: file.name, sent, total }))
      running.current = sending
      sending.done
        .then(refresh)
        .catch((err) => {
          if (!(err instanceof UploadCancelled)) setError(errorText(err, 'The recording could not be opened.'))
        })
        .finally(() => {
          running.current = null
          setUpload(null)
        })
    },
    [refresh]
  )

  const sending = upload !== null
  useEffect(() => {
    if (!sending) return
    const warn = (e: BeforeUnloadEvent) => e.preventDefault()     // closing the tab now would cut the file off
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [sending])

  const cancel = useCallback(() => running.current?.cancel(), [])
  const clearError = useCallback(() => setError(''), [])
  return { upload, error, clearError, start, cancel }
}

export type JobKind = 'summary' | 'notes' | 'voices'

export interface Job {
  kind: JobKind
  file: string
  phase: 'running' | 'done' | 'failed'
  message: string
}

export interface JobRunner {
  job: Job | null
  /** When the app became busy, for the timer; 0 when it is not. */
  busySince: number
  run: (kind: JobKind, file: string, llmModel?: string) => void
  clear: () => void
}

/** A summary, notes or voice samples being made. Also above the tabs, so its outcome is not missed. */
export function useJobs(busy: string, refresh: () => Promise<void>): JobRunner {
  const [job, setJob] = useState<Job | null>(null)
  const [busySince, setBusySince] = useState(0)
  const isBusy = Boolean(busy)
  /** A job whose request the browser gave up on, while the app is still writing. */
  const cutOff = useRef<Pick<Job, 'kind' | 'file'> | null>(null)

  useEffect(() => {
    setBusySince(isBusy ? Date.now() : 0)
    if (!isBusy && cutOff.current) {
      setJob({ ...cutOff.current, phase: 'done', message: 'The writing has finished.' })
      cutOff.current = null
    }
  }, [isBusy])

  const run = useCallback(
    (kind: JobKind, file: string, llmModel = '') => {
      setJob({ kind, file, phase: 'running', message: '' })
      const work =
        kind === 'summary'
          ? api.summarize(file, llmModel).then(() => 'The summary is written.')
          : kind === 'notes'
            ? api.notes(file, llmModel).then(() => 'The notes are written.')
            : api.saveVoices(file).then((res) => res.messages.join(' '))
      cutOff.current = null
      work
        .then((message) => setJob({ kind, file, phase: 'done', message }))
        .catch(async (err) => {
          if (err instanceof OfflineError) {
            // A browser may drop a request that is silent for minutes, and a long meeting on a slow
            // computer takes that long. If the app still answers and is still busy, it is still writing.
            try {
              if ((await api.state()).busy) {
                cutOff.current = { kind, file }
                return
              }
            } catch {
              /* the app really is gone */
            }
          }
          setJob({ kind, file, phase: 'failed', message: errorText(err, 'That did not work.') })
        })
        .finally(() => void refresh())
    },
    [refresh]
  )

  const clear = useCallback(() => setJob(null), [])
  return { job, busySince, run, clear }
}

/** The time, ticking while `on`. */
export function useNow(on: boolean): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    if (!on) return
    setNow(Date.now())
    const timer = window.setInterval(() => setNow(Date.now()), 500)
    return () => window.clearInterval(timer)
  }, [on])
  return now
}

const REDUCED = '(prefers-reduced-motion: reduce)'

function onReducedChange(listener: () => void): () => void {
  const query = window.matchMedia(REDUCED)
  query.addEventListener('change', listener)
  return () => query.removeEventListener('change', listener)
}

export function useReducedMotion(): boolean {
  return useSyncExternalStore(onReducedChange, () => window.matchMedia(REDUCED).matches)
}
