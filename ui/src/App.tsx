import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import { ErrorBanner } from './components/common'
import { HistoryTab } from './components/HistoryTab'
import { MeetingTab } from './components/MeetingTab'
import { SettingsTab } from './components/SettingsTab'
import { SetupTab } from './components/SetupTab'
import { SystemBar } from './components/SystemBar'
import { useBackend, useJobs, useRoute, useUploader } from './hooks'
import { canRecord, isRunning, route } from './logic'
import type { SetupStep } from './logic'
import type { TabId } from './types'

function MicIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="12" rx="3" />
      <path d="M5 10a7 7 0 0 0 14 0" />
      <line x1="12" y1="19" x2="12" y2="22" />
    </svg>
  )
}

function ClosedPage({ finishing }: { finishing: boolean }) {
  return (
    <div className="closed-page">
      <span className="brand-badge" aria-hidden="true">
        <MicIcon size={20} />
      </span>
      <h1>{finishing ? 'Voice Transcriber is closing.' : 'Voice Transcriber has been closed.'}</h1>
      <p className="hint">
        {finishing
          ? 'It first writes down the rest of what it heard, which can take a few minutes, and then closes by itself. Leave the computer on until then. You can close this tab.'
          : 'You can close this tab. Your transcripts are saved; start the app again whenever you need it.'}
      </p>
    </div>
  )
}

export function App() {
  const [closed, setClosed] = useState<false | 'closed' | 'finishing'>(false)
  const { state, offline, error, refresh } = useBackend(closed !== false)
  const [current, go] = useRoute()
  const uploader = useUploader(refresh)
  const jobs = useJobs(state?.busy ?? '', refresh)

  // A copy of the app from before this page was built (it was updated while running) cannot serve it.
  const outdated = state !== null && (!state.version || !state.quick_setup)
  const ready = state ? canRecord(state) : true
  const running = isRunning(state?.live ?? null)
  const recording = running && state?.live?.kind === 'live'

  // Without an address of its own the page opens where there is something to do.
  const loaded = state !== null
  useEffect(() => {
    if (loaded && !current) go(route(ready ? 'record' : 'setup'), true)
  }, [loaded, current, ready, go])

  useEffect(() => {
    document.title = recording && !closed ? '● Recording – Voice Transcriber' : 'Voice Transcriber'
  }, [recording, closed])

  // A file dropped beside the drop area would otherwise replace this page with the file.
  useEffect(() => {
    const ignore = (e: DragEvent) => {
      if (e.dataTransfer?.types.includes('Files')) e.preventDefault()
    }
    window.addEventListener('dragover', ignore)
    window.addEventListener('drop', ignore)
    return () => {
      window.removeEventListener('dragover', ignore)
      window.removeEventListener('drop', ignore)
    }
  }, [])

  const goSetup = useCallback((step: SetupStep | 0 = 0) => go(route('setup', { step })), [go])
  const openTranscript = useCallback((file: string, replace = false) => go(route('history', { file }), replace), [go])

  async function quit() {
    const answer = await api.quit()
    setClosed(answer.finishing ? 'finishing' : 'closed')
  }

  if (closed) return <ClosedPage finishing={closed === 'finishing'} />

  const tab = current?.tab ?? (ready ? 'record' : 'setup')
  const tabButton = (id: TabId, label: string) => (
    <button className={tab === id ? 'tab active' : 'tab'} aria-current={tab === id ? 'page' : undefined} onClick={() => go(route(id))}>
      {label}
    </button>
  )

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className={recording ? 'brand-badge recording' : 'brand-badge'} aria-hidden="true">
            <MicIcon />
          </span>
          <div>
            <h1>Voice Transcriber</h1>
            <small>100% private · runs locally on your computer</small>
          </div>
        </div>
        <nav className="tabs" aria-label="Main navigation">
          {tabButton('record', recording ? '● Recording' : running ? 'Transcribing…' : 'Record & Files')}
          {tabButton('history', state?.meetings.length ? `Transcripts (${state.meetings.length})` : 'Transcripts')}
          {tabButton('setup', ready ? 'Setup & Models' : 'Setup •')}
          {tabButton('settings', 'Settings')}
        </nav>
      </header>

      {offline ? (
        <div className="banner warn" role="status">
          <div>
            <strong>Voice Transcriber is not running.</strong>
            <div className="hint">Start it again from your apps, then this page reconnects by itself.</div>
          </div>
        </div>
      ) : null}
      <ErrorBanner text={error} />

      {outdated ? (
        <div className="banner warn" role="status">
          <div>
            <strong>Voice Transcriber was updated and needs a restart.</strong>
            <div className="hint">The copy that is running is the older one. Quit it and start it again: this page then carries on by itself.</div>
          </div>
        </div>
      ) : !state ? (
        offline || error ? null : <div className="card">Opening Voice Transcriber…</div>
      ) : (
        <div className={offline ? 'page asleep' : 'page'} inert={offline}>
          {tab === 'record' ? (
            <MeetingTab state={state} uploader={uploader} onRefresh={refresh} onGoSetup={goSetup} onOpenTranscript={openTranscript} />
          ) : null}
          {tab === 'history' ? (
            <HistoryTab
              state={state}
              file={current?.file ?? ''}
              jobs={jobs}
              onSelect={openTranscript}
              onRefresh={refresh}
              onGoRecord={() => go(route('record'))}
              onGoSetup={goSetup}
            />
          ) : null}
          {tab === 'setup' ? (
            <SetupTab state={state} openStep={current?.step ?? 0} onRefresh={refresh} onFinish={() => go(route('record'))} />
          ) : null}
          {tab === 'settings' ? <SettingsTab state={state} onRefresh={refresh} onQuit={quit} /> : null}
          <SystemBar busy={running || Boolean(state.busy) || state.download.active} />
        </div>
      )}
    </div>
  )
}
