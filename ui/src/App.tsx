import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { HistoryTab } from './components/HistoryTab'
import { MeetingTab } from './components/MeetingTab'
import { SettingsTab } from './components/SettingsTab'
import { SetupTab } from './components/SetupTab'
import { SystemBar } from './components/SystemBar'
import { hasReadyAsr } from './logic'
import type { AppStateSnapshot, TabId } from './types'

export function App() {
  const [state, setState] = useState<AppStateSnapshot | null>(null)
  const [error, setError] = useState('')
  const [tab, setTab] = useState<TabId>('record')
  const [openFile, setOpenFile] = useState('')
  const didInitialRouteRef = useRef(false)
  const inFlightRef = useRef(false)
  const pendingRef = useRef(false)

  const refresh = useCallback(async () => {
    if (inFlightRef.current) {
      pendingRef.current = true
      return
    }
    inFlightRef.current = true
    try {
      do {
        pendingRef.current = false
        try {
          const next = await api.state()
          setState(next)
          if (!didInitialRouteRef.current) {
            didInitialRouteRef.current = true
            if (!hasReadyAsr(next.catalog, next.hardware.llama_server)) {
              setTab('setup')
            }
          }
          setError('')
        } catch (err) {
          setError(err instanceof Error ? err.message : 'Cannot reach Voice Transcriber backend.')
        }
      } while (pendingRef.current)
    } finally {
      inFlightRef.current = false
    }
  }, [])

  useEffect(() => {
    void refresh()
    const events = new EventSource('/api/events')
    events.addEventListener('update', () => {
      void refresh()
    })
    events.onerror = () => {
      /* EventSource reconnects automatically */
    }
    return () => events.close()
  }, [refresh])

  const openTranscript = (file: string) => {
    setOpenFile(file)
    setTab('history')
  }

  const recording = Boolean(state?.live && state.live.phase !== 'done' && state.live.phase !== 'error')
  const setupReady = state ? hasReadyAsr(state.catalog, state.hardware.llama_server) : true

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className={recording ? 'brand-badge recording' : 'brand-badge'} aria-hidden="true">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <rect x="9" y="2" width="6" height="12" rx="3" />
              <path d="M5 10a7 7 0 0 0 14 0" />
              <line x1="12" y1="19" x2="12" y2="22" />
            </svg>
          </span>
          <div>
            <h1>Voice Transcriber</h1>
            <small>100% private · runs locally on your computer</small>
          </div>
        </div>
        <nav className="tabs" aria-label="Main navigation">
          <button className={tab === 'record' ? 'tab active' : 'tab'} onClick={() => setTab('record')}>
            {recording ? '● Recording' : 'Record & Files'}
          </button>
          <button className={tab === 'history' ? 'tab active' : 'tab'} onClick={() => setTab('history')}>
            Transcripts {state?.meetings.length ? `(${state.meetings.length})` : ''}
          </button>
          <button className={tab === 'setup' ? 'tab active' : 'tab'} onClick={() => setTab('setup')}>
            {!setupReady ? 'Setup •' : 'Setup & Models'}
          </button>
          <button className={tab === 'settings' ? 'tab active' : 'tab'} onClick={() => setTab('settings')}>
            Settings
          </button>
        </nav>
      </header>

      {error ? <div className="banner error">{error}</div> : null}

      {!state ? (
        <div className="card">Connecting to local transcriber…</div>
      ) : (
        <>
          {tab === 'record' ? (
            <MeetingTab
              state={state}
              onRefresh={refresh}
              onGoSetup={() => setTab('setup')}
              onOpenTranscript={openTranscript}
            />
          ) : null}
          {tab === 'history' ? (
            <HistoryTab
              state={state}
              initialFile={openFile}
              onRefresh={refresh}
              onGoSetup={() => setTab('setup')}
            />
          ) : null}
          {tab === 'setup' ? <SetupTab state={state} onRefresh={refresh} onFinish={() => setTab('record')} /> : null}
          {tab === 'settings' ? <SettingsTab state={state} onRefresh={refresh} /> : null}
        </>
      )}

      {state ? <SystemBar busy={recording || Boolean(state.busy) || state.download.active} /> : null}
    </div>
  )
}
