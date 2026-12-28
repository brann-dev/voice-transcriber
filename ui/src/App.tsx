import { useCallback, useEffect, useState } from 'react'
import { api } from './api'
import { HistoryTab } from './components/HistoryTab'
import { MeetingTab } from './components/MeetingTab'
import { SettingsTab } from './components/SettingsTab'
import { SetupTab } from './components/SetupTab'
import { hasReadyAsr } from './logic'
import type { AppStateSnapshot, TabId } from './types'

export function App() {
  const [state, setState] = useState<AppStateSnapshot | null>(null)
  const [error, setError] = useState('')
  const [tab, setTab] = useState<TabId>('record')
  const [openFile, setOpenFile] = useState('')

  const refresh = useCallback(async () => {
    try {
      const next = await api.state()
      setState(next)
      setError('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cannot reach Voice Transcriber backend.')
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
          <span className={recording ? 'brand-dot recording' : 'brand-dot'} />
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
            Models & Setup {!setupReady ? '•' : ''}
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
          {tab === 'setup' ? <SetupTab state={state} onRefresh={refresh} /> : null}
          {tab === 'settings' ? <SettingsTab state={state} onRefresh={refresh} /> : null}
        </>
      )}
    </div>
  )
}
