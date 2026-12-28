import { useState } from 'react'
import { api } from '../api'
import { errorText } from '../hooks'
import { isRunning } from '../logic'
import type { AppStateSnapshot } from '../types'
import { ErrorBanner } from './common'

interface Props {
  state: AppStateSnapshot
  onRefresh: () => Promise<void>
  onQuit: () => Promise<void>
}

export function SettingsTab({ state, onRefresh, onQuit }: Props) {
  const [myName, setMyName] = useState(state.settings.my_name)
  const [notesPrompt, setNotesPrompt] = useState(state.notes_prompt)
  const [saved, setSaved] = useState(false)
  const [quitting, setQuitting] = useState(false)
  const [err, setErr] = useState('')

  async function attempt(fn: () => Promise<void>, fallback: string) {
    setErr('')
    setSaved(false)
    try {
      await fn()
    } catch (e) {
      setErr(errorText(e, fallback))
    }
  }

  const save = () =>
    attempt(async () => {
      const res = await api.saveSettings({ my_name: myName.trim(), notes_prompt: notesPrompt })
      setMyName(res.settings.my_name)
      setNotesPrompt(res.notes_prompt)
      await onRefresh()
      setSaved(true)
    }, 'The settings could not be saved.')

  const removeVoice = (name: string) =>
    attempt(async () => {
      if (!window.confirm(`Forget the voice of “${name}”?`)) return
      await api.deleteVoice(name)
      await onRefresh()
    }, 'The voice could not be removed.')

  const openFolder = (which: 'meetings' | 'models') =>
    attempt(async () => {
      const res = await api.openFolder(which)
      if (!res.opened) throw new Error(`The folder could not be opened. It is here: ${res.path}`)
    }, 'The folder could not be opened.')

  const quit = () =>
    attempt(async () => {
      if (isRunning(state.live) && !window.confirm('A recording is running. Quitting stops it and saves what was said so far. Quit now?')) return
      setQuitting(true)
      try {
        await onQuit()
      } finally {
        setQuitting(false)
      }
    }, 'Voice Transcriber could not be closed.')

  return (
    <>
      <ErrorBanner text={err} onDismiss={() => setErr('')} />

      <div className="card">
        <h2>Your name and status notes</h2>
        <div className="field">
          <label htmlFor="settings-name">Your name in transcripts (empty: &ldquo;Me&rdquo;)</label>
          <input id="settings-name" type="text" placeholder="Me" value={myName} onChange={(e) => setMyName(e.target.value)} />
        </div>
        <div className="field">
          <label htmlFor="notes-prompt">How status notes should be written (empty it and save to get the original back)</label>
          <textarea id="notes-prompt" rows={10} value={notesPrompt} onChange={(e) => setNotesPrompt(e.target.value)} />
        </div>
        <div className="row">
          <button type="button" className="btn primary" onClick={() => void save()}>
            Save settings
          </button>
          {saved ? (
            <span className="done-note" role="status">
              ✓ Saved
            </span>
          ) : null}
        </div>
      </div>

      <div className="card">
        <h2>Remembered voices ({state.voices.length} of 8)</h2>
        <p className="hint">People whose voice is remembered are recognized automatically in your next meetings.</p>
        {state.voices.length === 0 ? (
          <p className="hint">
            None yet. Record a meeting with &ldquo;Keep the audio clips&rdquo; ticked, name the speakers in its transcript, then press
            &ldquo;Remember these voices&rdquo;.
          </p>
        ) : (
          <div className="chips">
            {state.voices.map((v) => (
              <span key={v} className="chip with-x">
                {v}
                <button type="button" className="chip-x" onClick={() => void removeVoice(v)} aria-label={`Forget ${v}`}>
                  ×
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <h2>Where your files are</h2>
        <p className="hint">
          Recordings, transcripts and models stay on this computer, in <code>{state.hardware.data_dir}</code>
        </p>
        <div className="row">
          <button type="button" className="btn" onClick={() => void openFolder('meetings')}>
            Open transcripts folder
          </button>
          <button type="button" className="btn" onClick={() => void openFolder('models')}>
            Open models folder
          </button>
        </div>
      </div>

      {state.can_quit ? (
        <div className="card">
          <h2>Close the app</h2>
          <p className="hint">
            Closing this browser tab does not stop Voice Transcriber, so a recording is never cut off by accident. While it runs, its microphone
            icon is in the system tray, near the clock; you can open and quit the app there too.
          </p>
          <button type="button" className="btn" disabled={quitting} onClick={() => void quit()}>
            {quitting ? 'Closing…' : 'Quit Voice Transcriber'}
          </button>
        </div>
      ) : null}

      <p className="hint version-line">Voice Transcriber v{state.version}</p>
    </>
  )
}
