import { useState } from 'react'
import { api } from '../api'
import type { AppStateSnapshot } from '../types'

interface Props {
  state: AppStateSnapshot
  onRefresh: () => Promise<void>
}

export function SettingsTab({ state, onRefresh }: Props) {
  const [myName, setMyName] = useState(state.settings.my_name)
  const [notesPrompt, setNotesPrompt] = useState(state.notes_prompt)
  const [saved, setSaved] = useState('')
  const [err, setErr] = useState('')

  async function save() {
    setErr('')
    setSaved('')
    try {
      const res = await api.saveSettings({ my_name: myName.trim(), notes_prompt: notesPrompt })
      setMyName(res.settings.my_name)
      setNotesPrompt(res.notes_prompt)
      await onRefresh()
      setSaved('Settings saved.')
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not save settings.')
    }
  }

  async function removeVoice(name: string) {
    if (!window.confirm(`Forget saved voice "${name}"?`)) return
    setErr('')
    try {
      await api.deleteVoice(name)
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not delete voice.')
    }
  }

  return (
    <>
      {err ? <div className="banner error">{err}</div> : null}
      {saved ? <div className="banner ok">{saved}</div> : null}

      <div className="card">
        <h2>General &amp; Notes Template</h2>
        <div className="field">
          <label htmlFor="settings-name">Your name in transcripts (blank = &ldquo;Me&rdquo;)</label>
          <input
            id="settings-name"
            type="text"
            placeholder="Me"
            value={myName}
            onChange={(e) => setMyName(e.target.value)}
          />
        </div>
        <div className="field">
          <label htmlFor="notes-prompt">Standup notes prompt / format (clear and save to restore default)</label>
          <textarea
            id="notes-prompt"
            rows={10}
            value={notesPrompt}
            onChange={(e) => setNotesPrompt(e.target.value)}
          />
        </div>
        <button className="btn primary" onClick={save}>
          Save Settings
        </button>
      </div>

      <div className="card">
        <h2>Saved Teammate Voices ({state.voices.length} / 8)</h2>
        <p className="hint">
          Saved voices let the speaker model recognize teammates automatically in future meetings.
        </p>
        {state.voices.length === 0 ? (
          <p className="hint">No saved voices yet. Enable &ldquo;Keep audio clips&rdquo; on a meeting, rename speakers, and click &ldquo;Save Named Voices&rdquo;.</p>
        ) : (
          <div className="chips">
            {state.voices.map((v) => (
              <span key={v} className="chip" style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                {v}
                <button
                  type="button"
                  onClick={() => void removeVoice(v)}
                  style={{ border: 0, background: 'transparent', cursor: 'pointer', color: 'inherit', fontWeight: 700 }}
                  aria-label={`Remove ${v}`}
                >
                  ×
                </button>
              </span>
            ))}
          </div>
        )}
      </div>

      <div className="card">
        <h2>Local Data Folders</h2>
        <p className="hint">All recordings, transcripts, and downloaded models stay on your computer in: <code>{state.hardware.data_dir}</code></p>
        <div className="row" style={{ marginTop: 8 }}>
          <button className="btn" onClick={() => void api.openFolder('meetings')}>
            Open Transcripts Folder
          </button>
          <button className="btn" onClick={() => void api.openFolder('models')}>
            Open Models Folder
          </button>
        </div>
      </div>
    </>
  )
}
