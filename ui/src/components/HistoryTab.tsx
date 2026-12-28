import { useEffect, useState } from 'react'
import { api } from '../api'
import { firstInstalledModel, formatTranscriptPlain, formatTranscriptWithAiPrompt } from '../logic'
import type { AppStateSnapshot, MeetingSummary, OpenedMeeting } from '../types'

interface Props {
  state: AppStateSnapshot
  initialFile: string
  onRefresh: () => Promise<void>
  onGoSetup: () => void
}

async function copyText(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text)
  } catch {
    const area = document.createElement('textarea')
    area.value = text
    document.body.appendChild(area)
    area.select()
    document.execCommand('copy')
    area.remove()
  }
}

export function HistoryTab({ state, initialFile, onRefresh, onGoSetup }: Props) {
  const [query, setQuery] = useState('')
  const [filtered, setFiltered] = useState<MeetingSummary[]>(state.meetings)
  const [selectedFile, setSelectedFile] = useState(initialFile || state.meetings[0]?.file || '')
  const [opened, setOpened] = useState<OpenedMeeting | null>(null)
  const [renameMap, setRenameMap] = useState<Record<string, string>>({})
  const [status, setStatus] = useState('')
  const [err, setErr] = useState('')
  const [copiedWhich, setCopiedWhich] = useState('')

  const llmModels = state.catalog.filter((m) => m.kind === 'llm')
  const installedLlms = llmModels.filter((m) => m.installed)
  const installedLlmKey = installedLlms.map((m) => m.id).join(',')
  const [llmModel, setLlmModel] = useState(() => firstInstalledModel(state.catalog, 'llm', state.settings.llm_model))

  useEffect(() => {
    if (initialFile) setSelectedFile(initialFile)
  }, [initialFile])

  useEffect(() => {
    if (!installedLlms.some((m) => m.id === llmModel) && installedLlms.length > 0) {
      setLlmModel(installedLlms[0].id)
    }
  }, [installedLlmKey])

  useEffect(() => {
    let active = true
    if (!query.trim()) {
      setFiltered(state.meetings)
      return
    }
    void api
      .meetings(query)
      .then((rows) => {
        if (active) setFiltered(rows)
      })
      .catch(() => {
        /* ignore transient poll error */
      })
    return () => {
      active = false
    }
  }, [query, state.meetings])

  async function loadMeeting(file: string) {
    if (!file) {
      setOpened(null)
      return
    }
    setErr('')
    try {
      const data = await api.meeting(file)
      setOpened(data)
      setRenameMap({})
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not open transcript.')
    }
  }

  useEffect(() => {
    void loadMeeting(selectedFile)
  }, [selectedFile])

  async function doCopy(which: string, text: string) {
    await copyText(text)
    setCopiedWhich(which)
    window.setTimeout(() => setCopiedWhich((cur) => (cur === which ? '' : cur)), 1800)
  }

  async function applyRename() {
    if (!opened) return
    setErr('')
    setStatus('Renaming speakers…')
    try {
      await api.renameSpeakers(opened.file, renameMap)
      await loadMeeting(opened.file)
      await onRefresh()
      setStatus('Names updated.')
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not update names.')
      setStatus('')
    }
  }

  async function runLocalAi(kind: 'summary' | 'notes') {
    if (!opened) return
    setErr('')
    setStatus(kind === 'summary' ? 'Writing local summary…' : 'Writing standup notes…')
    try {
      if (kind === 'summary') await api.summarize(opened.file, llmModel)
      else await api.notes(opened.file, llmModel)
      await loadMeeting(opened.file)
      await onRefresh()
      setStatus('Done.')
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Local summary failed.')
      setStatus('')
    }
  }

  async function saveVoices() {
    if (!opened) return
    setErr('')
    setStatus('Saving teammate voice samples…')
    try {
      const res = await api.saveVoices(opened.file)
      setStatus(res.messages.join(' '))
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not save voices.')
      setStatus('')
    }
  }

  async function removeMeeting() {
    if (!opened) return
    if (!window.confirm(`Delete "${opened.title}" and any kept audio clips?`)) return
    setErr('')
    const deleting = opened.file
    try {
      await api.deleteMeeting(deleting)
      const next = state.meetings.find((m) => m.file !== deleting)?.file || ''
      setOpened(null)
      setSelectedFile(next)
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not delete transcript.')
    }
  }

  return (
    <div className="history-grid">
      <div className="card">
        <h2>Past Transcripts</h2>
        <div className="field">
          <input
            type="text"
            placeholder="Search titles, speakers, or words…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        {filtered.length === 0 ? (
          <p className="hint">{query ? 'No transcripts match that search.' : 'No transcripts yet.'}</p>
        ) : (
          filtered.map((item) => (
            <button
              key={item.file}
              className={selectedFile === item.file ? 'meeting-row selected' : 'meeting-row'}
              onClick={() => setSelectedFile(item.file)}
            >
              <strong>{item.title}</strong>
              <div className="hint">
                {item.when} · {item.lines} {item.lines === 1 ? 'line' : 'lines'}
              </div>
              <div className="chips">
                {item.people.slice(0, 5).map((p) => (
                  <span key={p} className="chip">
                    {p}
                  </span>
                ))}
                {item.summary ? <span className="chip success">Summary</span> : null}
                {item.notes ? <span className="chip success">Notes</span> : null}
                {item.audio ? <span className="chip">Audio kept</span> : null}
              </div>
            </button>
          ))
        )}
      </div>

      <div className="card">
        {!opened ? (
          <p className="hint">Select a transcript on the left to read, copy, rename speakers, or summarize it.</p>
        ) : (
          <>
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <div>
                <h2 style={{ marginBottom: 2 }}>{opened.title}</h2>
                <div className="hint">{opened.file}</div>
              </div>
              <button className="btn" onClick={removeMeeting}>
                Delete
              </button>
            </div>

            {err ? <div className="banner error" style={{ marginTop: 10 }}>{err}</div> : null}
            {status || state.busy ? <p className="hint">{state.busy || status}</p> : null}

            <h3>Copy or Export (works with ChatGPT / Claude / Docs)</h3>
            <div className="row">
              <button className="btn primary" onClick={() => void doCopy('plain', formatTranscriptPlain(opened))}>
                {copiedWhich === 'plain' ? 'Copied!' : 'Copy Transcript'}
              </button>
              <button className="btn" onClick={() => void doCopy('prompt', formatTranscriptWithAiPrompt(opened))}>
                {copiedWhich === 'prompt' ? 'Copied with prompt!' : 'Copy + AI Summary Prompt'}
              </button>
              <a className="btn" style={{ textDecoration: 'none' }} href={`/api/meeting/export?file=${encodeURIComponent(opened.file)}&format=md`}>
                Download .md
              </a>
              <a className="btn" style={{ textDecoration: 'none' }} href={`/api/meeting/export?file=${encodeURIComponent(opened.file)}&format=txt`}>
                Download .txt
              </a>
            </div>

            <h3>Offline Local AI Summary &amp; Standup Notes</h3>
            {installedLlms.length > 0 ? (
              <div className="row">
                <select value={llmModel} onChange={(e) => setLlmModel(e.target.value)} style={{ width: 'auto', minWidth: 220 }}>
                  {installedLlms.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                    </option>
                  ))}
                </select>
                <button className="btn" disabled={Boolean(state.busy)} onClick={() => void runLocalAi('summary')}>
                  Write Summary
                </button>
                <button className="btn" disabled={Boolean(state.busy)} onClick={() => void runLocalAi('notes')}>
                  Write Standup Notes
                </button>
              </div>
            ) : (
              <div className="row">
                <span className="hint">No offline summary writer installed yet — use Copy above or download one in Setup.</span>
                <button className="btn" onClick={onGoSetup}>
                  Open Setup
                </button>
              </div>
            )}

            {Object.entries(opened.sections).map(([heading, content]) => (
              <div key={heading}>
                <div className="row" style={{ justifyContent: 'space-between', marginTop: 14 }}>
                  <h3 style={{ margin: 0 }}>{heading}</h3>
                  <button className="btn" onClick={() => void doCopy(heading, content)}>
                    {copiedWhich === heading ? 'Copied!' : `Copy ${heading}`}
                  </button>
                </div>
                <pre className="pre-box">{content}</pre>
              </div>
            ))}

            {opened.people.length > 0 ? (
              <>
                <h3>Rename Speakers</h3>
                <div className="grid-2">
                  {opened.people.map((person) => (
                    <div key={person} className="field" style={{ marginBottom: 4 }}>
                      <label>{person}</label>
                      <input
                        type="text"
                        placeholder={`New name for ${person}`}
                        value={renameMap[person] ?? ''}
                        onChange={(e) => setRenameMap((prev) => ({ ...prev, [person]: e.target.value }))}
                      />
                    </div>
                  ))}
                </div>
                <div className="row" style={{ marginTop: 8 }}>
                  <button className="btn" onClick={applyRename}>
                    Apply Names
                  </button>
                  {opened.audio ? (
                    <button className="btn" disabled={Boolean(state.busy)} onClick={saveVoices}>
                      Save Named Voices for Future Meetings
                    </button>
                  ) : null}
                </div>
              </>
            ) : null}

            <h3>Transcript</h3>
            <div className="transcript-box">
              {opened.lines.length ? (
                opened.lines.map((line, i) => (
                  <p key={i} className="line">
                    <time>{line.time}</time>
                    <b>{line.who}:</b>
                    {line.text}
                  </p>
                ))
              ) : (
                <p className="hint">No lines in this transcript.</p>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  )
}
