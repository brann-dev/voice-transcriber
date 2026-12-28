import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../api'
import { errorText, useNow } from '../hooks'
import type { JobKind, JobRunner } from '../hooks'
import { firstInstalledModel, formatClock, formatTranscriptPlain, formatTranscriptWithAiPrompt, isRunning } from '../logic'
import type { SetupStep } from '../logic'
import type { AppStateSnapshot, MeetingSummary, OpenedMeeting } from '../types'
import { ErrorBanner, Markdown, TranscriptLines } from './common'

interface Props {
  state: AppStateSnapshot
  /** The transcript named in the address; '' shows the newest. */
  file: string
  jobs: JobRunner
  onSelect: (file: string, replace?: boolean) => void
  onRefresh: () => Promise<void>
  onGoRecord: () => void
  onGoSetup: (step?: SetupStep) => void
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

function PencilIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12 20h9" />
      <path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z" />
    </svg>
  )
}

/** The meeting's name, with a pencil that turns it into a field: Enter saves, Escape leaves it as it was. */
function TitleEditor({ title, onSave }: { title: string; onSave: (title: string) => Promise<void> }) {
  const [text, setText] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  if (text === null) {
    return (
      <h2 className="meeting-title">
        {title}
        <button type="button" className="icon-btn" aria-label="Rename this meeting" title="Rename" onClick={() => setText(title)}>
          <PencilIcon />
        </button>
      </h2>
    )
  }

  async function save() {
    const next = (text ?? '').trim()
    if (!next || next === title) {
      setText(null)
      return
    }
    setSaving(true)
    try {
      await onSave(next)
      setText(null)
    } catch {
      /* shown above by the caller; the field stays open with what was typed */
    } finally {
      setSaving(false)
    }
  }

  return (
    <form
      className="row title-form"
      onSubmit={(e) => {
        e.preventDefault()
        void save()
      }}
    >
      <input
        type="text"
        aria-label="Name of this meeting"
        autoFocus
        maxLength={120}
        value={text}
        onFocus={(e) => e.target.select()}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Escape') setText(null)
        }}
      />
      <button type="submit" className="btn primary" disabled={saving}>
        Save
      </button>
      <button type="button" className="btn" disabled={saving} onClick={() => setText(null)}>
        Cancel
      </button>
    </form>
  )
}

/** What the app is writing at this moment, with the time it has taken so far. */
function BusyStatus({ text, since, elsewhere }: { text: string; since: number; elsewhere: string }) {
  const now = useNow(true)
  return (
    <div className="busy-status" role="status">
      <span className="spinner" aria-hidden="true" />
      <div>
        <strong>{text}</strong>
        {elsewhere ? <div className="hint">For “{elsewhere}”</div> : null}
      </div>
      <span className="hint num">{since ? formatClock((now - since) / 1000) : ''}</span>
    </div>
  )
}

export function HistoryTab({ state, file, jobs, onSelect, onRefresh, onGoRecord, onGoSetup }: Props) {
  const [query, setQuery] = useState('')
  const [found, setFound] = useState<MeetingSummary[] | null>(null)      // null while nothing is searched for
  const [opened, setOpened] = useState<OpenedMeeting | null>(null)
  const [names, setNames] = useState<Record<string, string>>({})
  const [renaming, setRenaming] = useState(false)
  const [err, setErr] = useState('')
  const [copied, setCopied] = useState('')
  const [llmChoice, setLlmChoice] = useState('')

  const shown = found ?? state.meetings
  const selected = file || state.meetings[0]?.file || ''
  const recording = isRunning(state.live)
  const busy = Boolean(state.busy)
  const { job } = jobs
  const jobHere = job && job.file === selected ? job : null
  const working = busy || job?.phase === 'running'
  const stillRecorded = recording && state.live?.file === selected

  const llms = state.catalog.filter((m) => m.kind === 'llm' && m.installed)
  const llmModel = firstInstalledModel(state.catalog, 'llm', llmChoice || state.settings.llm_model)

  // ---- the list ----

  const searchFor = query.trim()
  useEffect(() => {
    if (!searchFor) {
      setFound(null)
      return
    }
    let wanted = true
    const timer = window.setTimeout(() => {
      api
        .meetings(searchFor)
        .then((rows) => wanted && setFound(rows))
        .catch(() => {})                    // the page says by itself when the app is gone
    }, 150)
    return () => {
      wanted = false
      window.clearTimeout(timer)
    }
  }, [searchFor, state.meetings])

  // ---- the opened transcript ----

  const wantedFile = useRef(selected)
  wantedFile.current = selected

  const load = useCallback(async (which: string) => {
    try {
      const meeting = which ? await api.meeting(which) : null
      if (wantedFile.current === which) setOpened(meeting)
    } catch (e) {
      if (wantedFile.current !== which) return
      setOpened(null)
      setErr(errorText(e, 'This transcript could not be opened.'))
    }
  }, [])

  useEffect(() => {
    setErr('')
    setNames({})
    void load(selected)
  }, [selected, load])

  // A summary or a recording that was finished meanwhile, also one started from another tab of the browser.
  const changing = working || stillRecorded
  const wasChanging = useRef(false)
  useEffect(() => {
    if (wasChanging.current && !changing) void load(wantedFile.current)
    wasChanging.current = changing
  }, [changing, load])

  async function doCopy(which: string, text: string) {
    await copyText(text)
    setCopied(which)
    window.setTimeout(() => setCopied((cur) => (cur === which ? '' : cur)), 1800)
  }

  async function saveTitle(title: string) {
    setErr('')
    try {
      await api.renameTitle(selected, title)
    } catch (e) {
      setErr(errorText(e, 'The meeting could not be renamed.'))
      throw e
    }
    await load(selected)
    await onRefresh()
  }

  async function applyNames() {
    setErr('')
    setRenaming(true)
    try {
      await api.renameSpeakers(selected, names)
      setNames({})
      await load(selected)
      await onRefresh()
    } catch (e) {
      setErr(errorText(e, 'The names could not be changed.'))
    } finally {
      setRenaming(false)
    }
  }

  async function removeMeeting() {
    if (!opened) return
    if (!window.confirm(`Delete “${opened.title}” and the audio clips kept with it? This cannot be undone.`)) return
    setErr('')
    try {
      await api.deleteMeeting(opened.file)
      onSelect('', true)
      await onRefresh()
    } catch (e) {
      setErr(errorText(e, 'The transcript could not be deleted.'))
    }
  }

  function runJob(kind: JobKind) {
    setErr('')
    jobs.run(kind, selected, llmModel)
  }

  if (state.meetings.length === 0 && !file) {
    return (
      <div className="card empty-state">
        <h2>No transcripts yet</h2>
        <p className="hint">Record a meeting or drop in a recording. What was said appears here, ready to read, copy or summarize.</p>
        <button type="button" className="btn primary large" onClick={onGoRecord}>
          Go to Record
        </button>
      </div>
    )
  }

  const whyNot = recording ? 'Available when the recording has finished: until then the speech model needs the memory.' : ''
  const jobTitle = job ? (state.meetings.find((m) => m.file === job.file)?.title ?? '') : ''
  // Shown where it was asked for: with the names when it is about voices, with the summary otherwise.
  const jobStatus = working ? (
    <BusyStatus
      text={state.busy || 'Starting…'}
      since={jobs.busySince}
      elsewhere={job && job.phase === 'running' && !jobHere ? jobTitle : ''}
    />
  ) : jobHere?.phase === 'failed' ? (
    <ErrorBanner text={jobHere.message} onDismiss={jobs.clear} />
  ) : jobHere?.phase === 'done' ? (
    <p className="done-note" role="status">
      ✓ {jobHere.message}
    </p>
  ) : null
  const newNames = Object.values(names).some((name) => name.trim())
  const promptButton = opened ? (
    <button type="button" className="btn" onClick={() => void doCopy('prompt', formatTranscriptWithAiPrompt(opened))}>
      {copied === 'prompt' ? 'Copied with prompt ✓' : 'Copy with AI prompt'}
    </button>
  ) : null

  return (
    <div className={file ? 'history-grid has-file' : 'history-grid'}>
      <div className="card history-list">
        <h2>Transcripts</h2>
        <div className="field">
          <input
            type="text"
            aria-label="Search transcripts"
            placeholder="Search titles, people or words…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        {shown.length === 0 ? (
          <p className="hint">
            {searchFor ? `No transcripts match “${searchFor}”.` : 'No transcripts yet — record a meeting or drop in a recording.'}
          </p>
        ) : (
          shown.map((item) => (
            <button
              type="button"
              key={item.file}
              className={selected === item.file ? 'meeting-row selected' : 'meeting-row'}
              aria-current={selected === item.file ? 'true' : undefined}
              onClick={() => onSelect(item.file)}
            >
              <strong>{item.title}</strong>
              <div className="hint">
                {item.when} ·{' '}
                {recording && state.live?.file === item.file ? 'being written down' : `${item.lines} ${item.lines === 1 ? 'line' : 'lines'}`}
              </div>
              <div className="chips">
                {item.people.slice(0, 5).map((p) => (
                  <span key={p} className="chip">
                    {p}
                  </span>
                ))}
                {item.people.length > 5 ? <span className="chip">+{item.people.length - 5}</span> : null}
                {item.summary ? <span className="chip success">Summary</span> : null}
                {item.notes ? <span className="chip success">Notes</span> : null}
                {item.audio ? <span className="chip">Audio kept</span> : null}
              </div>
            </button>
          ))
        )}
      </div>

      <div className="card history-detail">
        <button type="button" className="btn back-btn" onClick={() => onSelect('')}>
          ← All transcripts
        </button>
        <ErrorBanner text={err} onDismiss={() => setErr('')} />

        {!opened ? (
          err ? null : <p className="hint">Opening…</p>
        ) : (
          <>
            <div className="row between top">
              <div className="grow">
                {stillRecorded ? (
                  <h2 className="meeting-title">{opened.title}</h2>
                ) : (
                  <TitleEditor key={opened.file} title={opened.title} onSave={saveTitle} />
                )}
                <div className="hint">{opened.file}</div>
              </div>
              <button type="button" className="btn" disabled={stillRecorded} onClick={() => void removeMeeting()}>
                Delete
              </button>
            </div>

            {stillRecorded ? (
              <div className="banner warn live-note">
                <div>
                  This one is still being written down. The newest lines are on the Record page; the whole transcript appears here at the end.
                </div>
                <button type="button" className="btn" onClick={onGoRecord}>
                  Go to Record
                </button>
              </div>
            ) : null}

            <h3>Copy or save</h3>
            <div className="row">
              <button type="button" className="btn primary" onClick={() => void doCopy('plain', formatTranscriptPlain(opened))}>
                {copied === 'plain' ? 'Copied ✓' : 'Copy transcript'}
              </button>
              {promptButton}
              <a className="btn" href={`/api/meeting/export?file=${encodeURIComponent(opened.file)}&format=txt`}>
                Save as .txt
              </a>
              <a className="btn" href={`/api/meeting/export?file=${encodeURIComponent(opened.file)}&format=md`}>
                Save as .md
              </a>
            </div>

            <h3>Summary &amp; notes, written on this computer</h3>
            {jobHere?.kind === 'voices' ? null : jobStatus}
            {llms.length > 0 ? (
              <>
                <div className="row">
                  {llms.length > 1 ? (
                    <select
                      className="llm-select"
                      aria-label="Summary model"
                      value={llmModel}
                      disabled={working}
                      onChange={(e) => setLlmChoice(e.target.value)}
                    >
                      {llms.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.name}
                        </option>
                      ))}
                    </select>
                  ) : null}
                  <button type="button" className="btn" disabled={working || recording} onClick={() => runJob('summary')}>
                    {opened.sections['Summary'] ? 'Write the summary again' : 'Write a summary'}
                  </button>
                  <button type="button" className="btn" disabled={working || recording} onClick={() => runJob('notes')}>
                    {opened.sections['Status notes'] ? 'Write the notes again' : 'Write status notes'}
                  </button>
                </div>
                {whyNot ? <p className="hint">{whyNot}</p> : null}
              </>
            ) : (
              <div className="row between offer">
                <span className="hint">
                  To have summaries written here, add a summary model. Or press <em>Copy with AI prompt</em> and paste it into ChatGPT or Claude.
                </span>
                <button type="button" className="btn" onClick={() => onGoSetup(4)}>
                  Add one in Setup
                </button>
              </div>
            )}

            {Object.entries(opened.sections).map(([heading, content]) => (
              <section key={heading}>
                <div className="row between section-head">
                  <h3>{heading}</h3>
                  <button type="button" className="btn small" onClick={() => void doCopy(heading, content)}>
                    {copied === heading ? 'Copied ✓' : 'Copy'}
                  </button>
                </div>
                <Markdown text={content} />
              </section>
            ))}

            {opened.people.length > 0 && !stillRecorded ? (
              <details className="advanced" open={opened.people.some((p) => /^Speaker \d+$/.test(p)) || undefined}>
                <summary className="details-summary">Name the speakers</summary>
                <form
                  onSubmit={(e) => {
                    e.preventDefault()
                    void applyNames()
                  }}
                >
                  <div className="name-grid">
                    {opened.people.map((person) => (
                      <div key={person} className="field">
                        <label htmlFor={`name-${person}`}>{person}</label>
                        <input
                          id={`name-${person}`}
                          type="text"
                          placeholder={`New name for ${person}`}
                          value={names[person] ?? ''}
                          onChange={(e) => setNames((prev) => ({ ...prev, [person]: e.target.value }))}
                        />
                      </div>
                    ))}
                  </div>
                  <div className="row">
                    <button type="submit" className="btn" disabled={renaming || !newNames}>
                      {renaming ? 'Changing…' : 'Change names'}
                    </button>
                    {opened.audio ? (
                      <button type="button" className="btn" disabled={working || recording} onClick={() => runJob('voices')}>
                        Remember these voices
                      </button>
                    ) : null}
                  </div>
                  {jobHere?.kind === 'voices' ? jobStatus : null}
                  {opened.audio ? (
                    <p className="hint">
                      {whyNot || 'Remembered voices are recognized in your next meetings. Give the speakers their names first.'}
                    </p>
                  ) : null}
                </form>
              </details>
            ) : null}

            <h3>Transcript</h3>
            <div className="transcript-box tall">
              {opened.lines.length ? (
                <TranscriptLines lines={opened.lines} myName={state.settings.my_name} />
              ) : (
                <p className="hint">This transcript has no lines.</p>
              )}
            </div>
          </>
        )}
      </div>
    </div>
  )
}
