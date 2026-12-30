import { useRef, useState } from 'react'
import type { DragEvent } from 'react'
import { api } from '../api'
import { errorText } from '../hooks'
import type { Uploader } from '../hooks'
import {
  COHERE_LANGUAGES,
  RECORDING_EXTENSIONS,
  canRecord,
  canRun,
  checkDroppedFile,
  formatBytes,
  isRunning,
  knownDevice,
  meetingLanguage,
  speechModelToUse,
  startBlocked,
} from '../logic'
import type { SetupStep } from '../logic'
import type { AppSettings, AppStateSnapshot, LiveSession } from '../types'
import { ErrorBanner, ProgressBar } from './common'
import { LiveCard } from './LiveCard'

interface Props {
  state: AppStateSnapshot
  uploader: Uploader
  onRefresh: () => Promise<void>
  onGoSetup: (step?: SetupStep) => void
  onOpenTranscript: (file: string) => void
}

const DISMISSED_KEY = 'vt.dismissedSession'
const sessionKey = (live: LiveSession) => `${live.id}:${live.began}`

function readDismissed(): string {
  try {
    return sessionStorage.getItem(DISMISSED_KEY) ?? ''
  } catch {
    return ''
  }
}

export function MeetingTab({ state, uploader, onRefresh, onGoSetup, onOpenTranscript }: Props) {
  // What was changed here and is not yet in the saved settings.
  const [draft, setDraft] = useState<Partial<AppSettings>>({})
  const [pressed, setPressed] = useState<'' | 'start' | 'stop'>('')
  const [err, setErr] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [dismissed, setDismissed] = useState(readDismissed)
  const fileInput = useRef<HTMLInputElement>(null)

  const live = state.live
  const running = isRunning(live)
  // Only what can run here: a model that waits for the engine is not a choice yet.
  const installed = state.catalog.filter((m) => m.kind === 'asr' && m.installed && canRun(m, state.hardware))
  const opts: AppSettings = { ...state.settings, ...draft }
  opts.asr_model = speechModelToUse(state.catalog, state.hardware, opts.asr_model)
  opts.mic_device = knownDevice(state.devices.mics, opts.mic_device)
  opts.speaker_device = knownDevice(state.devices.speakers, opts.speaker_device)

  const spec = installed.find((m) => m.id === opts.asr_model)
  // The language as this model takes it: what was saved for one model need not exist in another.
  opts.language = meetingLanguage(spec, opts.language)
  const speakerLabels = state.catalog.some((m) => m.kind === 'diarize' && m.installed)
  const uploading = uploader.upload
  const blocked = uploading ? 'A recording is being opened.' : startBlocked(state, opts.asr_model)
  const canDrop = !blocked && Boolean(state.hardware.ffmpeg)

  /** Choices are kept as they are made, so that a look at another tab does not lose them. */
  async function save(change: Partial<AppSettings>) {
    const keys = Object.keys(change) as (keyof AppSettings)[]
    if (keys.every((key) => state.settings[key] === change[key] && !(key in draft))) return
    setDraft((prev) => ({ ...prev, ...change }))
    try {
      await api.saveSettings(change)
      await onRefresh()
      setDraft((prev) => {
        const rest = { ...prev }
        for (const key of keys) if (rest[key] === change[key]) delete rest[key]
        return rest
      })
    } catch {
      /* the choice stays on this page, and goes along when the recording starts */
    }
  }

  async function start() {
    setErr('')
    setPressed('start')
    try {
      await api.startSession(opts)
      await onRefresh()
    } catch (e) {
      setErr(errorText(e, 'The recording could not be started.'))
    } finally {
      setPressed('')
    }
  }

  async function stop() {
    setErr('')
    setPressed('stop')
    try {
      await api.stopSession()
      await onRefresh()
    } catch (e) {
      setErr(errorText(e, 'The recording could not be stopped.'))
    } finally {
      setPressed('')
    }
  }

  function takeFiles(files: FileList | null) {
    const file = files?.[0]
    if (!file) return
    uploader.clearError()
    const problem =
      blocked || (files.length > 1 ? 'One recording at a time: drop them one after the other.' : '') || checkDroppedFile(file)
    setErr(problem)
    if (!problem) uploader.start(file, opts)
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragOver(false)
    if (!state.hardware.ffmpeg) setErr('Opening a recording needs audio & video file support. Add it in Setup first.')
    else takeFiles(e.dataTransfer.files)
  }

  function dismiss(which: LiveSession) {
    setDismissed(sessionKey(which))
    try {
      sessionStorage.setItem(DISMISSED_KEY, sessionKey(which))
    } catch {
      /* it then comes back after a reload */
    }
  }

  const liveCard =
    live && (running || sessionKey(live) !== dismissed) ? (
      <LiveCard
        key={sessionKey(live)}
        live={live}
        myName={state.settings.my_name}
        stopping={pressed === 'stop'}
        onStop={() => void stop()}
        onOpen={onOpenTranscript}
        onDismiss={() => dismiss(live)}
      />
    ) : null

  if (!canRecord(state) && !running) {
    return (
      <>
        {liveCard}
        <div className="card empty-state">
          <h2>Let&apos;s set up this computer first</h2>
          <p className="hint">
            Voice Transcriber writes down your meetings on this computer, so it needs a speech model here. Setup picks the right one and installs
            it with one button.
          </p>
          <button type="button" className="btn primary large" onClick={() => onGoSetup()}>
            Go to Setup
          </button>
        </div>
      </>
    )
  }

  const uploadPercent = uploading && uploading.total > 0 ? (100 * uploading.sent) / uploading.total : 0

  return (
    <>
      <ErrorBanner text={err} onDismiss={() => setErr('')} />
      <ErrorBanner text={uploader.error} onDismiss={uploader.clearError} />

      {uploading ? (
        <section className="card" aria-label="Recording being opened">
          <div className="row between">
            <div className="row live-head">
              <span className="clock">{Math.floor(uploadPercent)}%</span>
              <div>
                <strong>Opening {uploading.name}</strong>
                <div className="hint num">
                  {formatBytes(uploading.sent)} of {formatBytes(uploading.total)} copied to the app&apos;s folder on this computer
                </div>
              </div>
            </div>
            <button type="button" className="btn large" onClick={uploader.cancel}>
              Cancel
            </button>
          </div>
          <ProgressBar percent={uploadPercent} label="Copied" />
        </section>
      ) : (
        liveCard
      )}

      <div className="card">
        <div className="grid-2">
          <div>
            <h2>Record a meeting</h2>
            <p className="hint">
              Records your microphone and what you hear, right on this computer. Nothing joins the call and nothing is sent anywhere. Wear
              headphones, so the others are not heard twice.
            </p>
            <button type="button" className="btn primary large start-btn" disabled={Boolean(blocked || pressed)} onClick={() => void start()}>
              {pressed === 'start' ? 'Starting…' : 'Start recording'}
            </button>
            {blocked && !running && !uploading ? <p className="hint">{blocked}</p> : null}
          </div>

          <div>
            <h2>Or use a recording you have</h2>
            <div
              className={`dropzone${dragOver ? ' over' : ''}${canDrop ? '' : ' disabled'}`}
              role="button"
              tabIndex={canDrop ? 0 : -1}
              aria-disabled={!canDrop}
              onDragOver={(e) => {
                e.preventDefault()
                if (canDrop) setDragOver(true)
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={onDrop}
              onClick={() => canDrop && fileInput.current?.click()}
              onKeyDown={(e) => {
                if (canDrop && (e.key === 'Enter' || e.key === ' ')) {
                  e.preventDefault()
                  fileInput.current?.click()
                }
              }}
            >
              <strong>Drop an audio or video file here</strong>
              <div className="hint">or click to choose one: MP3, WAV, M4A, MP4, MKV, MOV, OGG, FLAC, WebM, up to 8 GB</div>
            </div>
            <input
              ref={fileInput}
              type="file"
              accept={RECORDING_EXTENSIONS.join(',')}
              hidden
              onChange={(e) => {
                takeFiles(e.target.files)
                e.target.value = ''
              }}
            />
            {!state.hardware.ffmpeg ? (
              <p className="hint">
                This needs audio &amp; video file support.{' '}
                <button type="button" className="link-btn" onClick={() => onGoSetup(1)}>
                  Add it in Setup
                </button>
              </p>
            ) : null}
          </div>
        </div>
      </div>

      <div className="card">
        <h2>Options</h2>
        <div className="grid-2">
          <div>
            <div className="field">
              <label htmlFor="asr-select">Speech model</label>
              <select id="asr-select" value={opts.asr_model} onChange={(e) => void save({ asr_model: e.target.value })} disabled={running}>
                {installed.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name}
                  </option>
                ))}
              </select>
              {spec ? <span className="hint">{spec.tagline}</span> : null}
            </div>

            {spec?.supports_clean ? (
              <label className="check">
                <input
                  type="checkbox"
                  checked={opts.clean_mode}
                  onChange={(e) => void save({ clean_mode: e.target.checked })}
                  disabled={running}
                />
                <span>
                  <strong>Clean mode</strong> — leave out filler words (&ldquo;um&rdquo;, &ldquo;uh&rdquo;, false starts)
                </span>
              </label>
            ) : null}

            {spec?.family === 'cohere' ? (
              <div className="field">
                <label htmlFor="lang-select">Meeting language</label>
                <select id="lang-select" value={opts.language} onChange={(e) => void save({ language: e.target.value })} disabled={running}>
                  {COHERE_LANGUAGES.map(([code, label]) => (
                    <option key={code} value={code}>
                      {label}
                    </option>
                  ))}
                </select>
                <span className="hint">
                  Choosing the language gives the best accuracy. For meetings full of unusual names or abbreviations, a Qwen speech model takes
                  spelling hints.
                </span>
              </div>
            ) : null}

            {spec?.family === 'tinyasr' ? (
              <div className="field">
                <label htmlFor="lang-select">Meeting language</label>
                <select
                  id="lang-select"
                  value={opts.language}
                  onChange={(e) => void save({ language: e.target.value })}
                  disabled={running || spec.language_options.length < 2}
                >
                  {spec.language_options.map(([code, label]) => (
                    <option key={code} value={code}>
                      {label}
                    </option>
                  ))}
                </select>
                <span className="hint">
                  TinyASR writes down this one language and does not detect it: speech in another language is left out or written
                  wrongly.{' '}
                  <button type="button" className="link-btn" onClick={() => onGoSetup(2)}>
                    Add another language in Setup
                  </button>
                </span>
              </div>
            ) : null}

            {spec?.supports_context_prompt ? (
              <div className="field highlight-field">
                <label htmlFor="context-prompt">
                  Names &amp; jargon <span className="chip accent">Recommended</span>
                </label>
                <input
                  id="context-prompt"
                  type="text"
                  placeholder="e.g. Anirudh, Subodh, Kubernetes, Q4 roadmap"
                  value={opts.context_prompt}
                  onChange={(e) => setDraft((prev) => ({ ...prev, context_prompt: e.target.value }))}
                  onBlur={(e) => void save({ context_prompt: e.target.value })}
                  disabled={running}
                />
                <span className="hint">List teammates, clients or technical terms so they are spelled right. Remembered for next time.</span>
              </div>
            ) : null}
          </div>

          <div>
            <div className="field">
              <label htmlFor="listen-mode">What to listen to</label>
              <select
                id="listen-mode"
                value={opts.listen_mode}
                onChange={(e) => void save({ listen_mode: e.target.value as AppSettings['listen_mode'] })}
                disabled={running}
              >
                <option value="both">My microphone and the meeting audio</option>
                <option value="speakers">Meeting audio only (video, webinar, podcast)</option>
                <option value="mic">My microphone only (dictation, notes)</option>
              </select>
            </div>
            {state.devices.note ? <p className="hint device-note">{state.devices.note}</p> : null}

            <label className="check">
              <input
                type="checkbox"
                checked={opts.diarize && speakerLabels}
                onChange={(e) => void save({ diarize: e.target.checked })}
                disabled={running || !speakerLabels}
              />
              <span>
                <strong>Tell speakers apart</strong>
                {speakerLabels
                  ? ` — every voice gets its own label${state.voices.length ? `, and ${state.voices.length} remembered ${state.voices.length === 1 ? 'voice' : 'voices'} a name` : ''}`
                  : ' — not installed yet, so the others all appear as “Them”'}
              </span>
            </label>
            {!speakerLabels ? (
              <button type="button" className="link-btn under-check" onClick={() => onGoSetup(3)}>
                Add speaker labels in Setup
              </button>
            ) : null}

            <label className="check">
              <input type="checkbox" checked={opts.keep_audio} onChange={(e) => void save({ keep_audio: e.target.checked })} disabled={running} />
              <span>
                <strong>Keep the audio clips</strong> — needed to remember a teammate&apos;s voice, so they are recognized next time
              </span>
            </label>
          </div>
        </div>

        <details className="advanced">
          <summary className="details-summary">Audio devices &amp; your name</summary>
          <div className="grid-2">
            <div className="field">
              <label htmlFor="mic-dev">Microphone</label>
              <select id="mic-dev" value={opts.mic_device} onChange={(e) => void save({ mic_device: e.target.value })} disabled={running}>
                <option value="">System default</option>
                {state.devices.mics.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="spk-dev">Meeting audio (what you hear)</label>
              <select
                id="spk-dev"
                value={opts.speaker_device}
                onChange={(e) => void save({ speaker_device: e.target.value })}
                disabled={running}
              >
                <option value="">System default</option>
                {state.devices.speakers.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div className="row between bottom">
            <div className="field grow">
              <label htmlFor="my-name">Your name in the transcript</label>
              <input
                id="my-name"
                type="text"
                placeholder="Me"
                value={opts.my_name}
                onChange={(e) => setDraft((prev) => ({ ...prev, my_name: e.target.value }))}
                onBlur={(e) => void save({ my_name: e.target.value.trim() })}
                disabled={running}
              />
            </div>
            <button type="button" className="btn" onClick={() => void api.refreshDevices().then(onRefresh).catch(() => {})}>
              Look for devices again
            </button>
          </div>
        </details>
      </div>
    </>
  )
}
