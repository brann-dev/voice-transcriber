import { useEffect, useRef, useState } from 'react'
import type { DragEvent } from 'react'
import { api } from '../api'
import { COHERE_LANGUAGES, firstInstalledModel, formatClock, hasReadyAsr, speakerCounts } from '../logic'
import type { AppSettings, AppStateSnapshot } from '../types'

interface Props {
  state: AppStateSnapshot
  onRefresh: () => Promise<void>
  onGoSetup: () => void
  onOpenTranscript: (file: string) => void
}

export function MeetingTab({ state, onRefresh, onGoSetup, onOpenTranscript }: Props) {
  const asrModels = state.catalog.filter((m) => m.kind === 'asr')
  const ready = hasReadyAsr(state.catalog, state.hardware.llama_server)
  const live = state.live
  const isRunning = Boolean(live && live.phase !== 'done' && live.phase !== 'error')

  const [asrModel, setAsrModel] = useState(() => firstInstalledModel(state.catalog, 'asr', state.settings.asr_model))
  const [listenMode, setListenMode] = useState<AppSettings['listen_mode']>(state.settings.listen_mode)
  const [cleanMode, setCleanMode] = useState(state.settings.clean_mode)
  const [language, setLanguage] = useState(state.settings.language)
  const [contextPrompt, setContextPrompt] = useState(state.settings.context_prompt)
  const [diarize, setDiarize] = useState(state.settings.diarize)
  const [keepAudio, setKeepAudio] = useState(state.settings.keep_audio)
  const [micDevice, setMicDevice] = useState(state.settings.mic_device)
  const [speakerDevice, setSpeakerDevice] = useState(state.settings.speaker_device)
  const [myName, setMyName] = useState(state.settings.my_name)

  const [busy, setBusy] = useState('')
  const [err, setErr] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [dismissedId, setDismissedId] = useState(0)
  const [now, setNow] = useState(() => Date.now())
  const fileInputRef = useRef<HTMLInputElement>(null)
  const transcriptRef = useRef<HTMLDivElement>(null)

  const selectedSpec = asrModels.find((m) => m.id === asrModel) || asrModels[0]
  const selectedReady = Boolean(state.hardware.llama_server) && Boolean(selectedSpec?.installed)
  const fileReady = selectedReady && Boolean(state.hardware.ffmpeg)
  const diarizeModelInstalled = state.catalog.some((m) => m.kind === 'diarize' && m.installed)
  const installedAsrKey = asrModels.filter((m) => m.installed).map((m) => m.id).join(',')

  useEffect(() => {
    if (!selectedSpec?.installed) {
      const fallback = firstInstalledModel(state.catalog, 'asr', asrModel)
      if (fallback !== asrModel) setAsrModel(fallback)
    }
  }, [installedAsrKey])

  useEffect(() => {
    if (!isRunning) return
    const timer = window.setInterval(() => setNow(Date.now()), 500)
    return () => clearInterval(timer)
  }, [isRunning])

  useEffect(() => {
    const box = transcriptRef.current
    if (box) box.scrollTop = box.scrollHeight
  }, [live?.lines.length])

  const currentOpts = (): Partial<AppSettings> => ({
    asr_model: asrModel,
    listen_mode: listenMode,
    clean_mode: cleanMode,
    language,
    context_prompt: contextPrompt,
    diarize,
    keep_audio: keepAudio,
    mic_device: micDevice,
    speaker_device: speakerDevice,
    my_name: myName,
  })

  async function startLive() {
    setErr('')
    setBusy('Starting…')
    try {
      await api.startSession(currentOpts())
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not start recording.')
    } finally {
      setBusy('')
    }
  }

  async function stopLive() {
    setErr('')
    setBusy('Stopping…')
    try {
      await api.stopSession()
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not stop recording.')
    } finally {
      setBusy('')
    }
  }

  async function handleFile(file: File | null) {
    if (!file) return
    setErr('')
    setBusy(`Uploading ${file.name}…`)
    try {
      await api.uploadFile(file, currentOpts())
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Could not transcribe file.')
    } finally {
      setBusy('')
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault()
    setDragOver(false)
    if (isRunning || !fileReady) return
    const file = e.dataTransfer.files?.[0] || null
    void handleFile(file)
  }

  async function refreshDevices() {
    try {
      await api.refreshDevices()
      await onRefresh()
    } catch {
      /* ignore */
    }
  }

  const elapsed = live
    ? isRunning
      ? Math.max(live.seconds, Math.round(now / 1000 - live.began))
      : live.seconds
    : 0

  const speakers = live ? speakerCounts(live.lines) : []

  return (
    <>
      {!ready ? (
        <div className="banner warn">
          <div>
            <strong>Finish quick setup before your first recording.</strong>
            <div className="hint">
              A guided 2-minute setup installs {!state.hardware.llama_server ? 'the offline speech engine and ' : ''}a speech model on your computer.
            </div>
          </div>
          <button className="btn primary" onClick={onGoSetup}>
            Continue Setup
          </button>
        </div>
      ) : null}

      {err ? <div className="banner error">{err}</div> : null}

      {live && (isRunning || (live.id !== dismissedId && (live.phase === 'done' || live.phase === 'error'))) ? (
        <div className="card">
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <div className="row">
              <span className="clock">{formatClock(elapsed)}</span>
              <div>
                <strong>
                  {live.phase === 'starting' && 'Loading speech model…'}
                  {live.phase === 'listening' && 'Listening & transcribing'}
                  {live.phase === 'stopping' && 'Finishing the last few seconds…'}
                  {live.phase === 'done' && 'Transcript saved'}
                  {live.phase === 'error' && 'Stopped with an error'}
                </strong>
                <div className="hint">{live.about}</div>
              </div>
            </div>
            <div className="row">
              {isRunning ? (
                <button className="btn danger large" disabled={Boolean(busy) || live.phase === 'stopping'} onClick={stopLive}>
                  {live.phase === 'stopping' ? 'Finishing…' : 'Stop Recording'}
                </button>
              ) : (
                <>
                  {live.file ? (
                    <button className="btn primary" onClick={() => onOpenTranscript(live.file)}>
                      Open &amp; Summarize Transcript
                    </button>
                  ) : null}
                  <button className="btn" onClick={() => setDismissedId(live.id)}>
                    Dismiss
                  </button>
                </>
              )}
            </div>
          </div>

          {speakers.length > 0 ? (
            <div className="chips">
              {speakers.map((s) => (
                <span key={s.who} className={isRunning && s.last ? 'chip accent' : 'chip'}>
                  {s.who}: {s.count} {s.count === 1 ? 'line' : 'lines'}
                </span>
              ))}
            </div>
          ) : null}

          {live.messages.length > 0 ? (
            <div style={{ margin: '8px 0' }}>
              {live.messages.slice(-4).map((msg, i) => (
                <div key={i} className="hint">
                  {msg}
                </div>
              ))}
            </div>
          ) : null}

          {live.lines.length > 0 ? (
            <div className="transcript-box" ref={transcriptRef}>
              {live.lines.map((line, idx) => (
                <p key={idx} className="line">
                  <time>{line.time}</time>
                  <b>{line.who}:</b>
                  {line.text}
                </p>
              ))}
            </div>
          ) : isRunning ? (
            <p className="hint">Lines will appear here automatically at each pause or speaker change.</p>
          ) : live.phase === 'done' ? (
            <p className="hint">No speech was detected in this recording.</p>
          ) : null}
        </div>
      ) : null}

      <div className="card">
        <div className="grid-2">
          <div>
            <h2>Record a live meeting</h2>
            <p className="hint">
              Captures your microphone and meeting audio directly — nothing joins the call, and nothing leaves your computer. Wear headphones so others aren&apos;t heard twice.
            </p>
            <button
              className="btn primary large"
              disabled={!selectedReady || isRunning || Boolean(busy)}
              onClick={startLive}
              style={{ marginTop: 8 }}
            >
              {busy || 'Start Meeting Recording'}
            </button>
            {ready && !selectedReady && selectedSpec ? (
              <p className="hint" style={{ marginTop: 8 }}>
                {selectedSpec.name} isn&apos;t downloaded yet.{' '}
                <button type="button" className="btn" style={{ padding: '3px 9px', fontSize: '0.82rem' }} onClick={onGoSetup}>
                  Download in Setup
                </button>
              </p>
            ) : null}
          </div>

          <div>
            <h2>Or drop an audio / video file</h2>
            <div
              className={`dropzone${dragOver ? ' over' : ''}${isRunning || !fileReady ? ' disabled' : ''}`}
              onDragOver={(e) => {
                e.preventDefault()
                if (!isRunning && fileReady) setDragOver(true)
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={onDrop}
              onClick={() => !isRunning && fileReady && fileInputRef.current?.click()}
            >
              <strong>Drag &amp; drop a recording here</strong>
              <div className="hint">MP3, WAV, M4A, MP4, MKV, OGG, FLAC, WebM — or click to browse</div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".wav,.mp3,.m4a,.mp4,.mkv,.mov,.ogg,.opus,.flac,.webm,.aac,.wma"
                style={{ display: 'none' }}
                onChange={(e) => void handleFile(e.target.files?.[0] || null)}
              />
            </div>
            {!state.hardware.ffmpeg ? (
              <p className="hint" style={{ marginTop: 8 }}>
                File support (FFmpeg) is needed for MP3/MP4 recordings.{' '}
                <button type="button" className="btn" style={{ padding: '3px 9px', fontSize: '0.82rem' }} onClick={onGoSetup}>
                  Install in Setup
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
              <label htmlFor="asr-select">Speech Model</label>
              <select id="asr-select" value={asrModel} onChange={(e) => setAsrModel(e.target.value)} disabled={isRunning}>
                {asrModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} {m.installed ? '✓' : '(not downloaded)'}
                  </option>
                ))}
              </select>
              {selectedSpec ? <span className="hint">{selectedSpec.tagline}</span> : null}
            </div>

            {selectedSpec?.supports_clean ? (
              <label className="check">
                <input
                  type="checkbox"
                  checked={cleanMode}
                  onChange={(e) => setCleanMode(e.target.checked)}
                  disabled={isRunning}
                />
                <span>
                  <strong>Clean mode</strong> — strip filler words (&ldquo;um&rdquo;, &ldquo;uh&rdquo;, false starts)
                </span>
              </label>
            ) : null}

            {selectedSpec?.family === 'cohere' ? (
              <>
                <div className="field">
                  <label htmlFor="lang-select">Meeting language (pick English if your calls are in English for best accuracy)</label>
                  <select id="lang-select" value={language} onChange={(e) => setLanguage(e.target.value)} disabled={isRunning}>
                    {COHERE_LANGUAGES.map(([code, label]) => (
                      <option key={code} value={code}>
                        {label}
                      </option>
                    ))}
                  </select>
                </div>
                <p className="hint" style={{ marginTop: 4 }}>
                  Note: Cohere does not support custom name or jargon hints — switch to <strong>Qwen3-ASR</strong> for meetings with unusual names or acronyms.
                </p>
              </>
            ) : null}

            {selectedSpec?.supports_context_prompt ? (
              <div className="field highlight-field">
                <label htmlFor="context-prompt">
                  Custom names &amp; jargon <span className="chip accent" style={{ marginLeft: 4 }}>Recommended</span>
                </label>
                <input
                  id="context-prompt"
                  type="text"
                  placeholder="e.g. Anirudh, Subodh, Kubernetes, Q4 roadmap"
                  value={contextPrompt}
                  onChange={(e) => setContextPrompt(e.target.value)}
                  disabled={isRunning}
                />
                <span className="hint">List teammates&apos; names, clients, or technical terms so Qwen3-ASR spells them accurately. Saved automatically for next time.</span>
              </div>
            ) : null}
          </div>

          <div>
            <div className="field">
              <label htmlFor="listen-mode">What to listen to</label>
              <select
                id="listen-mode"
                value={listenMode}
                onChange={(e) => setListenMode(e.target.value as AppSettings['listen_mode'])}
                disabled={isRunning}
              >
                <option value="both">My Microphone + Meeting Audio (Speakers)</option>
                <option value="speakers">Meeting Audio Only (video, webinar, podcast)</option>
                <option value="mic">My Microphone Only (dictation, solo notes)</option>
              </select>
            </div>

            <label className="check">
              <input type="checkbox" checked={diarize} onChange={(e) => setDiarize(e.target.checked)} disabled={isRunning} />
              <span>
                <strong>Tell different speakers apart</strong> (Speaker 1, Speaker 2, + {state.voices.length} saved{' '}
                {state.voices.length === 1 ? 'voice' : 'voices'})
                {!diarizeModelInstalled ? (
                  <div className="hint">Optional — download Speaker Labels in Setup to separate multiple voices (otherwise others show as &ldquo;Them&rdquo;).</div>
                ) : null}
              </span>
            </label>

            <label className="check">
              <input type="checkbox" checked={keepAudio} onChange={(e) => setKeepAudio(e.target.checked)} disabled={isRunning} />
              <span>
                <strong>Keep audio clips</strong> (needed to save teammate voices for automatic naming next time)
              </span>
            </label>
          </div>
        </div>

        <details style={{ marginTop: 10 }}>
          <summary className="hint" style={{ cursor: 'pointer' }}>
            Audio devices &amp; your name
          </summary>
          <div className="grid-2" style={{ marginTop: 10 }}>
            <div className="field">
              <label htmlFor="mic-dev">Microphone</label>
              <select id="mic-dev" value={micDevice} onChange={(e) => setMicDevice(e.target.value)} disabled={isRunning}>
                <option value="">Default microphone</option>
                {state.devices.mics.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="spk-dev">Computer audio (what you hear in headphones/speakers)</label>
              <select id="spk-dev" value={speakerDevice} onChange={(e) => setSpeakerDevice(e.target.value)} disabled={isRunning}>
                <option value="">Default speakers</option>
                {state.devices.speakers.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.label}
                  </option>
                ))}
              </select>
            </div>
          </div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <div className="field" style={{ flex: 1, minWidth: 220, marginBottom: 0 }}>
              <label htmlFor="my-name">Label for your microphone (default: Me)</label>
              <input
                id="my-name"
                type="text"
                placeholder="Me"
                value={myName}
                onChange={(e) => setMyName(e.target.value)}
                disabled={isRunning}
              />
            </div>
            <button className="btn" type="button" onClick={refreshDevices}>
              Refresh Devices
            </button>
          </div>
          {state.devices.note ? <p className="hint">{state.devices.note}</p> : null}
        </details>
      </div>
    </>
  )
}
