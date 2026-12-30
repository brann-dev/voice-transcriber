import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { api } from '../api'
import { errorText } from '../hooks'
import { startInstall } from '../installs'
import type { Install } from '../installs'
import {
  canRecord,
  formatGb,
  friendlyHardwareSummary,
  initialSetupStep,
  installStatus,
  isRunning,
  meetingLanguage,
  runningModelId,
  speakerClass,
  tinyLanguageCount,
  tinyLanguages,
} from '../logic'
import type { SetupStep } from '../logic'
import type { AppStateSnapshot, DownloadState, ModelItem } from '../types'
import { ErrorBanner } from './common'
import { QuickSetup } from './QuickSetup'

interface Props {
  state: AppStateSnapshot
  /** The step a link asked for, 0 for none. */
  openStep: SetupStep | 0
  onRefresh: () => Promise<void>
  onFinish: () => void
}

const OPEN_KEY = 'vt.chooseModelsOpen'

function readOpen(): boolean | null {
  try {
    const saved = localStorage.getItem(OPEN_KEY)
    return saved === null ? null : saved === '1'
  } catch {
    return null
  }
}

function countOf(n: number, what: string): string {
  return `${n} ${what}${n === 1 ? '' : 's'}`
}

function saveOpen(open: boolean): void {
  try {
    localStorage.setItem(OPEN_KEY, open ? '1' : '0')
  } catch {
    /* only a preference */
  }
}

function Feature({ yes, children }: { yes: boolean; children: ReactNode }) {
  return (
    <li className={yes ? 'yes' : 'no'}>
      <span className="feat-mark" aria-hidden="true">
        {yes ? '✓' : '✕'}
      </span>
      <span>{children}</span>
    </li>
  )
}

function SpeechFeatureList({ item }: { item: ModelItem }) {
  if (item.family === 'cohere') {
    return (
      <ul className="feat-list">
        <Feature yes>
          {item.min_vram_gb > 0 ? 'Top accuracy for English and everyday calls' : 'Good accuracy for everyday calls, and quick on any computer'}
        </Feature>
        <Feature yes>
          <strong>Clean mode</strong> — leaves out filler words (&ldquo;um&rdquo;, &ldquo;uh&rdquo;, false starts)
        </Feature>
        <Feature yes={false}>
          <strong>No hints for names or jargon</strong> — may misspell unusual names and abbreviations
        </Feature>
      </ul>
    )
  }
  return (
    <ul className="feat-list">
      <Feature yes>
        <strong>Hints for names and jargon</strong> — list teammates, clients and abbreviations so they are spelled right
      </Feature>
      <Feature yes>
        <strong>52 languages and dialects</strong> (14 on Cohere)
      </Feature>
      <Feature yes={false}>Does not leave out &ldquo;um&rdquo; and &ldquo;uh&rdquo;</Feature>
    </ul>
  )
}

/** A download button that turns into "Waiting…" and then into progress. */
function InstallButton(props: {
  target: string
  done: boolean
  dl: DownloadState
  className?: string
  disabled?: boolean
  onClick: () => void
  children: ReactNode
}) {
  const status = installStatus(props.target, props.done, props.dl)
  if (status === 'active') {
    const known = !props.dl.indeterminate && props.dl.total > 0
    return <span className="chip accent num">{known ? `Downloading ${Math.floor(props.dl.percent)}%` : 'Installing…'}</span>
  }
  return (
    <button type="button" className={props.className ?? 'btn'} disabled={props.disabled || status === 'waiting'} onClick={props.onClick}>
      {status === 'waiting' ? 'Waiting…' : props.children}
    </button>
  )
}

/**
 * TinyASR comes as many small packs, one to six languages each. Nobody should have to read a list
 * of packs: the language is chosen, and the pack that has it is what the button downloads.
 */
function TinyAsrCard(props: {
  packs: ModelItem[]
  savedLanguage: string
  dl: DownloadState
  /** The pack to fetch, and the language it was chosen for. */
  onDownload: (pack: ModelItem, language: string) => void
  remove: (pack: ModelItem) => ReactNode
}) {
  const languages = tinyLanguages(props.packs)
  const [picked, setPicked] = useState('')
  // Until one is picked: the meeting language when TinyASR has it, else English.
  const all = { family: 'tinyasr' as const, language_options: languages.map((lang): [string, string] => [lang.code, lang.label]) }
  const code = picked || meetingLanguage(all, props.savedLanguage || 'en')
  const chosen = languages.find((lang) => lang.code === code) ?? languages[0]
  const pack = props.packs.find((m) => m.id === chosen?.pack)
  const have = props.packs.filter((m) => m.installed)
  if (!chosen || !pack) return null

  const ready = pack.installed && installStatus(`model:${pack.id}`, true, props.dl) === 'done'
  const others = pack.language_options.filter(([, label]) => label !== chosen.label).map(([, label]) => label)
  const andOthers = new Intl.ListFormat('en', { style: 'long', type: 'conjunction' }).format(others)

  return (
    <div className="model-card speech-card">
      <div className="speech-card-body">
        <div>
          <strong className="card-title">TinyASR</strong>
          <div className="chips">
            <span className="chip">Smallest download</span>
            <span className="chip">{tinyLanguageCount(languages)} languages</span>
          </div>
        </div>
        <ul className="feat-list">
          <Feature yes>
            <strong>Runs on any computer</strong> — small and old ones too, with no graphics card and without the engine
          </Feature>
          <Feature yes>
            <strong>A tiny download</strong> — about {formatGb(pack.size_gb)} for a language pack
          </Feature>
          <Feature yes={false}>
            <strong>Less accurate</strong> than the other speech models, with no clean mode and no hints for names
          </Feature>
          <Feature yes={false}>
            <strong>One language per recording</strong> — the one you choose; it does not detect the language
          </Feature>
        </ul>

        <div className="row bottom tiny-pick">
          <div className="field grow">
            <label htmlFor="tiny-language">Language to write down</label>
            <select id="tiny-language" value={chosen.code} onChange={(e) => setPicked(e.target.value)}>
              {languages.map((lang) => (
                <option key={lang.code} value={lang.code}>
                  {lang.label}
                </option>
              ))}
            </select>
          </div>
          {ready ? (
            <span className="chip success">Downloaded ✓</span>
          ) : (
            <InstallButton target={`model:${pack.id}`} done={false} dl={props.dl} className="btn primary" onClick={() => props.onDownload(pack, chosen.code)}>
              Download — {formatGb(pack.size_gb)}
            </InstallButton>
          )}
        </div>
        {others.length > 0 ? <span className="hint">The same pack also writes {andOthers}.</span> : null}

        {have.length > 0 ? (
          <div className="tiny-have">
            <strong>On this computer</strong>
            {have.map((m) => (
              <div key={m.id} className="row between">
                <span>{m.languages}</span>
                {props.remove(m)}
              </div>
            ))}
          </div>
        ) : null}
      </div>
    </div>
  )
}

export function SetupTab({ state, openStep, onRefresh, onFinish }: Props) {
  const [err, setErr] = useState('')
  const [step, setStep] = useState<SetupStep>(() => openStep || initialSetupStep(state.catalog, state.hardware))
  const [chosenOpen, setChosenOpen] = useState<boolean | null>(() => (openStep ? true : readOpen()))
  const [tinyAsked, setTinyAsked] = useState(false)
  const chooser = useRef<HTMLDetailsElement>(null)
  const open = chosenOpen ?? state.quick_setup.ready

  // A link such as "Add one in Setup" leads straight to its step.
  useEffect(() => {
    if (!openStep) return
    setStep(openStep)
    setChosenOpen(true)
    chooser.current?.scrollIntoView({ block: 'start' })
  }, [openStep])

  const hw = state.hardware
  const dl = state.download
  const running = isRunning(state.live)
  const runningModel = runningModelId(state.catalog, state.live)
  const inUse = running ? 'a recording is running' : state.busy ? 'something is being written' : ''

  const asrModels = state.catalog.filter((m) => m.kind === 'asr')
  const diarizeModel = state.catalog.find((m) => m.kind === 'diarize')
  const llmModels = state.catalog.filter((m) => m.kind === 'llm')

  const engineReady = Boolean(hw.llama_server)
  const asrReady = asrModels.some((m) => m.installed)
  const diarizeReady = Boolean(diarizeModel?.installed)
  const llmReady = llmModels.some((m) => m.installed)
  const readyToRecord = canRecord(state)

  // TinyASR is a card of its own, and only where this copy of the app can run it.
  const tinyPacks = hw.tinyasr ? asrModels.filter((m) => m.family === 'tinyasr') : []
  const tinyCount = tinyLanguageCount(tinyLanguages(tinyPacks))
  const largerAsr = asrModels.filter((m) => m.family !== 'tinyasr')

  // The two that fit this computer first, the lighter or heavier pair folded away under them.
  const fullSize = largerAsr.filter((m) => m.min_vram_gb > 0)
  const light = largerAsr.filter((m) => m.min_vram_gb <= 0)
  const primaryAsr = hw.tier === 'gpu_full' ? fullSize : light
  const secondaryAsr = hw.tier === 'gpu_full' ? light : fullSize

  const recLlm = llmModels.find((m) => m.recommended) || llmModels[0]
  const otherLlm = llmModels.filter((m) => m.id !== recLlm?.id)

  const sizeOf = (target: string) => {
    const item = state.quick_setup.items.find((i) => i.target === target)
    return item ? ` — ${formatGb(item.size_gb)}` : ''
  }

  function toggleChooser() {
    setChosenOpen(!open)
    saveOpen(!open)
  }

  /** Straight to the tiny model, for a computer the larger ones are too much for. */
  function showTiny() {
    setTinyAsked(true)
    setStep(2)
    setChosenOpen(true)
    chooser.current?.scrollIntoView({ block: 'start' })
  }

  async function act(fn: () => Promise<unknown>) {
    setErr('')
    try {
      await fn()
      await onRefresh()
    } catch (e) {
      setErr(errorText(e, 'That did not work.'))
    }
  }

  const install = (what: Install) => void act(() => startInstall(what))

  function removeButton(item: ModelItem) {
    const usedByRecording = running && (item.id === runningModel || item.kind === 'diarize')
    const why = usedByRecording ? 'In use by the recording' : state.busy ? 'Wait until the writing has finished' : ''
    const status = installStatus(`model:${item.id}`, true, dl)
    return (
      <span className="remove-wrap">
        <button
          type="button"
          className="btn"
          disabled={Boolean(why) || status !== 'done'}
          onClick={() => {
            if (window.confirm(`Remove ${item.name} from this computer? You can download it again later.`)) {
              void act(() => api.deleteModel(item.id))
            }
          }}
        >
          Remove
        </button>
        {why ? <span className="hint">{why}</span> : null}
      </span>
    )
  }

  function modelAction(item: ModelItem, className: string, label: ReactNode) {
    if (item.installed && installStatus(`model:${item.id}`, true, dl) === 'done') {
      return (
        <div className="row">
          <span className="chip success">Downloaded ✓</span>
          {removeButton(item)}
        </div>
      )
    }
    return (
      <InstallButton target={`model:${item.id}`} done={false} dl={dl} className={className} onClick={() => install({ kind: 'model', id: item.id })}>
        {label}
      </InstallButton>
    )
  }

  function renderSpeechCard(item: ModelItem, prominent = false) {
    const badgeText =
      item.family === 'cohere'
        ? item.recommended
          ? 'Best for everyday calls'
          : 'Clean mode'
        : item.recommended
          ? 'Best for names & jargon'
          : 'Name hints'
    return (
      <div key={item.id} className={prominent ? 'model-card speech-card hero' : 'model-card speech-card'}>
        <div className="speech-card-body">
          <div className="row between top">
            <div>
              <strong className="card-title">{item.name}</strong>
              <div className="chips">
                <span className={item.recommended ? 'chip accent' : 'chip'}>{badgeText}</span>
                <span className="chip">{item.family === 'cohere' ? '14 languages' : '52 languages'}</span>
              </div>
            </div>
            <div className="speech-card-action">
              {modelAction(item, prominent ? 'btn primary' : 'btn', `Download — ${formatGb(item.size_gb)}`)}
            </div>
          </div>
          <SpeechFeatureList item={item} />
        </div>
      </div>
    )
  }

  function renderSummaryCard(item: ModelItem) {
    return (
      <div key={item.id} className="model-card">
        <div>
          <div className="row between">
            <strong className="card-title">{item.name}</strong>
            {item.recommended ? <span className="chip accent">Recommended</span> : null}
          </div>
          <p className="hint">{item.tagline}</p>
        </div>
        <div className="row">{modelAction(item, 'btn primary', `Download — ${formatGb(item.size_gb)}`)}</div>
      </div>
    )
  }

  const steps: { num: SetupStep; label: string; done: boolean; optional?: boolean }[] = [
    { num: 1, label: 'Engine', done: engineReady },
    { num: 2, label: 'Speech model', done: asrReady },
    { num: 3, label: 'Speaker labels', done: diarizeReady, optional: true },
    { num: 4, label: 'Summaries', done: llmReady, optional: true },
  ]

  return (
    <>
      <QuickSetup
        state={state}
        onRefresh={onRefresh}
        onFinish={onFinish}
        onChooseTiny={tinyPacks.length > 0 && !asrReady ? showTiny : undefined}
      />

      <details className="chooser" open={open} ref={chooser}>
        <summary
          onClick={(e) => {
            e.preventDefault()
            toggleChooser()
          }}
        >
          <span className="chooser-icon" aria-hidden="true">
            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
              <line x1="4" y1="7" x2="20" y2="7" />
              <line x1="4" y1="17" x2="20" y2="17" />
              <circle cx="9" cy="7" r="2.6" fill="var(--surface)" />
              <circle cx="15" cy="17" r="2.6" fill="var(--surface)" />
            </svg>
          </span>
          <span className="chooser-text">
            <span className="chooser-title">Choose models yourself</span>
            <span className="hint">Compare the speech models, add or remove parts one by one</span>
          </span>
          <span className="fold-button">{open ? 'Hide' : 'Show the options'}</span>
        </summary>

        <div className="stepper" role="tablist" aria-label="Setup steps">
          {steps.map((s) => (
            <button
              key={s.num}
              type="button"
              role="tab"
              aria-selected={step === s.num}
              className={`step-pill${step === s.num ? ' current' : ''}${s.done ? ' done' : ''}`}
              onClick={() => setStep(s.num)}
            >
              <span className="step-num">{s.done ? '✓' : s.num}</span>
              <span>
                {s.label}
                {s.optional && !s.done ? <small className="step-opt"> (optional)</small> : null}
              </span>
            </button>
          ))}
        </div>

        <ErrorBanner text={err} onDismiss={() => setErr('')} />

        {step === 1 ? (
          <div className="card">
            <div className="step-kicker">Step 1 of 4 · Required</div>
            <h2>The engine</h2>
            <p className="hint">
              The engine is the program that runs the speech and summary models on this computer, so your meetings never have to be sent anywhere.
            </p>
            <p className="hint">
              <strong>This computer:</strong> {friendlyHardwareSummary(hw)}
            </p>

            <div className="stack-cards">
              <div className="model-card hero">
                <div>
                  <strong className="card-title">Private AI engine</strong>
                  <p className="hint">
                    Turns speech into text and writes summaries, using your{' '}
                    {hw.backend === 'cuda' ? 'NVIDIA graphics card' : hw.backend === 'metal' ? 'Apple chip' : 'computer'}.
                  </p>
                </div>
                <div className="row between">
                  <span className={engineReady ? 'chip success' : 'chip'}>{engineReady ? 'Installed ✓' : 'Not installed yet'}</span>
                  <InstallButton
                    target="runtime:llama-server"
                    done={engineReady}
                    dl={dl}
                    className={engineReady ? 'btn' : 'btn primary large'}
                    disabled={Boolean(inUse)}
                    onClick={() => install({ kind: 'runtime', which: 'llama-server' })}
                  >
                    {engineReady ? 'Reinstall / Update' : `Install the engine${sizeOf('runtime:llama-server')}`}
                  </InstallButton>
                </div>
                {inUse ? <p className="hint">The engine cannot be changed while {inUse}.</p> : null}
              </div>

              <div className="model-card">
                <div>
                  <strong className="card-title">Audio &amp; video file support</strong>
                  <p className="hint">Needed to drop in recordings you already have, such as MP3, M4A or MP4.</p>
                </div>
                <div className="row between">
                  <span className={hw.ffmpeg ? 'chip success' : 'chip'}>{hw.ffmpeg ? 'Installed ✓' : 'Not installed yet'}</span>
                  {hw.os === 'Darwin' ? (
                    hw.ffmpeg ? null : (
                      <span className="hint">
                        Run <code>brew install ffmpeg</code> in Terminal, then start the app again
                      </span>
                    )
                  ) : hw.ffmpeg && !hw.ffmpeg.startsWith(hw.data_dir) ? (
                    <span className="hint">Already on this computer</span>
                  ) : (
                    <InstallButton
                      target="runtime:ffmpeg"
                      done={Boolean(hw.ffmpeg)}
                      dl={dl}
                      className={hw.ffmpeg ? 'btn' : 'btn primary'}
                      disabled={Boolean(hw.ffmpeg) && Boolean(inUse)}
                      onClick={() => install({ kind: 'runtime', which: 'ffmpeg' })}
                    >
                      {hw.ffmpeg ? 'Reinstall' : `Install${sizeOf('runtime:ffmpeg')}`}
                    </InstallButton>
                  )}
                </div>
              </div>
            </div>

            <details className="advanced">
              <summary className="details-quiet">Details</summary>
              <p className="hint">
                The engine is llama.cpp, an open-source project; file support is FFmpeg.
                {hw.llama_server ? (
                  <>
                    {' '}
                    In use now: <code>{hw.llama_server}</code>
                    {hw.ffmpeg ? (
                      <>
                        {' '}
                        and <code>{hw.ffmpeg}</code>
                      </>
                    ) : null}
                  </>
                ) : null}
              </p>
            </details>

            <div className="step-footer">
              {!engineReady && tinyPacks.length > 0 ? (
                <span className="hint">
                  A small or old computer?{' '}
                  <button type="button" className="link-btn" onClick={showTiny}>
                    TinyASR works without the engine
                  </button>
                </span>
              ) : (
                <span />
              )}
              <button type="button" className="btn primary" disabled={!engineReady} onClick={() => setStep(2)}>
                Next: Speech model →
              </button>
            </div>
          </div>
        ) : null}

        {step === 2 ? (
          <div className="card">
            <div className="step-kicker">Step 2 of 4 · Required</div>
            <h2>The speech model</h2>
            <p className="hint">
              This is what turns speech into text. One is enough; with both you can choose per meeting. These two suit your computer best.
            </p>

            <div className="stack-cards">{primaryAsr.map((item) => renderSpeechCard(item, true))}</div>

            {secondaryAsr.length > 0 ? (
              <details className="advanced" open={secondaryAsr.some((m) => m.installed) || undefined}>
                <summary className="details-summary">
                  <span className="fold-label">
                    <strong>{countOf(secondaryAsr.length, hw.tier === 'gpu_full' ? 'lighter speech model' : 'full-size speech model')}</strong>
                    <span className="hint">
                      {hw.tier === 'gpu_full'
                        ? 'Smaller downloads, a little less accurate'
                        : 'More accurate, for computers with a strong graphics card'}
                    </span>
                  </span>
                </summary>
                <div className="stack-cards">{secondaryAsr.map((item) => renderSpeechCard(item))}</div>
              </details>
            ) : null}

            {tinyPacks.length > 0 ? (
              <details className="advanced" open={tinyAsked || hw.tier === 'cpu_light' || tinyPacks.some((m) => m.installed) || undefined}>
                <summary className="details-summary">
                  <span className="fold-label">
                    <strong>TinyASR, for small or old computers</strong>
                    <span className="hint">The smallest download, {tinyCount} languages, less accurate</span>
                  </span>
                </summary>
                <div className="stack-cards">
                  <TinyAsrCard
                    packs={tinyPacks}
                    savedLanguage={state.settings.language}
                    dl={dl}
                    onDownload={(pack, language) =>
                      // The language picked here is the one to record in: the Record page then shows it.
                      void act(async () => {
                        await api.saveSettings({ language })
                        await startInstall({ kind: 'model', id: pack.id })
                      })
                    }
                    remove={removeButton}
                  />
                </div>
              </details>
            ) : null}

            <div className="step-footer">
              <button type="button" className="btn" onClick={() => setStep(1)}>
                ← Back
              </button>
              <button type="button" className="btn primary" disabled={!asrReady} onClick={() => setStep(3)}>
                Next: Speaker labels →
              </button>
            </div>
          </div>
        ) : null}

        {step === 3 ? (
          <div className="card">
            <div className="step-kicker">Step 3 of 4 · Optional</div>
            <h2>Speaker labels</h2>
            <p className="hint">
              Shows who said each line when several people talk, up to 8 voices. It runs on the processor, so it works without a graphics card.
            </p>

            <div className="compare-grid">
              <div className="compare-box">
                <strong>Without speaker labels</strong>
                <p className="hint">You are &ldquo;Me&rdquo;; everyone else is &ldquo;Them&rdquo;.</p>
                <div className="sample-lines">
                  <div><code>10:02</code> <b className="who who-me">Me:</b> Are we ready for Friday?</div>
                  <div><code>10:05</code> <b className={speakerClass('Them', '')}>Them:</b> Yep, the slides are done.</div>
                  <div><code>10:08</code> <b className={speakerClass('Them', '')}>Them:</b> I&apos;ll send the link right after.</div>
                </div>
              </div>
              <div className="compare-box highlight">
                <strong>With speaker labels</strong>
                <p className="hint">Each voice gets its own label, which you can rename.</p>
                <div className="sample-lines">
                  <div><code>10:02</code> <b className="who who-me">Me:</b> Are we ready for Friday?</div>
                  <div><code>10:05</code> <b className="who who-0">Speaker 1:</b> Yep, the slides are done.</div>
                  <div><code>10:08</code> <b className="who who-1">Speaker 2:</b> I&apos;ll send the link right after.</div>
                </div>
              </div>
            </div>

            {diarizeModel ? (
              <div className="row step-action">
                {diarizeReady && installStatus(`model:${diarizeModel.id}`, true, dl) === 'done' ? (
                  <>
                    <span className="chip success">Installed ✓</span>
                    {removeButton(diarizeModel)}
                  </>
                ) : (
                  <InstallButton
                    target={`model:${diarizeModel.id}`}
                    done={false}
                    dl={dl}
                    className="btn primary large"
                    onClick={() => install({ kind: 'model', id: diarizeModel.id })}
                  >
                    Add speaker labels — {formatGb(diarizeModel.size_gb)}
                  </InstallButton>
                )}
              </div>
            ) : null}

            <div className="step-footer">
              <button type="button" className="btn" onClick={() => setStep(2)}>
                ← Back
              </button>
              <button type="button" className={diarizeReady ? 'btn primary' : 'btn'} onClick={() => setStep(4)}>
                {diarizeReady ? 'Next: Summaries →' : 'Skip for now →'}
              </button>
            </div>
          </div>
        ) : null}

        {step === 4 ? (
          <div className="card">
            <div className="step-kicker">Step 4 of 4 · Optional</div>
            <h2>Meeting summaries</h2>
            <p className="hint">You can leave this out. There are two ways to turn a transcript into a summary:</p>

            <div className="compare-grid">
              <div className="compare-box highlight">
                <strong>Copy it into ChatGPT or Claude</strong>
                <p className="hint">
                  Works right away, with nothing to download. Open a transcript, press <em>Copy with AI prompt</em> and paste it into the chat you
                  use. The text then goes to that service.
                </p>
              </div>
              <div className="compare-box">
                <strong>Write it on this computer</strong>
                <p className="hint">
                  Needs a summary model, downloaded once. It writes after the meeting has ended, and nothing leaves your computer.
                </p>
              </div>
            </div>

            <div className="stack-cards">{recLlm ? renderSummaryCard(recLlm) : null}</div>

            {otherLlm.length > 0 ? (
              <details className="advanced" open={otherLlm.some((m) => m.installed) || undefined}>
                <summary className="details-summary">
                  <span className="fold-label">
                    <strong>{otherLlm.length === 1 ? 'Another summary model' : countOf(otherLlm.length, 'more summary model')}</strong>
                  </span>
                </summary>
                <div className="stack-cards">{otherLlm.map((item) => renderSummaryCard(item))}</div>
              </details>
            ) : null}

            <div className="step-footer">
              <button type="button" className="btn" onClick={() => setStep(3)}>
                ← Back
              </button>
              <button type="button" className="btn primary" disabled={!readyToRecord} onClick={onFinish}>
                Finish and start recording →
              </button>
            </div>
          </div>
        ) : null}
      </details>
    </>
  )
}
