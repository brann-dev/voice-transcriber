import { useState } from 'react'
import { api } from '../api'
import { formatBytes, friendlyHardwareSummary, hasReadyAsr, initialSetupStep } from '../logic'
import type { SetupStep } from '../logic'
import type { AppStateSnapshot, ModelItem } from '../types'

interface Props {
  state: AppStateSnapshot
  onRefresh: () => Promise<void>
  onFinish: () => void
}

export function SetupTab({ state, onRefresh, onFinish }: Props) {
  const [err, setErr] = useState('')
  const hw = state.hardware
  const dl = state.download

  const asrModels = state.catalog.filter((m) => m.kind === 'asr')
  const diarizeModel = state.catalog.find((m) => m.kind === 'diarize') || null
  const llmModels = state.catalog.filter((m) => m.kind === 'llm')

  const engineReady = Boolean(hw.llama_server)
  const asrReady = asrModels.some((m) => m.installed)
  const diarizeReady = Boolean(diarizeModel?.installed)
  const llmReady = llmModels.some((m) => m.installed)
  const readyToRecord = hasReadyAsr(state.catalog, hw.llama_server)

  const [step, setStep] = useState<SetupStep>(() => initialSetupStep(state.catalog, hw))

  const recAsr = asrModels.find((m) => m.recommended) || asrModels[0]
  const otherAsr = asrModels.filter((m) => m.id !== recAsr?.id)
  const recLlm = llmModels.find((m) => m.recommended) || llmModels[0]
  const otherLlm = llmModels.filter((m) => m.id !== recLlm?.id)

  async function runAction(fn: () => Promise<unknown>) {
    setErr('')
    try {
      await fn()
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Action failed.')
    }
  }

  function renderModelCard(item: ModelItem, hero = false) {
    return (
      <div key={item.id} className={hero ? 'model-card hero' : 'model-card'}>
        <div>
          <div className="row" style={{ justifyContent: 'space-between' }}>
            <strong>{item.name}</strong>
            {item.recommended ? <span className="chip accent">Recommended for your PC</span> : null}
          </div>
          <p className="hint" style={{ marginTop: 6 }}>
            {item.tagline}
          </p>
          <div className="chips">
            <span className="chip">~{item.size_gb} GB download</span>
            {item.supports_clean ? <span className="chip">Clean mode (&ldquo;um/uh&rdquo; removal)</span> : null}
            {item.supports_context_prompt ? <span className="chip">Custom name hints</span> : null}
          </div>
          <div className="hint">{item.languages}</div>
        </div>
        <div className="row" style={{ justifyContent: 'space-between' }}>
          <span className={item.installed ? 'chip success' : 'chip'}>
            {item.installed ? 'Downloaded ✓' : 'Not downloaded'}
          </span>
          {item.installed ? (
            <button
              className="btn"
              disabled={dl.active}
              onClick={() => {
                if (window.confirm(`Remove ${item.name} from disk?`)) {
                  void runAction(() => api.deleteModel(item.id))
                }
              }}
            >
              Remove
            </button>
          ) : (
            <button
              className={hero ? 'btn primary large' : 'btn primary'}
              disabled={dl.active}
              onClick={() => void runAction(() => api.downloadModel(item.id))}
            >
              {hero ? `Download (~${item.size_gb} GB)` : 'Download'}
            </button>
          )}
        </div>
      </div>
    )
  }

  const steps: { num: SetupStep; label: string; done: boolean; optional?: boolean }[] = [
    { num: 1, label: 'Core Engine', done: engineReady },
    { num: 2, label: 'Speech Model', done: asrReady },
    { num: 3, label: 'Speaker Labels', done: diarizeReady, optional: true },
    { num: 4, label: 'Summaries', done: llmReady, optional: true },
  ]

  return (
    <>
      {readyToRecord ? (
        <div className="banner ok">
          <div>
            <strong>You&apos;re ready to transcribe!</strong>
            <div className="hint">You can start recording now, or browse steps 3 &amp; 4 below for optional extras.</div>
          </div>
          <button className="btn primary" onClick={onFinish}>
            Start Recording →
          </button>
        </div>
      ) : null}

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
              {s.optional && !s.done ? <small className="step-opt"> (Optional)</small> : null}
            </span>
          </button>
        ))}
      </div>

      {err ? <div className="banner error">{err}</div> : null}

      {dl.active || dl.phase === 'error' || dl.phase === 'done' ? (
        <div className={dl.phase === 'error' ? 'banner error' : dl.phase === 'done' ? 'banner ok' : 'card'}>
          <div style={{ flex: 1 }}>
            <strong>{dl.label || 'Download'}</strong> — {dl.message}
            {dl.active ? (
              <>
                <div className="progress-track">
                  <div className="progress-fill" style={{ width: `${Math.max(2, dl.percent)}%` }} />
                </div>
                <div className="hint">
                  {dl.file ? `${dl.file} · ` : ''}
                  {formatBytes(dl.downloaded)}
                  {dl.total > 0 ? ` / ${formatBytes(dl.total)} (${dl.percent.toFixed(0)}%)` : ''}
                </div>
              </>
            ) : null}
          </div>
          {dl.active ? (
            <button className="btn" onClick={() => void runAction(() => api.cancelDownload())}>
              Cancel
            </button>
          ) : null}
        </div>
      ) : null}

      {step === 1 ? (
        <div className="card">
          <div className="step-kicker">Step 1 of 4 · Required</div>
          <h2>Install the private offline engine</h2>
          <p className="hint">
            Voice Transcriber runs completely on your own computer so your meetings never leave your machine. First, install the core engine below — it only takes a minute.
          </p>
          <p className="hint" style={{ marginBottom: 14 }}>
            <strong>Your computer:</strong> {friendlyHardwareSummary(hw)}
          </p>

          <div className="model-card hero" style={{ marginBottom: 12 }}>
            <div>
              <strong>Private AI Engine</strong> <span className="hint">(llama.cpp)</span>
              <p className="hint">Powers offline speech-to-text and optional local summaries using your {hw.backend === 'cuda' ? 'NVIDIA graphics card' : hw.backend === 'metal' ? 'Apple Silicon chip' : 'computer'}.</p>
            </div>
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <span className={engineReady ? 'chip success' : 'chip'}>
                {engineReady ? 'Installed ✓' : 'Required — not installed yet'}
              </span>
              <button
                className={engineReady ? 'btn' : 'btn primary large'}
                disabled={dl.active}
                onClick={() => void runAction(() => api.installRuntime('llama-server'))}
              >
                {engineReady ? 'Reinstall / Update' : 'Install Private Engine'}
              </button>
            </div>
          </div>

          <div className="model-card">
            <div>
              <strong>Audio &amp; Video File Support</strong> <span className="hint">(FFmpeg — optional, for drag &amp; drop)</span>
              <p className="hint">Needed only if you want to drop in saved MP3, M4A, MP4, or video recordings to transcribe.</p>
            </div>
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <span className={hw.ffmpeg ? 'chip success' : 'chip'}>
                {hw.ffmpeg ? 'Installed ✓' : 'Not installed'}
              </span>
              {hw.os === 'Windows' ? (
                <button
                  className={engineReady && !hw.ffmpeg ? 'btn primary' : 'btn'}
                  disabled={dl.active}
                  onClick={() => void runAction(() => api.installRuntime('ffmpeg'))}
                >
                  {hw.ffmpeg ? 'Reinstall File Support' : 'Install File Support'}
                </button>
              ) : (
                <span className="hint">
                  {hw.ffmpeg ? 'Ready via system FFmpeg' : hw.os === 'Darwin' ? 'Run `brew install ffmpeg` if you want file drop' : 'Install `ffmpeg` from your package manager for file drop'}
                </span>
              )}
            </div>
          </div>

          <div className="step-footer">
            <span className="hint">{!engineReady ? 'Install the Private AI Engine above to continue.' : 'Step 1 complete!'}</span>
            <button className="btn primary large" disabled={!engineReady} onClick={() => setStep(2)}>
              Next: Pick a Speech Model →
            </button>
          </div>
        </div>
      ) : null}

      {step === 2 ? (
        <div className="card">
          <div className="step-kicker">Step 2 of 4 · Required</div>
          <h2>Download a speech-to-text model</h2>
          <p className="hint">
            This is the AI model that listens to voices and turns them into a written transcript. We highlighted the best match for your computer below — just download one to get started.
          </p>

          {recAsr ? <div style={{ marginTop: 12 }}>{renderModelCard(recAsr, true)}</div> : null}

          {otherAsr.length > 0 ? (
            <details style={{ marginTop: 14 }} open={otherAsr.some((m) => m.installed)}>
              <summary className="hint" style={{ cursor: 'pointer', fontWeight: 600 }}>
                More speech models (52 languages, custom spelling hints, or lighter sizes)
              </summary>
              <div className="grid-2" style={{ marginTop: 10 }}>
                {otherAsr.map((item) => renderModelCard(item))}
              </div>
            </details>
          ) : null}

          <div className="step-footer">
            <button className="btn" onClick={() => setStep(1)}>
              ← Back
            </button>
            <button className="btn primary large" disabled={!asrReady} onClick={() => setStep(3)}>
              Next: Speaker Labels →
            </button>
          </div>
        </div>
      ) : null}

      {step === 3 ? (
        <div className="card">
          <div className="step-kicker">Step 3 of 4 · Optional</div>
          <h2>Tell different people apart (Speaker Labels)</h2>
          <p className="hint">
            Want your transcript to show <strong>who</strong> said each line when several people are talking on a call? This small add-on listens to voice tones on your CPU (so it won&apos;t slow down your graphics card) to separate up to 8 people — and later you can save teammates&apos; voices so it labels them by name automatically.
          </p>

          <div className="compare-grid">
            <div className="compare-box">
              <strong>Without Speaker Labels</strong>
              <p className="hint">Your mic is &ldquo;Me&rdquo;; everyone else is &ldquo;Them&rdquo;.</p>
              <div className="sample-lines">
                <div><code>10:02</code> <b>Me:</b> Are we ready for Friday?</div>
                <div><code>10:05</code> <b>Them:</b> Yep, the slides are done.</div>
                <div><code>10:08</code> <b>Them:</b> I&apos;ll send the link right after.</div>
              </div>
            </div>
            <div className="compare-box highlight">
              <strong>With Speaker Labels (~450 MB)</strong>
              <p className="hint">Separates voices automatically (and learns saved names).</p>
              <div className="sample-lines">
                <div><code>10:02</code> <b>Me:</b> Are we ready for Friday?</div>
                <div><code>10:05</code> <b>Speaker 1:</b> Yep, the slides are done.</div>
                <div><code>10:08</code> <b>Speaker 2:</b> I&apos;ll send the link right after.</div>
              </div>
            </div>
          </div>

          {hw.diarize_runtime.available ? (
            diarizeModel ? (
              <div style={{ marginTop: 14 }}>{renderModelCard(diarizeModel, true)}</div>
            ) : null
          ) : (
            <div className="banner warn" style={{ marginTop: 14 }}>
              <div>
                <strong>Speaker separation isn&apos;t bundled in this lightweight build.</strong>
                <div className="hint">
                  You can skip this step — recording and transcribing still work great using &ldquo;Me&rdquo; and &ldquo;Them&rdquo; labels.
                </div>
                <details style={{ marginTop: 6 }}>
                  <summary className="hint" style={{ cursor: 'pointer' }}>
                    Technical details (for running from source)
                  </summary>
                  <div className="hint">
                    Missing Python packages: {hw.diarize_runtime.missing.join(', ')}. Install <code>requirements-diarize.txt</code> and restart to enable speaker labels.
                  </div>
                </details>
              </div>
            </div>
          )}

          <div className="step-footer">
            <button className="btn" onClick={() => setStep(2)}>
              ← Back
            </button>
            <button className="btn primary large" onClick={() => setStep(4)}>
              {diarizeReady ? 'Next: Meeting Summaries →' : 'Skip for now →'}
            </button>
          </div>
        </div>
      ) : null}

      {step === 4 ? (
        <div className="card">
          <div className="step-kicker">Step 4 of 4 · Optional</div>
          <h2>Meeting summaries &amp; standup notes</h2>
          <p className="hint">
            You already have two ways to turn a transcript into a clean summary — pick whichever fits you best:
          </p>

          <div className="compare-grid" style={{ marginBottom: 14 }}>
            <div className="compare-box highlight">
              <strong>Option A: Copy into ChatGPT / Claude / Gemini</strong>
              <p className="hint">
                <strong>Ready right now (no download).</strong> Open any finished transcript and click <em>Copy + AI Summary Prompt</em> to paste straight into your favorite AI chat.
              </p>
            </div>
            <div className="compare-box">
              <strong>Option B: 100% Offline Local Summaries</strong>
              <p className="hint">
                <strong>Optional (~3.0 GB download).</strong> Runs completely offline on your computer after the meeting ends so even your recaps never leave your PC.
              </p>
            </div>
          </div>

          {recLlm ? renderModelCard(recLlm, false) : null}

          {otherLlm.length > 0 ? (
            <details style={{ marginTop: 12 }} open={otherLlm.some((m) => m.installed)}>
              <summary className="hint" style={{ cursor: 'pointer', fontWeight: 600 }}>
                Alternative offline summary writer
              </summary>
              <div style={{ marginTop: 10 }}>{otherLlm.map((item) => renderModelCard(item))}</div>
            </details>
          ) : null}

          <div className="step-footer">
            <button className="btn" onClick={() => setStep(3)}>
              ← Back
            </button>
            <button className="btn primary large" disabled={!readyToRecord} onClick={onFinish}>
              Finish &amp; Start Recording →
            </button>
          </div>
        </div>
      ) : null}
    </>
  )
}
