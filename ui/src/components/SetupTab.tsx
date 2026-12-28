import { useState } from 'react'
import { api } from '../api'
import { formatBytes } from '../logic'
import type { AppStateSnapshot, ModelItem } from '../types'

interface Props {
  state: AppStateSnapshot
  onRefresh: () => Promise<void>
}

export function SetupTab({ state, onRefresh }: Props) {
  const [err, setErr] = useState('')
  const hw = state.hardware
  const dl = state.download

  async function runAction(fn: () => Promise<unknown>) {
    setErr('')
    try {
      await fn()
      await onRefresh()
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Action failed.')
    }
  }

  const sections: { title: string; subtitle: string; items: ModelItem[] }[] = [
    {
      title: 'Speech-to-Text Models (pick at least one)',
      subtitle: 'Cohere Transcribe 2.0 excels on English & call audio; Qwen3-ASR covers 52 languages and custom names.',
      items: state.catalog.filter((m) => m.kind === 'asr'),
    },
    {
      title: 'Speaker Identification (optional, runs on CPU)',
      subtitle: 'Separates up to 8 speakers and learns saved teammate voices without using GPU memory.',
      items: state.catalog.filter((m) => m.kind === 'diarize'),
    },
    {
      title: 'Offline Summary & Standup Notes Models (optional)',
      subtitle: 'Loaded only after a meeting stops so it never competes with transcription for GPU memory.',
      items: state.catalog.filter((m) => m.kind === 'llm'),
    },
  ]

  return (
    <>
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

      <div className="card">
        <h2>Your Computer &amp; Core Engines</h2>
        <div className="chips">
          <span className="chip">{hw.os} ({hw.platform_tag})</span>
          <span className="chip accent">{hw.gpu_label}</span>
          {hw.ram_gb ? <span className="chip">{hw.ram_gb} GB RAM</span> : null}
          <span className="chip">{hw.cpu_cores} CPU threads</span>
        </div>

        <div className="grid-2" style={{ marginTop: 12 }}>
          <div className="model-card">
            <div>
              <strong>llama.cpp Server (Required)</strong>
              <p className="hint">Runs both speech transcription and local AI summaries privately on your {hw.backend.toUpperCase()} hardware.</p>
            </div>
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <span className={hw.llama_server ? 'chip success' : 'chip'}>
                {hw.llama_server ? 'Installed ✓' : 'Not installed'}
              </span>
              <button
                className="btn primary"
                disabled={dl.active}
                onClick={() => void runAction(() => api.installRuntime('llama-server'))}
              >
                {hw.llama_server ? 'Reinstall / Update' : 'Install llama.cpp'}
              </button>
            </div>
          </div>

          <div className="model-card">
            <div>
              <strong>FFmpeg (For Audio/Video File Drop)</strong>
              <p className="hint">Decodes MP3, M4A, MP4, MKV, and other dragged-in recordings.</p>
            </div>
            <div className="row" style={{ justifyContent: 'space-between' }}>
              <span className={hw.ffmpeg ? 'chip success' : 'chip'}>
                {hw.ffmpeg ? 'Installed ✓' : 'Not found'}
              </span>
              {hw.os === 'Windows' ? (
                <button
                  className="btn"
                  disabled={dl.active}
                  onClick={() => void runAction(() => api.installRuntime('ffmpeg'))}
                >
                  {hw.ffmpeg ? 'Reinstall FFmpeg' : 'Install FFmpeg'}
                </button>
              ) : (
                <span className="hint">{hw.os === 'Darwin' ? 'brew install ffmpeg' : 'Install via system package manager'}</span>
              )}
            </div>
          </div>
        </div>

        {!hw.diarize_runtime.available ? (
          <p className="hint" style={{ marginTop: 10 }}>
            Optional speaker labels runtime not installed in Python ({hw.diarize_runtime.missing.join(', ')}). Live &amp; file transcription work without it; install <code>requirements-diarize.txt</code> if you want automatic speaker separation.
          </p>
        ) : null}
      </div>

      {sections.map((section) => (
        <div key={section.title} className="card">
          <h2>{section.title}</h2>
          <p className="hint">{section.subtitle}</p>
          <div className="grid-2" style={{ marginTop: 10 }}>
            {section.items.map((item) => (
              <div key={item.id} className="model-card">
                <div>
                  <div className="row" style={{ justifyContent: 'space-between' }}>
                    <strong>{item.name}</strong>
                    {item.recommended ? <span className="chip accent">Recommended</span> : null}
                  </div>
                  <p className="hint" style={{ marginTop: 6 }}>{item.tagline}</p>
                  <div className="chips">
                    <span className="chip">~{item.size_gb} GB</span>
                    <span className="chip">{item.license}</span>
                    {item.supports_clean ? <span className="chip">Clean mode</span> : null}
                    {item.supports_context_prompt ? <span className="chip">Custom names</span> : null}
                  </div>
                  <div className="hint">{item.languages}</div>
                </div>
                <div className="row" style={{ justifyContent: 'space-between' }}>
                  <span className={item.installed ? 'chip success' : 'chip'}>
                    {item.installed ? 'Downloaded ✓' : 'Not downloaded'}
                  </span>
                  <div className="row">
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
                        className="btn primary"
                        disabled={dl.active}
                        onClick={() => void runAction(() => api.downloadModel(item.id))}
                      >
                        Download
                      </button>
                    )}
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      ))}
    </>
  )
}
