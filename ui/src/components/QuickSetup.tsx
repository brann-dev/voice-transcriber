import { useState } from 'react'
import { api } from '../api'
import { errorText } from '../hooks'
import { installToRepeat, startInstall } from '../installs'
import type { Install } from '../installs'
import {
  canRecord,
  downloadMessage,
  downloadedLabel,
  formatGb,
  friendlyHardwareSummary,
  installStatus,
  needsMacAudioTool,
  quickSetupTotalGb,
} from '../logic'
import type { AppStateSnapshot, DownloadState, QuickItem } from '../types'
import { ErrorBanner, ErrorText, ProgressBar } from './common'

interface Props {
  state: AppStateSnapshot
  onRefresh: () => Promise<void>
  onFinish: () => void
  /** Opens the tiny speech model in the steps below; left out where this copy of the app cannot run it. */
  onChooseTiny?: () => void
}

/** How far the running download is, with what still waits behind it. */
function DownloadProgress({ dl, onCancel }: { dl: DownloadState; onCancel: () => void }) {
  const step = Math.min(dl.batch_done + 1, dl.batch_total)
  const moving = dl.indeterminate || dl.total <= 0
  const facts = [downloadMessage(dl), downloadedLabel(dl)].filter(Boolean).join(' · ')
  return (
    <div className="download-panel">
      <div className="row between">
        <strong>{dl.batch_total > 1 ? `Step ${step} of ${dl.batch_total}: ${dl.label}` : dl.label}</strong>
        {moving ? null : <span className="hint num">{Math.floor(dl.percent)}%</span>}
      </div>
      <ProgressBar percent={dl.percent} moving={moving} label={dl.label} />
      <div className="row between download-foot">
        <div>
          <div className="hint num">{facts}</div>
          {dl.queue.length > 0 ? <div className="hint">Still to come: {dl.queue.map((job) => job.label).join(', ')}</div> : null}
        </div>
        <button type="button" className="btn" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  )
}

function ItemState({ item, dl }: { item: QuickItem; dl: DownloadState }) {
  const status = installStatus(item.target, item.done, dl)
  if (status === 'active') return <span className="chip accent">Installing…</span>
  if (status === 'waiting') return <span className="chip">Waiting…</span>
  if (status === 'done') return <span className="chip success">Ready ✓</span>
  return <span className="quick-size">{formatGb(item.size_gb)}</span>
}

/** The one card a newcomer needs: what will be installed, one button, and then "ready". */
export function QuickSetup({ state, onRefresh, onFinish, onChooseTiny }: Props) {
  const { quick_setup: quick, download: dl, hardware: hw } = state
  const [choice, setChoice] = useState<Record<string, boolean>>({})
  const [starting, setStarting] = useState(false)
  const [err, setErr] = useState('')
  const [dismissed, setDismissed] = useState(0)

  const include = quick.optional.filter((item) => !item.done && (choice[item.target] ?? item.suggested)).map((item) => item.target)
  const failed = !dl.active && dl.phase === 'error' && dl.updated !== dismissed
  const macTool = needsMacAudioTool(hw)
  const missingExtras = quick.optional.filter((item) => !item.done && installStatus(item.target, false, dl) === 'todo')

  async function install(what: Install) {
    setErr('')
    setStarting(true)
    try {
      await startInstall(what)
      await onRefresh()
    } catch (e) {
      setErr(errorText(e, 'The download could not be started.'))
    } finally {
      setStarting(false)
    }
  }

  async function cancel() {
    setErr('')
    try {
      await api.cancelDownload()
      await onRefresh()
    } catch (e) {
      setErr(errorText(e, 'The download could not be cancelled.'))
    }
  }

  const problems = (
    <>
      <ErrorBanner text={err} onDismiss={() => setErr('')} />
      {failed ? (
        <div className="banner error" role="alert">
          <div>
            <strong>{dl.message}</strong>
            <ErrorText text={dl.error} />
          </div>
          <div className="row">
            <button
              type="button"
              className="btn primary"
              disabled={starting}
              onClick={() => void install(installToRepeat(dl, { kind: 'quick', include }))}
            >
              Try again
            </button>
            <button type="button" className="btn" onClick={() => setDismissed(dl.updated)}>
              Dismiss
            </button>
          </div>
        </div>
      ) : null}
    </>
  )

  const macNote = macTool ? (
    <div className="banner warn mac-note">
      <div>
        <strong>One thing a Mac needs from you</strong>
        <div className="hint">
          On a Mac, sound is recorded through a free tool called FFmpeg, which this app cannot install for you. Open Terminal, run{' '}
          <code>brew install ffmpeg</code> (it needs Homebrew, from brew.sh), then start Voice Transcriber again.
        </div>
      </div>
    </div>
  ) : null

  if (quick.ready) {
    return (
      <section className="card quick-card" aria-label="Quick setup">
        <div className="quick-ready">
          <span className={macTool ? 'ready-mark waiting' : 'ready-mark'} aria-hidden="true">
            {macTool ? '!' : '✓'}
          </span>
          <div>
            <h2>{macTool ? 'Almost ready.' : 'This computer is ready.'}</h2>
            <p className="hint">
              {macTool
                ? 'The models are in place. One more step, below, and you can record.'
                : 'Record a meeting, or drop in a recording you already have. Nothing you record leaves this computer.'}
            </p>
          </div>
        </div>
        {macNote}
        {problems}
        {dl.active ? <DownloadProgress dl={dl} onCancel={() => void cancel()} /> : null}
        <div className="row quick-actions">
          <button type="button" className="btn primary large" disabled={macTool} onClick={onFinish}>
            Start recording
          </button>
          {missingExtras.map((item) => (
            <button
              key={item.target}
              type="button"
              className="btn large"
              disabled={starting}
              onClick={() => void install({ kind: 'quick', include: [item.target] })}
            >
              Add {item.label.charAt(0).toLowerCase() + item.label.slice(1)} — {formatGb(item.size_gb)}
            </button>
          ))}
        </div>
      </section>
    )
  }

  return (
    <section className="card quick-card" aria-label="Quick setup">
      <div className="step-kicker">Quick setup · Recommended</div>
      <h2>Get this computer ready with one button</h2>
      <p className="hint">
        <strong>This computer:</strong> {friendlyHardwareSummary(hw)}. The parts below were picked to match it.
      </p>

      <ul className="quick-list">
        {quick.items.map((item) => (
          <li key={item.target}>
            <div>
              <strong>{item.label}</strong>
              <div className="hint">{item.detail}</div>
            </div>
            <ItemState item={item} dl={dl} />
          </li>
        ))}
        {quick.optional.map((item) => {
          const open = installStatus(item.target, item.done, dl) === 'todo'
          return (
            <li key={item.target} className="extra">
              <label className="check">
                {open ? (
                  <input
                    type="checkbox"
                    checked={include.includes(item.target)}
                    disabled={dl.active}
                    onChange={(e) => setChoice((prev) => ({ ...prev, [item.target]: e.target.checked }))}
                  />
                ) : null}
                <span>
                  <strong>{item.label}</strong> <span className="step-opt">(optional)</span>
                  <span className="hint block">{item.detail}</span>
                </span>
              </label>
              <ItemState item={item} dl={dl} />
            </li>
          )
        })}
      </ul>

      {macNote}
      {problems}

      {dl.active ? (
        <DownloadProgress dl={dl} onCancel={() => void cancel()} />
      ) : (
        <div className="row quick-actions">
          <button
            type="button"
            className={failed ? 'btn large' : 'btn primary large'}
            disabled={starting}
            onClick={() => void install({ kind: 'quick', include })}
          >
            {starting ? 'Starting…' : `Download & install — ${formatGb(quickSetupTotalGb(quick, include))}`}
          </button>
          {canRecord(state) ? (
            <button type="button" className="btn large" onClick={onFinish}>
              Record without the rest
            </button>
          ) : null}
        </div>
      )}
      {onChooseTiny && !dl.active ? (
        <p className="hint">
          A small or old computer, or a slow connection?{' '}
          <button type="button" className="link-btn" onClick={onChooseTiny}>
            Use TinyASR instead
          </button>
          : a speech model of about 40 MB that runs on anything, in exchange for some accuracy.
        </p>
      ) : null}
      <p className="hint small-print">
        Everything is downloaded once, from GitHub and Hugging Face, and kept on this computer. Nothing you record ever leaves it.
      </p>
    </section>
  )
}
