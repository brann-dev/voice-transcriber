import { useEffect, useRef } from 'react'
import { useNow } from '../hooks'
import { fileProgress, formatClock, isRunning, speakerCounts, splitError } from '../logic'
import type { LiveSession } from '../types'
import { ErrorText, ProgressBar, TranscriptLines } from './common'
import { LevelMeters } from './LevelMeters'

interface Props {
  live: LiveSession
  myName: string
  stopping: boolean
  onStop: () => void
  onOpen: (file: string) => void
  onDismiss: () => void
}

function parts(count: number): string {
  return `${count} ${count === 1 ? 'part' : 'parts'}`
}

function headline(live: LiveSession): string {
  const file = live.kind === 'file'
  switch (live.phase) {
    case 'starting':
      return 'Loading the speech model… (the first time takes longest)'
    case 'listening':
      return file ? 'Writing down the recording' : 'Listening and writing down'
    case 'stopping':
      return live.pending > 0 ? `Finishing… ${parts(live.pending)} left to write down` : 'Finishing…'
    case 'done':
      return live.file ? 'Transcript saved' : 'Nothing to save'
    case 'error':
      if (!live.count) return file ? 'The recording could not be written down' : 'The recording could not start'
      return file ? 'The recording could not be finished' : 'The recording stopped'
  }
}

/** The meeting or file being written down right now, or the one that has just ended. */
export function LiveCard({ live, myName, stopping, onStop, onOpen, onDismiss }: Props) {
  const running = isRunning(live)
  const isFile = live.kind === 'file'
  const now = useNow(running)
  const box = useRef<HTMLDivElement>(null)
  const atEnd = useRef(true)

  // Follow the newest line, but not while someone has scrolled up to read.
  useEffect(() => {
    if (box.current && atEnd.current) box.current.scrollTop = box.current.scrollHeight
  }, [live.lines.length])

  const elapsed = running ? Math.max(live.seconds, Math.round(now / 1000 - live.began)) : live.seconds
  const progress = fileProgress(live)
  const speakers = speakerCounts(live.lines)
  const lastMessage = live.messages[live.messages.length - 1] ?? ''
  const nothingSaved = live.phase === 'done' && !live.file
  const log = nothingSaved ? live.messages.slice(-4, -1) : live.messages.slice(-4)

  const clock = isFile && running && progress.known ? `${progress.percent}%` : formatClock(elapsed)
  const stopLabel = live.phase === 'stopping' ? 'Finishing…' : live.phase === 'starting' ? 'Cancel' : isFile ? 'Stop' : 'Stop recording'

  return (
    <section className="card" aria-label={isFile ? 'Recording being written down' : 'Meeting being recorded'}>
      <div className="row between">
        <div className="row live-head">
          <span className="clock">{clock}</span>
          <div>
            <strong>{headline(live)}</strong>
            <div className="hint">{live.about}</div>
          </div>
        </div>
        <div className="row">
          {running ? (
            <button
              type="button"
              className={live.phase === 'starting' || isFile ? 'btn large' : 'btn danger large'}
              disabled={stopping || live.phase === 'stopping'}
              onClick={onStop}
            >
              {stopLabel}
            </button>
          ) : (
            <>
              {live.file ? (
                <button type="button" className="btn primary" onClick={() => onOpen(live.file)}>
                  Open transcript
                </button>
              ) : null}
              <button type="button" className="btn" onClick={onDismiss}>
                Dismiss
              </button>
            </>
          )}
        </div>
      </div>

      {live.phase === 'error' ? (
        <div className="banner error live-note" role="alert">
          <ErrorText text={live.error || 'Something went wrong.'} />
          {live.file ? <div className="hint">What was written down until then is saved.</div> : null}
        </div>
      ) : null}
      {nothingSaved ? <p className="live-note">{lastMessage || 'No speech was heard, so no transcript was saved.'}</p> : null}

      {live.phase === 'listening' && !isFile ? <LevelMeters /> : null}
      {live.phase === 'listening' && !isFile && live.pending >= 3 ? (
        <p className="hint">Catching up — {live.pending} parts waiting to be written down.</p>
      ) : null}

      {isFile && (live.phase === 'listening' || live.phase === 'stopping') ? (
        <div className="live-note">
          <ProgressBar percent={progress.percent} moving={!progress.known} label="How much is written down" />
          <div className="hint num">
            {[progress.label, `${live.count} ${live.count === 1 ? 'line' : 'lines'}`].filter(Boolean).join(' · ')}
          </div>
        </div>
      ) : null}

      {speakers.length > 0 ? (
        <div className="chips">
          {speakers.map((s) => (
            <span key={s.who} className={running && s.last ? 'chip accent' : 'chip'}>
              {s.who}: {s.count} {s.count === 1 ? 'line' : 'lines'}
            </span>
          ))}
        </div>
      ) : null}

      {log.length > 0 ? (
        <div className="activity" role="log">
          {log.map((msg, i) => (
            <div key={live.messages.length - log.length + i} className="hint">
              {splitError(msg).message}
            </div>
          ))}
        </div>
      ) : null}

      {live.lines.length > 0 ? (
        <div
          className="transcript-box"
          ref={box}
          onScroll={(e) => {
            const el = e.currentTarget
            atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40
          }}
        >
          <TranscriptLines lines={live.lines} myName={myName} />
        </div>
      ) : live.phase === 'listening' ? (
        <p className="hint">Lines appear here at each pause or change of speaker.</p>
      ) : null}
    </section>
  )
}
