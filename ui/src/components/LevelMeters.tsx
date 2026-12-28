import { useEffect, useRef, useSyncExternalStore } from 'react'
import { useReducedMotion } from '../hooks'
import { activeSources, readLevels, subscribeLevels } from '../levels'
import type { Levels } from '../types'

/** One slim bar. It is moved directly, frame by frame: React draws it once. */
function Meter({ source, label }: { source: keyof Levels; label: string }) {
  const bar = useRef<HTMLSpanElement>(null)
  const still = useReducedMotion()

  useEffect(() => {
    let shown = 0
    let frame = 0
    const draw = (value: number) => {
      if (bar.current) bar.current.style.transform = `scaleX(${value.toFixed(3)})`
    }
    const step = () => {
      const target = readLevels()[source] ?? 0
      shown += (target - shown) * (target > shown ? 0.45 : 0.14)      // up at once, down slowly
      const arrived = Math.abs(target - shown) < 0.004
      if (arrived) shown = target
      draw(shown)
      frame = arrived ? 0 : requestAnimationFrame(step)
    }
    const onLevel = () => {
      if (still) draw(Math.round((readLevels()[source] ?? 0) * 6) / 6)    // a few steps, no gliding
      else if (!frame) frame = requestAnimationFrame(step)
    }
    onLevel()
    const stop = subscribeLevels(onLevel)
    return () => {
      stop()
      cancelAnimationFrame(frame)
    }
  }, [source, still])

  return (
    <div className="level">
      <span className="level-label">{label}</span>
      <span className="level-track" aria-hidden="true">
        <span className="level-fill" ref={bar} />
      </span>
    </div>
  )
}

export function LevelMeters() {
  const active = useSyncExternalStore(subscribeLevels, activeSources).split(' ')
  return (
    <div className="levels">
      {active.includes('mic') ? <Meter source="mic" label="Your microphone" /> : null}
      {active.includes('speakers') ? <Meter source="speakers" label="Meeting audio (what you hear)" /> : null}
    </div>
  )
}
