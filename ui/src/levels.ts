import type { Levels } from './types'

/**
 * The loudness of the two sources, five to ten times a second. It has a store of its own so that
 * only the meters move with it, and not the whole page.
 */
let current: Levels = { mic: null, speakers: null }
const listeners = new Set<() => void>()

export function publishLevels(next: Levels | null | undefined): void {
  current = { mic: next?.mic ?? null, speakers: next?.speakers ?? null }
  for (const listener of listeners) listener()
}

export function subscribeLevels(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

export function readLevels(): Levels {
  return current
}

/** Which meters there are, as one word: it changes only when a source comes or goes. */
export function activeSources(): string {
  return `${current.mic === null ? '' : 'mic '}${current.speakers === null ? '' : 'speakers'}`.trim()
}
