import type { ModelItem, OpenedMeeting, TranscriptLine } from './types'

export const COHERE_LANGUAGES: readonly (readonly [string, string])[] = [
  ['', 'Auto-detect language'],
  ['en', 'English (en)'],
  ['ar', 'Arabic (ar)'],
  ['zh', 'Chinese (zh)'],
  ['nl', 'Dutch (nl)'],
  ['fr', 'French (fr)'],
  ['de', 'German (de)'],
  ['el', 'Greek (el)'],
  ['it', 'Italian (it)'],
  ['ja', 'Japanese (ja)'],
  ['ko', 'Korean (ko)'],
  ['pl', 'Polish (pl)'],
  ['pt', 'Portuguese (pt)'],
  ['es', 'Spanish (es)'],
  ['vi', 'Vietnamese (vi)'],
]

export function formatClock(totalSeconds: number): string {
  const s = Math.max(0, Math.floor(totalSeconds))
  const h = Math.floor(s / 3600)
  const m = Math.floor((s % 3600) / 60)
  const rem = s % 60
  if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`
  return `${m}:${String(rem).padStart(2, '0')}`
}

export function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 B'
  const units = ['B', 'KB', 'MB', 'GB']
  let val = bytes
  let i = 0
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024
    i++
  }
  return `${val.toFixed(i >= 2 ? 1 : 0)} ${units[i]}`
}

export function formatTranscriptPlain(meeting: Pick<OpenedMeeting, 'title' | 'lines'>): string {
  const header = meeting.title ? `${meeting.title}\n\n` : ''
  return header + meeting.lines.map((line) => `[${line.time}] ${line.who}: ${line.text}`).join('\n')
}

export function formatTranscriptWithAiPrompt(meeting: Pick<OpenedMeeting, 'title' | 'lines'>): string {
  const body = formatTranscriptPlain(meeting)
  return (
    'Please summarize this meeting transcript into:\n' +
    '1. Brief overview (2-3 sentences)\n' +
    '2. Key decisions made\n' +
    '3. Action items with owners\n\n' +
    'Use only what was actually discussed.\n\n' +
    '---\n' +
    body
  )
}

export function speakerCounts(lines: TranscriptLine[]): { who: string; count: number; last: boolean }[] {
  const map = new Map<string, number>()
  for (const line of lines) map.set(line.who, (map.get(line.who) || 0) + 1)
  const lastWho = lines.length ? lines[lines.length - 1].who : ''
  return [...map.entries()].map(([who, count]) => ({ who, count, last: who === lastWho }))
}

export function hasReadyAsr(catalog: ModelItem[], llamaServerPath: string): boolean {
  return Boolean(llamaServerPath) && catalog.some((m) => m.kind === 'asr' && m.installed)
}

export function firstInstalledModel(catalog: ModelItem[], kind: ModelItem['kind'], preferred: string): string {
  if (catalog.some((m) => m.id === preferred && m.kind === kind && m.installed)) return preferred
  const found = catalog.find((m) => m.kind === kind && m.installed)
  return found ? found.id : preferred
}
