import type {
  AppStateSnapshot,
  AudioDevice,
  DownloadState,
  HardwareInfo,
  LiveSession,
  ModelItem,
  OpenedMeeting,
  QuickSetup,
  TabId,
  TranscriptLine,
} from './types'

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

export type SetupStep = 1 | 2 | 3 | 4

export function initialSetupStep(catalog: ModelItem[], hw: Pick<HardwareInfo, 'llama_server'>): SetupStep {
  if (!hw.llama_server) return 1
  if (!catalog.some((m) => m.kind === 'asr' && m.installed)) return 2
  if (!catalog.some((m) => m.kind === 'diarize' && m.installed)) return 3
  return 2
}

/** What this computer is, in half a sentence that follows "This computer:". */
export function friendlyHardwareSummary(hw: Pick<HardwareInfo, 'os' | 'backend' | 'gpu_label' | 'tier'>): string {
  const card = hw.gpu_label.replace(/\s*VRAM\b/, '')
  if (hw.backend === 'cuda') {
    return hw.tier === 'gpu_full'
      ? `${card} — great for the full high-accuracy models`
      : `${card} — best paired with the fast, light speech model`
  }
  if (hw.backend === 'metal') {
    return hw.tier === 'gpu_full'
      ? `${card} — great for the full high-accuracy models`
      : `${card} — best paired with the fast, light speech model`
  }
  const os = hw.os === 'Darwin' ? 'Mac' : hw.os
  return `${os}, without an NVIDIA graphics card — the fast, light speech model suits it best`
}

/** A Mac records through FFmpeg, which only its owner can install; elsewhere the engine and a speech model do. */
export function needsMacAudioTool(hw: Pick<HardwareInfo, 'os' | 'ffmpeg'>): boolean {
  return hw.os === 'Darwin' && !hw.ffmpeg
}

export function canRecord(state: Pick<AppStateSnapshot, 'catalog' | 'hardware'>): boolean {
  return hasReadyAsr(state.catalog, state.hardware.llama_server) && !needsMacAudioTool(state.hardware)
}

// ---- the running session -----------------------------------------------------------------------

export function isRunning(live: Pick<LiveSession, 'phase'> | null): boolean {
  return Boolean(live && live.phase !== 'done' && live.phase !== 'error')
}

/** Adds what a `live` event brought. Null when something was missed and everything must be asked for again. */
export function mergeLive(current: LiveSession | null, delta: LiveSession): LiveSession | null {
  if (!current || delta.id !== current.id || delta.from > current.lines.length) return null
  // Most events bring no new line: keeping the same list then spares the page redrawing it.
  const unchanged = delta.lines.length === 0 && delta.from === current.lines.length
  const lines = unchanged ? current.lines : current.lines.slice(0, delta.from).concat(delta.lines)
  return { ...delta, from: 0, lines }
}

/** An answer to "give me everything" can be older than an event that overtook it: lines are never lost to that. */
export function keepNewerLive(current: LiveSession | null, fetched: LiveSession | null): LiveSession | null {
  if (current && fetched && current.id === fetched.id && current.began === fetched.began && current.lines.length > fetched.lines.length) {
    return current
  }
  return fetched
}

/** The speech model the running session uses; the session itself only gives its name. */
export function runningModelId(catalog: ModelItem[], live: LiveSession | null): string {
  if (!live || !isRunning(live)) return ''
  const name = live.about.split(' · ')[0]
  return catalog.find((m) => m.kind === 'asr' && m.name === name)?.id ?? ''
}

export interface FileProgress {
  known: boolean
  percent: number
  label: string
}

/** How far the writing-down of a recording has come. */
export function fileProgress(live: Pick<LiveSession, 'audio_seconds' | 'total_seconds'>): FileProgress {
  if (live.total_seconds <= 0) {
    return { known: false, percent: 0, label: live.audio_seconds > 0 ? `${formatClock(live.audio_seconds)} written down` : '' }
  }
  const at = Math.min(Math.max(0, live.audio_seconds), live.total_seconds)
  return {
    known: true,
    percent: Math.floor((100 * at) / live.total_seconds),
    label: `${formatClock(at)} of ${formatClock(live.total_seconds)}`,
  }
}

/** Why a recording cannot be started right now, or '' when it can. */
export function startBlocked(state: Pick<AppStateSnapshot, 'busy' | 'live' | 'download'>, asrModel: string): string {
  if (isRunning(state.live)) return 'A recording is already running. Stop it first.'
  if (state.busy) return 'Something is still being written. You can start as soon as that has finished.'
  if (installStatus('runtime:llama-server', false, state.download) !== 'todo') {
    return 'The engine is still being installed. You can start as soon as that has finished.'
  }
  if (installStatus(`model:${asrModel}`, false, state.download) !== 'todo') {
    return 'This speech model is still being downloaded.'
  }
  return ''
}

/** The saved device when it is still there; '' (the system's default) when it is not. */
export function knownDevice(devices: AudioDevice[], saved: string): string {
  return devices.some((d) => d.id === saved) ? saved : ''
}

// ---- errors ------------------------------------------------------------------------------------

export interface SplitError {
  message: string
  details: string
}

/** The server puts technical lines under the plain sentence: after "Details:", or simply on the next lines. */
export function splitError(raw: string): SplitError {
  const text = raw.trim()
  const marked = /\n\s*Details:[ \t]*\n/.exec(text)
  if (marked) {
    return { message: text.slice(0, marked.index).trim(), details: text.slice(marked.index + marked[0].length).trim() }
  }
  const lineEnd = text.indexOf('\n')
  if (lineEnd < 0) return { message: text, details: '' }
  return { message: text.slice(0, lineEnd).trim(), details: text.slice(lineEnd + 1).trim() }
}

// ---- setup and downloads -----------------------------------------------------------------------

/** 2.3 -> "2.3 GB", 0.03 -> "30 MB". */
export function formatGb(gb: number): string {
  const mb = Math.round(gb * 1000)
  return mb < 1000 ? `${mb} MB` : `${gb.toFixed(1)} GB`
}

/** What the one button would download: all that is missing, and the extras that are ticked. */
export function quickSetupTotalGb(quick: QuickSetup, include: readonly string[]): number {
  const missing = quick.items.filter((item) => !item.done)
  const extras = quick.optional.filter((item) => !item.done && include.includes(item.target))
  const sum = [...missing, ...extras].reduce((total, item) => total + item.size_gb, 0)
  return Math.round(sum * 1000) / 1000
}

const SPEAKER_LABELS = 'model:nemotron-3-diarization'

export type InstallStatus = 'done' | 'active' | 'waiting' | 'todo'

/** Where one thing stands. Speaker labels are two jobs, the model and the software it needs, shown as one. */
export function installStatus(target: string, done: boolean, dl: Pick<DownloadState, 'active' | 'target' | 'queue'>): InstallStatus {
  const jobs = target === SPEAKER_LABELS ? [target, 'runtime:speaker'] : [target]
  if (dl.active && jobs.includes(dl.target)) return 'active'
  if (dl.active && dl.queue.some((job) => jobs.includes(job.target))) return 'waiting'
  return done ? 'done' : 'todo'
}

/** "412 MB of 2.3 GB", or as much of it as is known, in the same units as the sizes on the buttons. */
export function downloadedLabel(dl: Pick<DownloadState, 'downloaded' | 'total'>): string {
  if (dl.downloaded <= 0) return ''
  const got = formatGb(dl.downloaded / 1e9)
  return dl.total > 0 ? `${got} of ${formatGb(dl.total / 1e9)}` : got
}

/** The server's sentence about the download, without the name of the file in it. */
export function downloadMessage(dl: Pick<DownloadState, 'message' | 'file'>): string {
  return dl.file && dl.message === `Downloading ${dl.file}…` ? 'Downloading…' : dl.message
}

// ---- files dropped on the page -----------------------------------------------------------------

export const RECORDING_EXTENSIONS = [
  '.wav', '.mp3', '.m4a', '.mp4', '.mkv', '.mov', '.ogg', '.opus', '.flac', '.webm', '.aac', '.wma',
] as const
export const LARGEST_UPLOAD = 8 * 1024 ** 3

/** What is wrong with a file that was dropped, or '' when it can be sent. */
export function checkDroppedFile(file: { name: string; size: number }): string {
  const dot = file.name.lastIndexOf('.')
  const ext = dot > 0 ? file.name.slice(dot).toLowerCase() : ''
  if (!(RECORDING_EXTENSIONS as readonly string[]).includes(ext)) {
    return `“${file.name}” is not a recording this app can read. Use an audio or video file, such as MP3, WAV, M4A, MP4, MKV, MOV, OGG, FLAC or WebM.`
  }
  if (file.size <= 0) return `“${file.name}” is empty.`
  if (file.size > LARGEST_UPLOAD) {
    return `“${file.name}” is ${formatBytes(file.size)}. The largest file this app takes is 8 GB: cut it into parts first.`
  }
  return ''
}

// ---- speakers ----------------------------------------------------------------------------------

export const SPEAKER_COLORS = 8

/** Always the same colour for the same name; "Speaker 1" to "Speaker 8" never share one. */
export function speakerColorIndex(name: string): number {
  const numbered = /^Speaker (\d+)$/.exec(name)
  if (numbered) return (Number(numbered[1]) + SPEAKER_COLORS - 1) % SPEAKER_COLORS
  let hash = 0
  for (const char of name.trim().toLowerCase()) hash = (hash * 31 + (char.codePointAt(0) ?? 0)) >>> 0
  return hash % SPEAKER_COLORS
}

/** The class that colours a name. The person who records keeps the app's own blue. */
export function speakerClass(name: string, myName: string): string {
  return name === 'Me' || (myName !== '' && name === myName) ? 'who who-me' : `who who-${speakerColorIndex(name)}`
}

/**
 * The colour of every name in one transcript, given out in the order the voices first speak: no
 * two people share a colour until there are more than eight of them.
 */
export function speakerClasses(lines: readonly Pick<TranscriptLine, 'who'>[], myName: string): Map<string, string> {
  const classes = new Map<string, string>()
  let next = 0
  for (const { who } of lines) {
    if (classes.has(who)) continue
    const mine = who === 'Me' || (myName !== '' && who === myName)
    classes.set(who, mine ? 'who who-me' : `who who-${next++ % SPEAKER_COLORS}`)
  }
  return classes
}

// ---- what a model wrote ------------------------------------------------------------------------

export interface Inline {
  text: string
  bold: boolean
}

export interface ListItem {
  content: Inline[]
  children: MarkdownBlock[]
}

export type MarkdownBlock =
  | { kind: 'heading'; level: 3 | 4; content: Inline[] }
  | { kind: 'paragraph'; content: Inline[] }
  | { kind: 'list'; ordered: boolean; start: number; items: ListItem[] }

/** `**two stars**`, and the `*one star*` that chat programs and the status notes use, both read as bold. */
const BOLD = /\*\*(\S(?:.*?\S)?)\*\*|(?<![\w*])\*([^\s*](?:[^*\n]*?[^\s*])?)\*(?![\w*])/g

export function parseInline(text: string): Inline[] {
  const out: Inline[] = []
  let at = 0
  for (const match of text.matchAll(BOLD)) {
    if (match.index > at) out.push({ text: text.slice(at, match.index), bold: false })
    out.push({ text: match[1] ?? match[2], bold: true })
    at = match.index + match[0].length
  }
  if (at < text.length) out.push({ text: text.slice(at), bold: false })
  return out
}

const HEADING = /^(#{3,4})\s+(.+)$/
const LIST_ITEM = /^(\s*)(?:([-*•])|(\d{1,3})\.)\s+(.+)$/

interface OpenItem {
  indent: number
  ordered: boolean
  start: number
  text: string
  below: OpenItem[]
}

function toLists(items: OpenItem[]): MarkdownBlock[] {
  const blocks: MarkdownBlock[] = []
  for (const item of items) {
    const entry: ListItem = { content: parseInline(item.text), children: toLists(item.below) }
    const last = blocks[blocks.length - 1]
    if (last && last.kind === 'list' && last.ordered === item.ordered) last.items.push(entry)
    else blocks.push({ kind: 'list', ordered: item.ordered, start: item.start, items: [entry] })
  }
  return blocks
}

/**
 * The little Markdown that summaries and notes are written in: small headings, lists (also with
 * "•") and bold. Everything else stays the text it is. The result is drawn as React elements, never as markup.
 */
export function parseMarkdownLite(source: string): MarkdownBlock[] {
  const blocks: MarkdownBlock[] = []
  let paragraph: string[] = []
  let roots: OpenItem[] = []
  let trail: OpenItem[] = []      // the item last read, with the items it sits under

  const endParagraph = () => {
    if (paragraph.length) blocks.push({ kind: 'paragraph', content: parseInline(paragraph.join('\n')) })
    paragraph = []
  }
  const endList = () => {
    blocks.push(...toLists(roots))
    roots = []
    trail = []
  }

  let blankBefore = false
  for (const raw of source.replace(/\r\n?/g, '\n').replace(/\t/g, '    ').split('\n')) {
    const line = raw.trimEnd()
    if (!line.trim()) {
      endParagraph()
      blankBefore = true
      continue
    }
    const heading = HEADING.exec(line)
    const item = heading ? null : LIST_ITEM.exec(line)
    if (heading) {
      endParagraph()
      endList()
      blocks.push({ kind: 'heading', level: heading[1].length === 3 ? 3 : 4, content: parseInline(heading[2]) })
    } else if (item) {
      endParagraph()
      const indent = item[1].length
      while (trail.length && trail[trail.length - 1].indent >= indent) trail.pop()
      const entry: OpenItem = { indent, ordered: Boolean(item[3]), start: item[3] ? Number(item[3]) : 1, text: item[4], below: [] }
      const siblings = trail.length ? trail[trail.length - 1].below : roots
      siblings.push(entry)
      trail.push(entry)
    } else if (trail.length && !blankBefore && /^\s/.test(line)) {
      trail[trail.length - 1].text += `\n${line.trim()}`
    } else {
      endList()
      paragraph.push(line)
    }
    blankBefore = false
  }
  endParagraph()
  endList()
  return blocks
}

// ---- the address -------------------------------------------------------------------------------

export interface Route {
  tab: TabId
  file: string            // the opened transcript, on the history tab
  step: SetupStep | 0     // the step opened by a link, on the setup tab
}

export function route(tab: TabId, more: Partial<Route> = {}): Route {
  return { tab, file: '', step: 0, ...more }
}

/** Reads "#history/2026-01-05_1000.md". Null when the address names no page. */
export function parseHash(hash: string): Route | null {
  const [name, ...rest] = hash.replace(/^#\/?/, '').split('/')
  const tail = rest.join('/')
  switch (name) {
    case 'record':
    case 'settings':
      return route(name)
    case 'setup':
      return route('setup', { step: /^[1-4]$/.test(tail) ? (Number(tail) as SetupStep) : 0 })
    case 'history':
      try {
        return route('history', { file: decodeURIComponent(tail) })
      } catch {
        return route('history')
      }
    default:
      return null
  }
}

export function formatHash(to: Route): string {
  if (to.tab === 'history' && to.file) return `#history/${encodeURIComponent(to.file)}`
  if (to.tab === 'setup' && to.step) return `#setup/${to.step}`
  return `#${to.tab}`
}
