import { describe, expect, it } from 'vitest'
import {
  LARGEST_UPLOAD,
  SPEAKER_COLORS,
  canRecord,
  checkDroppedFile,
  downloadMessage,
  downloadedLabel,
  fileProgress,
  firstInstalledModel,
  formatBytes,
  formatClock,
  formatGb,
  formatHash,
  formatTranscriptPlain,
  formatTranscriptWithAiPrompt,
  friendlyHardwareSummary,
  hasReadyAsr,
  initialSetupStep,
  installStatus,
  keepNewerLive,
  knownDevice,
  meetingLanguage,
  mergeLive,
  parseHash,
  parseInline,
  parseMarkdownLite,
  quickSetupTotalGb,
  route,
  runningModelId,
  speakerClass,
  speakerClasses,
  speakerColorIndex,
  speakerCounts,
  splitError,
  speechModelToUse,
  startBlocked,
  tinyLanguageCount,
  tinyLanguages,
} from './logic'
import type { DownloadState, HardwareInfo, LiveSession, ModelItem, QuickSetup, TranscriptLine } from './types'

const model = (over: Partial<ModelItem> = {}): ModelItem => ({
  id: 'cohere-2.0',
  kind: 'asr',
  family: 'cohere',
  name: 'Cohere 2.0',
  tagline: '',
  repo_id: '',
  size_gb: 2.5,
  min_vram_gb: 4,
  languages: '14',
  license: 'Apache 2.0',
  supports_clean: true,
  supports_language_pin: true,
  supports_context_prompt: false,
  language_options: [],
  installed: false,
  recommended: true,
  ...over,
})

describe('formatting helpers', () => {
  it('formats meeting elapsed clocks cleanly', () => {
    expect(formatClock(0)).toBe('0:00')
    expect(formatClock(65)).toBe('1:05')
    expect(formatClock(3661)).toBe('1:01:01')
  })

  it('formats byte counts cleanly', () => {
    expect(formatBytes(0)).toBe('0 B')
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(5 * 1024 * 1024)).toBe('5.0 MB')
    expect(formatBytes(2.5 * 1024 ** 3)).toBe('2.5 GB')
  })

  it('formats plain transcript and AI-ready copy prompt', () => {
    const meeting = {
      title: 'Weekly Sync',
      lines: [
        { time: '10:00:01', who: 'Me', text: 'Morning everyone.' },
        { time: '10:00:08', who: 'Alex', text: 'Ship is green.' },
      ],
    }
    expect(formatTranscriptPlain(meeting)).toBe(
      'Weekly Sync\n\n[10:00:01] Me: Morning everyone.\n[10:00:08] Alex: Ship is green.'
    )
    const prompted = formatTranscriptWithAiPrompt(meeting)
    expect(prompted).toContain('Action items with owners')
    expect(prompted).toContain('[10:00:08] Alex: Ship is green.')
  })

  it('counts speakers and marks the last speaker', () => {
    const counts = speakerCounts([
      { time: '00:00:01', who: 'Me', text: 'Hi' },
      { time: '00:00:03', who: 'Sam', text: 'Hey' },
      { time: '00:00:05', who: 'Me', text: 'Ready?' },
    ])
    expect(counts).toEqual([
      { who: 'Me', count: 2, last: true },
      { who: 'Sam', count: 1, last: false },
    ])
  })
})

describe('setup readiness helpers', () => {
  const engine = { llama_server: '/bin/llama-server', tinyasr: '' }
  const tinyOnly = { llama_server: '', tinyasr: '/app/vt-tinyasr' }
  const nothing = { llama_server: '', tinyasr: '' }
  const tiny = (over: Partial<ModelItem> = {}) =>
    model({
      id: 'tinyasr-en-ru-uk',
      family: 'tinyasr',
      name: 'TinyASR English, Russian, Ukrainian (Tiny)',
      min_vram_gb: 0,
      recommended: false,
      language_options: [['en', 'English'], ['ru', 'Russian'], ['uk', 'Ukrainian']],
      ...over,
    })

  it('requires both llama-server and at least one installed ASR model', () => {
    expect(hasReadyAsr([model({ installed: false })], engine)).toBe(false)
    expect(hasReadyAsr([model({ installed: true })], nothing)).toBe(false)
    expect(hasReadyAsr([model({ installed: true })], engine)).toBe(true)
  })

  it('counts a TinyASR pack as ready without the engine, and only where the app can run it', () => {
    expect(hasReadyAsr([tiny({ installed: true })], tinyOnly)).toBe(true)
    expect(hasReadyAsr([tiny({ installed: false })], tinyOnly)).toBe(false)
    expect(hasReadyAsr([tiny({ installed: true })], engine)).toBe(false)
    expect(hasReadyAsr([model({ installed: true })], tinyOnly)).toBe(false)
  })

  it('records with a speech model that can run here', () => {
    const both = [model({ installed: true }), tiny({ installed: true })]
    expect(speechModelToUse(both, tinyOnly, 'cohere-2.0')).toBe('tinyasr-en-ru-uk')
    expect(speechModelToUse(both, engine, 'tinyasr-en-ru-uk')).toBe('cohere-2.0')
    expect(speechModelToUse(both, { ...engine, tinyasr: '/app/vt-tinyasr' }, 'tinyasr-en-ru-uk')).toBe('tinyasr-en-ru-uk')
    expect(speechModelToUse([model({ installed: true })], nothing, 'cohere-2.0')).toBe('cohere-2.0')
  })

  it('always has a language for a TinyASR pack, and the pack spells it', () => {
    const pack = tiny()
    expect(meetingLanguage(pack, '')).toBe('en')
    expect(meetingLanguage(pack, 'uk')).toBe('uk')
    expect(meetingLanguage(pack, 'ja')).toBe('en')
    const chinese = tiny({ language_options: [['zh-Hans', 'Chinese (Simplified)'], ['zh-Hant', 'Chinese (Traditional)']] })
    expect(meetingLanguage(chinese, 'zh-hant')).toBe('zh-Hant')
    expect(meetingLanguage(chinese, 'zh')).toBe('zh-Hans')
    const serbian = tiny({ language_options: [['bg', 'Bulgarian'], ['sr', 'Serbian (Cyrillic)'], ['sr_latn', 'Serbian (Latin)']] })
    expect(meetingLanguage(serbian, 'sr-latn')).toBe('sr_latn')
  })

  it('gives the other models only a language they take', () => {
    expect(meetingLanguage(model(), 'fr')).toBe('fr')
    expect(meetingLanguage(model(), 'uk')).toBe('')
    expect(meetingLanguage(model({ family: 'qwen_asr' }), 'uk')).toBe('uk')
    expect(meetingLanguage(undefined, 'uk')).toBe('uk')
  })

  it('lists every TinyASR language once, by name, with the first pack that has it', () => {
    const packs = [
      tiny({ id: 'tinyasr-bn', language_options: [['bn', 'Bengali']] }),
      tiny({ id: 'tinyasr-gu-bn', language_options: [['gu', 'Gujarati'], ['bn', 'Bengali']] }),
      tiny({ id: 'tinyasr-ar', language_options: [['ar-EG', 'Arabic (Egyptian)'], ['ar-SA', 'Arabic (Gulf)']] }),
      model(),
    ]
    const languages = tinyLanguages(packs)
    expect(languages.map((lang) => lang.label)).toEqual(['Arabic (Egyptian)', 'Arabic (Gulf)', 'Bengali', 'Gujarati'])
    expect(languages.find((lang) => lang.code === 'bn')?.pack).toBe('tinyasr-bn')
    expect(tinyLanguageCount(languages)).toBe(3)
  })

  it('picks preferred model if installed, otherwise first installed fallback', () => {
    const list = [
      model({ id: 'cohere-2.0', installed: false }),
      model({ id: 'cohere-2.0-nano', installed: true }),
    ]
    expect(firstInstalledModel(list, 'asr', 'cohere-2.0')).toBe('cohere-2.0-nano')
    expect(firstInstalledModel(list, 'asr', 'cohere-2.0-nano')).toBe('cohere-2.0-nano')
  })

  it('picks the right starting setup step based on what is installed', () => {
    const empty = [model({ id: 'cohere-2.0', installed: false }), model({ id: 'nemotron-3-diarization', kind: 'diarize', installed: false })]
    expect(initialSetupStep(empty, nothing)).toBe(1)
    expect(initialSetupStep(empty, engine)).toBe(2)

    const withAsr = [model({ id: 'cohere-2.0', installed: true }), model({ id: 'nemotron-3-diarization', kind: 'diarize', installed: false })]
    expect(initialSetupStep(withAsr, engine)).toBe(3)
    expect(initialSetupStep(withAsr, nothing)).toBe(1)

    // A TinyASR pack needs no engine: with one in place, the engine is no longer the step to open.
    const withTiny = [tiny({ installed: true }), model({ id: 'nemotron-3-diarization', kind: 'diarize', installed: false })]
    expect(initialSetupStep(withTiny, tinyOnly)).toBe(3)

    expect(
      friendlyHardwareSummary({ os: 'Windows', backend: 'cuda', gpu_label: 'RTX 4070 (12 GB VRAM)', tier: 'gpu_full' })
    ).toContain('full high-accuracy')
  })

  it('describes the computer without the jargon of its label', () => {
    const nvidia = friendlyHardwareSummary({ os: 'Windows', backend: 'cuda', gpu_label: 'RTX 4070 (12 GB VRAM)', tier: 'gpu_full' })
    expect(nvidia).toContain('RTX 4070 (12 GB)')
    expect(nvidia).not.toContain('VRAM')
    expect(friendlyHardwareSummary({ os: 'Darwin', backend: 'cpu', gpu_label: 'No NVIDIA / Apple GPU detected (CPU / Vulkan mode)', tier: 'cpu_light' })).toMatch(
      /^Mac, without/
    )
  })

  it('counts a Mac as ready only with the tool it records through', () => {
    const hw = { llama_server: '/bin/llama-server', os: 'Darwin', ffmpeg: '' } as HardwareInfo
    const catalog = [model({ installed: true })]
    expect(canRecord({ catalog, hardware: hw })).toBe(false)
    expect(canRecord({ catalog, hardware: { ...hw, ffmpeg: '/opt/homebrew/bin/ffmpeg' } })).toBe(true)
    expect(canRecord({ catalog, hardware: { ...hw, os: 'Windows' } })).toBe(true)
  })
})

// ---- the running session -----------------------------------------------------------------------

const said = (text: string, who = 'Me'): TranscriptLine => ({ time: '10:00:00', who, text })

const live = (over: Partial<LiveSession> = {}): LiveSession => ({
  id: 3,
  kind: 'live',
  phase: 'listening',
  about: 'Cohere 2.0 · mic + speakers',
  began: 1000,
  seconds: 5,
  file: '',
  transcript: '',
  title: '',
  count: over.lines?.length ?? 0,
  from: 0,
  lines: [],
  messages: [],
  error: '',
  pending: 0,
  audio_seconds: 0,
  total_seconds: 0,
  levels: { mic: null, speakers: null },
  ...over,
})

const download = (over: Partial<DownloadState> = {}): DownloadState => ({
  active: false,
  target: '',
  label: '',
  phase: 'idle',
  file: '',
  downloaded: 0,
  total: 0,
  percent: 0,
  indeterminate: false,
  message: '',
  error: '',
  queue: [],
  batch_done: 0,
  batch_total: 0,
  updated: 0,
  ...over,
})

describe('live updates', () => {
  it('adds the new lines and takes every other field from the event', () => {
    const now = live({ lines: [said('one'), said('two')] })
    const next = mergeLive(now, live({ from: 2, count: 3, lines: [said('three')], pending: 1, seconds: 9 }))
    expect(next?.lines.map((l) => l.text)).toEqual(['one', 'two', 'three'])
    expect(next).toMatchObject({ pending: 1, seconds: 9, count: 3, from: 0 })
  })

  it('replaces the lines an event overlaps', () => {
    const now = live({ lines: [said('one'), said('tow')] })
    expect(mergeLive(now, live({ from: 1, lines: [said('two')] }))?.lines.map((l) => l.text)).toEqual(['one', 'two'])
  })

  it('keeps the very same list when nothing was said', () => {
    const now = live({ lines: [said('one')] })
    expect(mergeLive(now, live({ from: 1, pending: 2 }))?.lines).toBe(now.lines)
  })

  it('asks for everything when the event does not fit', () => {
    expect(mergeLive(null, live())).toBeNull()
    expect(mergeLive(live({ id: 2 }), live({ id: 3 }))).toBeNull()
    expect(mergeLive(live({ lines: [said('one')] }), live({ from: 2, lines: [said('three')] }))).toBeNull()
  })

  it('does not lose a line to an answer that is older than it', () => {
    const now = live({ lines: [said('one'), said('two')] })
    expect(keepNewerLive(now, live({ lines: [said('one')] }))).toBe(now)
    const newer = live({ lines: [said('one'), said('two')], phase: 'done' })
    expect(keepNewerLive(now, newer)).toBe(newer)
    const restarted = live({ began: 2000 })
    expect(keepNewerLive(now, restarted)).toBe(restarted)
    expect(keepNewerLive(now, null)).toBeNull()
  })

  it('knows which speech model is in use', () => {
    const catalog = [model({}), model({ id: 'nano', name: 'Cohere 2.0 Nano' })]
    expect(runningModelId(catalog, live({ about: 'Cohere 2.0 Nano · en · mic only' }))).toBe('nano')
    expect(runningModelId(catalog, live({ phase: 'done' }))).toBe('')
    expect(runningModelId(catalog, null)).toBe('')
  })
})

describe('progress of a recording', () => {
  it('shows position and length', () => {
    expect(fileProgress({ audio_seconds: 750, total_seconds: 2890 })).toEqual({ known: true, percent: 25, label: '12:30 of 48:10' })
  })

  it('never runs past the end', () => {
    expect(fileProgress({ audio_seconds: 61, total_seconds: 60 })).toEqual({ known: true, percent: 100, label: '1:00 of 1:00' })
  })

  it('admits when the length is unknown', () => {
    expect(fileProgress({ audio_seconds: 0, total_seconds: 0 })).toEqual({ known: false, percent: 0, label: '' })
    expect(fileProgress({ audio_seconds: 65, total_seconds: 0 })).toMatchObject({ known: false, label: '1:05 written down' })
  })
})

describe('starting a recording', () => {
  it('says why it cannot start', () => {
    const catalog = [model(), model({ id: 'tinyasr-en-ru-uk', family: 'tinyasr' })]
    const idle = { busy: '', live: null, download: download(), catalog }
    expect(startBlocked(idle, 'cohere-2.0')).toBe('')
    expect(startBlocked({ ...idle, live: live({ phase: 'done' }) }, 'cohere-2.0')).toBe('')
    expect(startBlocked({ ...idle, live: live() }, 'cohere-2.0')).toContain('already running')
    expect(startBlocked({ ...idle, busy: 'Writing…' }, 'cohere-2.0')).toContain('being written')
    const engineComing = { ...idle, download: download({ active: true, target: 'runtime:llama-server' }) }
    expect(startBlocked(engineComing, 'cohere-2.0')).toContain('engine')
    expect(startBlocked(engineComing, 'tinyasr-en-ru-uk')).toBe('')
    const other = download({ active: true, target: 'model:qwen3.5-4b' })
    expect(startBlocked({ ...idle, download: other }, 'cohere-2.0')).toBe('')
    const queued = download({ active: true, target: 'model:qwen3.5-4b', queue: [{ target: 'model:cohere-2.0', label: '' }] })
    expect(startBlocked({ ...idle, download: queued }, 'cohere-2.0')).toContain('downloaded')
  })

  it('falls back to the default device when the saved one is gone', () => {
    const devices = [{ id: 'usb', label: 'USB' }]
    expect(knownDevice(devices, 'usb')).toBe('usb')
    expect(knownDevice(devices, '3')).toBe('')
  })
})

describe('error messages', () => {
  it('separates the plain part from the technical lines', () => {
    expect(splitError('The engine stopped. Try again.\n\nDetails:\nline 1\nline 2')).toEqual({
      message: 'The engine stopped. Try again.',
      details: 'line 1\nline 2',
    })
  })

  it('keeps all plain sentences before the marker', () => {
    expect(splitError('One.\nTwo.\n\nDetails:\nlog').message).toBe('One.\nTwo.')
  })

  it('treats further lines as technical when there is no marker', () => {
    expect(splitError('It does not start.\nerror 127')).toEqual({ message: 'It does not start.', details: 'error 127' })
    expect(splitError('Just this.')).toEqual({ message: 'Just this.', details: '' })
  })
})

describe('quick setup', () => {
  const quick: QuickSetup = {
    ready: false,
    total_gb: 3,
    items: [
      { target: 'runtime:llama-server', label: 'Engine', detail: '', size_gb: 0.03, done: true },
      { target: 'model:cohere-2.0', label: 'Speech', detail: '', size_gb: 2.3, done: false },
      { target: 'model:nemotron-3-diarization', label: 'Speakers', detail: '', size_gb: 0.7, done: false },
    ],
    optional: [{ target: 'model:qwen3.5-4b', label: 'Summaries', detail: '', size_gb: 3, done: false, suggested: true }],
  }

  it('adds up what is missing and what is ticked', () => {
    expect(quickSetupTotalGb(quick, [])).toBe(3)
    expect(quickSetupTotalGb(quick, ['model:qwen3.5-4b'])).toBe(6)
    expect(quickSetupTotalGb({ ...quick, optional: [{ ...quick.optional[0], done: true }] }, ['model:qwen3.5-4b'])).toBe(3)
  })

  it('writes sizes as people read them', () => {
    expect(formatGb(3)).toBe('3.0 GB')
    expect(formatGb(2.3)).toBe('2.3 GB')
    expect(formatGb(0.7)).toBe('700 MB')
    expect(formatGb(0.03)).toBe('30 MB')
    expect(formatGb(0.9999)).toBe('1.0 GB')
  })

  it('shows the two jobs behind speaker labels as one', () => {
    const target = 'model:nemotron-3-diarization'
    expect(installStatus(target, false, download())).toBe('todo')
    expect(installStatus(target, true, download())).toBe('done')
    expect(installStatus(target, false, download({ active: true, target: 'runtime:speaker' }))).toBe('active')
    const queue = [{ target: 'runtime:speaker', label: '' }, { target, label: '' }]
    expect(installStatus(target, false, download({ active: true, target: 'model:cohere-2.0', queue }))).toBe('waiting')
    expect(installStatus('model:cohere-2.0', false, download({ active: false, target: 'model:cohere-2.0', phase: 'error' }))).toBe('todo')
  })

  it('leaves file names out of the progress line', () => {
    expect(downloadMessage({ message: 'Downloading model-Q8_0.gguf…', file: 'model-Q8_0.gguf' })).toBe('Downloading…')
    expect(downloadMessage({ message: 'Checking the download…', file: 'model-Q8_0.gguf' })).toBe('Checking the download…')
    expect(downloadedLabel({ downloaded: 0, total: 0 })).toBe('')
    expect(downloadedLabel({ downloaded: 5_000_000, total: 0 })).toBe('5 MB')
    expect(downloadedLabel({ downloaded: 412_000_000, total: 2_300_000_000 })).toBe('412 MB of 2.3 GB')
  })
})

describe('files dropped on the page', () => {
  it('takes audio and video, whatever the case of the ending', () => {
    expect(checkDroppedFile({ name: 'Weekly call.MP4', size: 10 })).toBe('')
    expect(checkDroppedFile({ name: 'a.b.opus', size: LARGEST_UPLOAD })).toBe('')
  })

  it('says what is wrong with the rest', () => {
    expect(checkDroppedFile({ name: 'notes.pdf', size: 10 })).toContain('MP3')
    expect(checkDroppedFile({ name: 'folder', size: 4096 })).toContain('not a recording')
    expect(checkDroppedFile({ name: '.mp3', size: 10 })).toContain('not a recording')
    expect(checkDroppedFile({ name: 'a.wav', size: 0 })).toContain('empty')
    expect(checkDroppedFile({ name: 'a.mkv', size: LARGEST_UPLOAD + 1 })).toContain('8 GB')
  })
})

describe('speaker colours', () => {
  it('gives a name the same colour every time', () => {
    expect(speakerColorIndex('Alice')).toBe(speakerColorIndex('Alice'))
    for (const name of ['Alice', 'Bob', 'Zoë', '山田', '']) {
      expect(speakerColorIndex(name)).toBeGreaterThanOrEqual(0)
      expect(speakerColorIndex(name)).toBeLessThan(SPEAKER_COLORS)
    }
  })

  it('never mixes up numbered speakers', () => {
    const colours = [1, 2, 3, 4, 5, 6, 7, 8].map((n) => speakerColorIndex(`Speaker ${n}`))
    expect(new Set(colours).size).toBe(8)
  })

  it('keeps the accent colour for the person who records', () => {
    expect(speakerClass('Me', '')).toBe('who who-me')
    expect(speakerClass('Sam', 'Sam')).toBe('who who-me')
    expect(speakerClass('Sam', '')).toBe(`who who-${speakerColorIndex('Sam')}`)
    const classes = speakerClasses([{ who: 'Me' }, { who: 'Priya' }, { who: 'Tom' }, { who: 'Priya' }, { who: 'Sam' }, { who: 'Alice' }], 'Sam')
    expect([...classes]).toEqual([
      ['Me', 'who who-me'],
      ['Priya', 'who who-0'],
      ['Tom', 'who who-1'],
      ['Sam', 'who who-me'],
      ['Alice', 'who who-2'],
    ])
    const many = speakerClasses(Array.from({ length: 10 }, (_, n) => ({ who: `Speaker ${n + 1}` })), '')
    expect(new Set([...many.values()].slice(0, 8)).size).toBe(8)
  })
})

describe('small markdown', () => {
  const plain = (text: string) => [{ text, bold: false }]

  it('reads headings, paragraphs and bold', () => {
    expect(parseMarkdownLite('### Decisions\nWe ship **Friday** then.\nSecond line.\n\n#### Later')).toEqual([
      { kind: 'heading', level: 3, content: plain('Decisions') },
      {
        kind: 'paragraph',
        content: [
          { text: 'We ship ', bold: false },
          { text: 'Friday', bold: true },
          { text: ' then.\nSecond line.', bold: false },
        ],
      },
      { kind: 'heading', level: 4, content: plain('Later') },
    ])
  })

  it('reads lists, also with blank lines between and lists inside', () => {
    expect(parseMarkdownLite('- a\n\n* b\n  - b1\n  - b2\n- c')).toEqual([
      {
        kind: 'list',
        ordered: false,
        start: 1,
        items: [
          { content: plain('a'), children: [] },
          {
            content: plain('b'),
            children: [
              {
                kind: 'list',
                ordered: false,
                start: 1,
                items: [
                  { content: plain('b1'), children: [] },
                  { content: plain('b2'), children: [] },
                ],
              },
            ],
          },
          { content: plain('c'), children: [] },
        ],
      },
    ])
  })

  it('keeps the number a list starts with, and a line that goes on', () => {
    expect(parseMarkdownLite('3. three\n   goes on\n4. four')).toEqual([
      { kind: 'list', ordered: true, start: 3, items: [{ content: plain('three\ngoes on'), children: [] }, { content: plain('four'), children: [] }] },
    ])
  })

  it('leaves everything else as the text it is', () => {
    const source = '<img src=x onerror=alert(1)> [link](javascript:alert(1)) _under_ `code` **open'
    expect(parseMarkdownLite(source)).toEqual([{ kind: 'paragraph', content: plain(source) }])
    expect(parseMarkdownLite('')).toEqual([])
    expect(parseInline('** not bold ** and ****')).toEqual(plain('** not bold ** and ****'))
    expect(parseInline('5 * 3 * 2 and a*b*c and * alone *')).toEqual(plain('5 * 3 * 2 and a*b*c and * alone *'))
  })

  it('reads the status notes: one star is bold, a dot starts a list item', () => {
    expect(parseMarkdownLite('*Standup, 3 May*\n\n*Alice*\n• Done: tests\n• Next: the *big* release')).toEqual([
      { kind: 'paragraph', content: [{ text: 'Standup, 3 May', bold: true }] },
      { kind: 'paragraph', content: [{ text: 'Alice', bold: true }] },
      {
        kind: 'list',
        ordered: false,
        start: 1,
        items: [
          { content: plain('Done: tests'), children: [] },
          { content: [{ text: 'Next: the ', bold: false }, { text: 'big', bold: true }, { text: ' release', bold: false }], children: [] },
        ],
      },
    ])
    expect(parseInline('**Dana:** book it, *today*')).toEqual([
      { text: 'Dana:', bold: true },
      { text: ' book it, ', bold: false },
      { text: 'today', bold: true },
    ])
  })
})

describe('the address of a page', () => {
  it('leads back to where it came from', () => {
    for (const to of [
      route('record'),
      route('setup'),
      route('setup', { step: 4 }),
      route('settings'),
      route('history'),
      route('history', { file: '2026-01-05_1000-café & co #2.md' }),
    ]) {
      expect(parseHash(formatHash(to))).toEqual(to)
    }
  })

  it('survives addresses typed by hand', () => {
    expect(parseHash('')).toBeNull()
    expect(parseHash('#nowhere')).toBeNull()
    expect(parseHash('#history/%E0%A4%A')).toEqual(route('history'))
    expect(parseHash('#setup/9')).toEqual(route('setup'))
  })
})
