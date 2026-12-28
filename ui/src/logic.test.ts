import { describe, expect, it } from 'vitest'
import {
  firstInstalledModel,
  formatBytes,
  formatClock,
  formatTranscriptPlain,
  formatTranscriptWithAiPrompt,
  friendlyHardwareSummary,
  hasReadyAsr,
  initialSetupStep,
  speakerCounts,
} from './logic'
import type { ModelItem } from './types'

const model = (over: Partial<ModelItem>): ModelItem => ({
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
  it('requires both llama-server and at least one installed ASR model', () => {
    expect(hasReadyAsr([model({ installed: false })], '/bin/llama-server')).toBe(false)
    expect(hasReadyAsr([model({ installed: true })], '')).toBe(false)
    expect(hasReadyAsr([model({ installed: true })], '/bin/llama-server')).toBe(true)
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
    expect(initialSetupStep(empty, { llama_server: '', diarize_runtime: { available: true, missing: [] } })).toBe(1)
    expect(initialSetupStep(empty, { llama_server: '/bin/llama-server', diarize_runtime: { available: true, missing: [] } })).toBe(2)

    const withAsr = [model({ id: 'cohere-2.0', installed: true }), model({ id: 'nemotron-3-diarization', kind: 'diarize', installed: false })]
    expect(initialSetupStep(withAsr, { llama_server: '/bin/llama-server', diarize_runtime: { available: true, missing: [] } })).toBe(3)

    expect(
      friendlyHardwareSummary({ os: 'Windows', backend: 'cuda', gpu_label: 'RTX 4070 (12 GB VRAM)', tier: 'gpu_full' })
    ).toContain('full high-accuracy')
  })
})
