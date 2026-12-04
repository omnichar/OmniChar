import { describe, expect, it } from 'vitest'
import type { CheckpointReview } from '@shared/types'
import {
  defaultReviewPrompts,
  finalVsBest,
  formatDuration,
  initialStep,
  loraPickerName,
  matchTone,
  reviewHeaders,
  reviewRows,
  scoreBasis,
} from './reviewGrid'

const review = (over: Partial<CheckpointReview> = {}): CheckpointReview => ({
  runId: 'r',
  status: 'done',
  error: null,
  done: 3,
  total: 4,
  prompts: ['a', 'b'],
  seed: 42,
  character: 'mira.char',
  scoredAgainst: 'character',
  checkpoints: [
    {
      step: 250,
      final: false,
      mean: 41.4,
      images: [
        { prompt: 'a', path: 'x/250/p0.png', score: 40 },
        { prompt: 'b', path: 'x/250/p1.png', score: 42.8 },
      ],
    },
    {
      step: 500,
      final: true,
      mean: null,
      images: [{ prompt: 'a', path: 'x/500/p0.png', score: null }],
    },
  ],
  recommended: 250,
  ...over,
})

describe('reviewGrid', () => {
  it('heads each column with its step and only a measured match', () => {
    const [first, second] = reviewHeaders(review())
    expect(first).toMatchObject({ step: 250, match: '41%', tone: 'low', recommended: true })
    expect(second).toMatchObject({
      step: 500,
      final: true,
      match: null,
      tone: null,
      recommended: false,
    })
  })

  it('lays prompts out as rows, leaving a gap where a render has not landed', () => {
    const rows = reviewRows(review())
    expect(rows.map((r) => r.prompt)).toEqual(['a', 'b'])
    expect(rows[1]?.cells[0]?.path).toBe('x/250/p1.png')
    expect(rows[1]?.cells[1]).toBeNull()
  })

  it('grades tone into three bands', () => {
    expect([matchTone(80), matchTone(60), matchTone(30), matchTone(null)]).toEqual([
      'good',
      'mid',
      'low',
      null,
    ])
  })

  it('says what the score compares against, or that there is none', () => {
    expect(scoreBasis(review())).toContain('mira.char')
    expect(scoreBasis(review({ scoredAgainst: 'dataset' }))).toContain('dataset')
    expect(scoreBasis(review({ scoredAgainst: null }))).toContain('Not measured')
  })

  it('leads the default prompts with the trigger when there is one', () => {
    expect(defaultReviewPrompts('mira')[0]).toBe('mira, close-up portrait, soft window light')
    expect(defaultReviewPrompts(' ')[0]).toBe('close-up portrait, soft window light')
  })
})

describe('review summary helpers', () => {
  it('formats training time the way the mockup reads it', () => {
    expect(formatDuration(21 * 60000 + 40000)).toBe('21m 40s')
    expect(formatDuration(95 * 60000)).toBe('1h 35m')
    expect(formatDuration(null)).toBeNull()
  })

  it('opens on the recommended step, else the last column', () => {
    expect(initialStep(review())).toBe(250)
    expect(initialStep(review({ recommended: null }))).toBe(500)
  })

  it('compares the final LoRA with the best column only when both were measured', () => {
    const measured = review({
      recommended: 250,
      checkpoints: [
        { step: 250, final: false, mean: 82, images: [] },
        { step: 500, final: true, mean: 80, images: [] },
      ],
    })
    expect(finalVsBest(measured)).toEqual({ best: 250, points: -2 })
    expect(finalVsBest(review())).toBeNull()
  })

  it('strips the category folder for the Load LoRA picker', () => {
    expect(loraPickerName('loras/mira-v1-step1250.safetensors')).toBe(
      'mira-v1-step1250.safetensors',
    )
    expect(loraPickerName('mira.safetensors')).toBe('mira.safetensors')
  })
})
