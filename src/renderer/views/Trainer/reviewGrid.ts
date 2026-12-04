/** The checkpoint review as rows of prompts by columns of checkpoints, ready to render. */
import type { CheckpointReview, CheckpointReviewImage } from '@shared/types'

export interface ReviewHeader {
  step: number
  final: boolean
  /** "82%" when measured, else null so the header never shows a zero it did not measure. */
  match: string | null
  tone: 'good' | 'mid' | 'low' | null
  recommended: boolean
}

export interface ReviewRow {
  prompt: string
  /** One per column, null where that render has not landed yet. */
  cells: (CheckpointReviewImage | null)[]
}

export function matchTone(value: number | null): ReviewHeader['tone'] {
  if (value === null) return null
  if (value >= 70) return 'good'
  if (value >= 55) return 'mid'
  return 'low'
}

export function reviewHeaders(review: CheckpointReview): ReviewHeader[] {
  return review.checkpoints.map((c) => ({
    step: c.step,
    final: c.final,
    match: c.mean === null ? null : `${Math.round(c.mean)}%`,
    tone: matchTone(c.mean),
    recommended: review.recommended === c.step,
  }))
}

export function reviewRows(review: CheckpointReview): ReviewRow[] {
  return review.prompts.map((prompt, index) => ({
    prompt,
    cells: review.checkpoints.map((c) => c.images[index] ?? null),
  }))
}

/** What the match numbers compare against, in words, or why there are none. */
export function scoreBasis(review: CheckpointReview): string {
  if (review.scoredAgainst === 'character') return `Match measured against ${review.character}.`
  if (review.scoredAgainst === 'dataset') return 'Match measured against the dataset’s own faces.'
  return 'Not measured: no character picked and too few faces in the dataset. Judge by eye.'
}

export function defaultReviewPrompts(trigger: string): string[] {
  const lead = trigger.trim() ? `${trigger.trim()}, ` : ''
  return [
    `${lead}close-up portrait, soft window light`,
    `${lead}full body, studio backdrop`,
    `${lead}walking down a rainy street at night`,
  ]
}

export function formatDuration(ms: number | null | undefined): string | null {
  if (!ms || ms <= 0) return null
  const minutes = Math.floor(ms / 60000)
  const seconds = Math.round((ms % 60000) / 1000)
  if (minutes >= 60) return `${Math.floor(minutes / 60)}h ${minutes % 60}m`
  return minutes > 0 ? `${minutes}m ${seconds}s` : `${seconds}s`
}

/** The step a review opens on: the recommended one, else the last column. */
export function initialStep(review: CheckpointReview): number | null {
  if (review.recommended !== null) return review.recommended
  return review.checkpoints.at(-1)?.step ?? null
}

/** How the finished LoRA compares with the best column, in points, or null when unmeasured. */
export function finalVsBest(review: CheckpointReview): { best: number; points: number } | null {
  const final = review.checkpoints.find((c) => c.final)
  const best = review.checkpoints.find((c) => c.step === review.recommended)
  if (!final || !best || final.mean === null || best.mean === null) return null
  return { best: best.step, points: Math.round((final.mean - best.mean) * 10) / 10 }
}

/** The file name a Load LoRA node's picker uses for a path under models/loras. */
export function loraPickerName(path: string): string {
  return path.replace(/^loras\//, '')
}
