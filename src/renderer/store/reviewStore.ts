/** Checkpoint review state per training run, fed by `events:trainingReview`. */
import { create } from 'zustand'
import type { CheckpointReview, CheckpointReviewInput } from '@shared/types'
import { studio } from '@/lib/studio'
import { ipcErrorMessage } from '../lib/ipcError'

interface ReviewState {
  byRun: Record<string, CheckpointReview | null>
  /** The last refusal or failure per run, shown under the Run button. */
  errorByRun: Record<string, string | null>
  load: (runId: string) => Promise<void>
  start: (runId: string, input: CheckpointReviewInput) => Promise<boolean>
  cancel: (runId: string) => Promise<void>
  apply: (review: CheckpointReview) => void
}

export const useReviewStore = create<ReviewState>((set) => ({
  byRun: {},
  errorByRun: {},

  load: async (runId) => {
    try {
      const res = await studio().training.review(runId)
      if (res.ok) set((s) => ({ byRun: { ...s.byRun, [runId]: res.value } }))
    } catch {
      // A backend without the channel has no review to show.
    }
  },

  start: async (runId, input) => {
    set((s) => ({ errorByRun: { ...s.errorByRun, [runId]: null } }))
    try {
      const res = await studio().training.startReview(runId, input)
      if (!res.ok) {
        set((s) => ({ errorByRun: { ...s.errorByRun, [runId]: res.error } }))
        return false
      }
      set((s) => ({ byRun: { ...s.byRun, [runId]: res.value } }))
      return true
    } catch (e) {
      set((s) => ({ errorByRun: { ...s.errorByRun, [runId]: ipcErrorMessage(e) } }))
      return false
    }
  },

  cancel: async (runId) => {
    try {
      await studio().training.cancelReview(runId)
    } catch {
      // Cancelling is best effort; the next event shows where it stopped.
    }
  },

  apply: (review) =>
    set((s) => ({
      byRun: { ...s.byRun, [review.runId]: review },
      errorByRun:
        review.status === 'error'
          ? { ...s.errorByRun, [review.runId]: review.error }
          : s.errorByRun,
    })),
}))

export function subscribeReviewEvents(): () => void {
  return studio().events.onTrainingReview((e) => useReviewStore.getState().apply(e))
}
