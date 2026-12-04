/** The three cards under the grid: what to pick, how the final LoRA compares, what is selected. */
import type { CheckpointReview } from '@shared/types'
import { finalVsBest } from './reviewGrid'

const CARD = 'rounded-lg border border-border bg-panel/40 px-3.5 py-3'
const LABEL = 'font-mono text-[10px] uppercase tracking-[0.12em] text-zinc-500'

export function ReviewSummary({
  review,
  selected,
  inModels,
}: {
  review: CheckpointReview
  selected: number | null
  inModels: boolean
}): React.JSX.Element {
  const best = review.checkpoints.find((c) => c.step === review.recommended)
  const picked = review.checkpoints.find((c) => c.step === selected)
  const versus = finalVsBest(review)

  return (
    <div className="grid gap-3 md:grid-cols-3">
      <section className={CARD}>
        <div className={LABEL}>Recommended</div>
        <div className="mt-1.5 font-mono text-xl text-zinc-100">
          {best ? `step ${best.step}` : '—'}
        </div>
        <p className="mt-1 text-[11px] leading-snug text-zinc-400">
          {best && best.mean !== null
            ? `Highest identity match across these prompts, ${Math.round(best.mean)}%.`
            : 'Not every checkpoint could be measured, so pick by eye.'}
        </p>
      </section>
      <section className={CARD}>
        <div className={LABEL}>Final vs best</div>
        <div
          className={`mt-1.5 font-mono text-xl ${
            versus === null
              ? 'text-zinc-500'
              : versus.points < 0
                ? 'text-amber-300'
                : 'text-emerald-300'
          }`}
        >
          {versus === null ? '—' : `${versus.points > 0 ? '+' : ''}${versus.points} pts`}
        </div>
        <p className="mt-1 text-[11px] leading-snug text-zinc-400">
          {versus === null
            ? 'Shown once every column has a match.'
            : versus.points < 0
              ? `The finished LoRA scores below step ${versus.best}; an earlier checkpoint held identity better.`
              : 'The finished LoRA is the best checkpoint.'}
        </p>
      </section>
      <section className={CARD}>
        <div className={LABEL}>Selected</div>
        <div className="mt-1.5 font-mono text-xl text-zinc-100">
          {picked ? `step ${picked.step}` : '—'}
        </div>
        <p className="mt-1 text-[11px] leading-snug text-zinc-400">
          {picked
            ? `${picked.mean === null ? 'Not measured' : `${Math.round(picked.mean)}% match`} · ${
                inModels ? 'in models/loras' : 'not in models/loras yet'
              }`
            : 'Click a column header to pick a checkpoint.'}
        </p>
      </section>
    </div>
  )
}
