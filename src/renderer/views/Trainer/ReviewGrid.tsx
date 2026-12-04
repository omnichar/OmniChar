/** Prompts down the side, checkpoints across the top; a column header picks that checkpoint. */
import type { CheckpointReview } from '@shared/types'
import { resolveMedia } from '../../lib/media'
import { useLightboxStore } from '../../store/lightboxStore'
import { reviewHeaders, reviewRows, type ReviewHeader } from './reviewGrid'

const TONE: Record<NonNullable<ReviewHeader['tone']>, string> = {
  good: 'text-emerald-300',
  mid: 'text-amber-300',
  low: 'text-rose-300',
}

export function ReviewGrid({
  review,
  selected,
  onSelect,
}: {
  review: CheckpointReview
  selected: number | null
  onSelect: (step: number) => void
}): React.JSX.Element {
  const headers = reviewHeaders(review)
  const rows = reviewRows(review)
  const openLightbox = useLightboxStore((s) => s.open)
  const columns = `minmax(140px, 180px) repeat(${headers.length}, minmax(120px, 1fr))`
  const tint = (step: number | undefined): string => (step === selected ? 'bg-accent/[0.06]' : '')

  return (
    <div className="overflow-x-auto">
      <div
        className="grid"
        role="radiogroup"
        aria-label="Checkpoint"
        style={{ gridTemplateColumns: columns, minWidth: 160 + headers.length * 130 }}
      >
        <div className="border-b border-border px-3 py-2.5" />
        {headers.map((h) => (
          <button
            key={h.step}
            type="button"
            role="radio"
            aria-checked={h.step === selected}
            onClick={() => onSelect(h.step)}
            className={`flex flex-col items-start gap-0.5 border-b-2 px-2.5 py-2.5 text-left transition-colors hover:bg-panel ${
              h.step === selected ? 'border-accent bg-accent/[0.06]' : 'border-transparent'
            }`}
          >
            <span className="font-mono text-[11px] text-zinc-100">
              step {h.step}
              {h.final ? ' · final' : ''}
            </span>
            <span className={`font-mono text-[11px] ${h.tone ? TONE[h.tone] : 'text-zinc-500'}`}>
              {h.match ? `${h.match} match` : 'not measured'}
            </span>
            {h.recommended && (
              <span className="text-[9px] font-semibold uppercase tracking-[0.12em] text-accent">
                Recommended
              </span>
            )}
          </button>
        ))}
        {rows.map((row) => (
          <div key={row.prompt} className="contents">
            <div className="border-t border-border/60 px-3 py-2.5 text-[11px] leading-snug text-zinc-400">
              {row.prompt}
            </div>
            {row.cells.map((cell, index) => {
              const step = headers[index]?.step
              return (
                <div
                  key={step ?? index}
                  className={`border-t border-border/60 p-1.5 ${tint(step)}`}
                >
                  {cell ? (
                    <button
                      type="button"
                      onClick={() => openLightbox({ src: resolveMedia(cell.path), kind: 'image' })}
                      className="relative block w-full overflow-hidden rounded-md"
                      title={
                        cell.score === null
                          ? 'No face measured'
                          : `${Math.round(cell.score)}% match`
                      }
                    >
                      <img
                        src={resolveMedia(cell.path)}
                        alt={`Step ${step}: ${row.prompt}`}
                        className="aspect-[4/5] w-full bg-black object-cover"
                        loading="lazy"
                      />
                      {cell.score !== null && (
                        <span className="absolute bottom-1 right-1 rounded bg-black/70 px-1 font-mono text-[10px] text-zinc-100">
                          {Math.round(cell.score)}%
                        </span>
                      )}
                    </button>
                  ) : (
                    <div className="aspect-[4/5] w-full animate-pulse rounded-md bg-panel" />
                  )}
                </div>
              )
            })}
          </div>
        ))}
      </div>
    </div>
  )
}
