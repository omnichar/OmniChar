/** One run on the Trained tab, collapsed to a line until its snapshots are worth opening. */
import { useEffect, useState } from 'react'
import type { TrainingRun } from '@shared/types'
import { useTrainingStore } from '../../store/trainingStore'
import { ChevronDownIcon, ChevronRightIcon } from '../../components/icons'

/** The snapshot count loads while collapsed, because it is what says a card is worth opening. */
export function RunCard({
  run,
  title,
  subtitle,
  action,
  note,
  children,
}: {
  run: TrainingRun
  title: string
  subtitle: string
  /** The run's own artifact, kept on the header: it is the reason the card exists. */
  action: React.ReactNode
  /** Why a run stopped. Stays visible collapsed, since it is the reason to look at the card. */
  note?: string | null
  /** Revealed on expand. The mid-run snapshots, which are the long, browsable part. */
  children: React.ReactNode
}): React.JSX.Element {
  const [open, setOpen] = useState(false)
  const snapshots = useTrainingStore((s) => s.snapshotsByRun[run.id])
  const loadSnapshots = useTrainingStore((s) => s.loadSnapshots)
  const count = snapshots?.length ?? 0

  useEffect(() => {
    void loadSnapshots(run.id)
  }, [loadSnapshots, run.id, run.step])

  return (
    <div className="flex flex-col gap-1 border-b border-border px-3 py-2">
      <button
        onClick={() => setOpen((o) => !o)}
        disabled={count === 0}
        aria-expanded={open}
        title={count === 0 ? 'No mid-run snapshots' : 'Show mid-run snapshots'}
        className="flex w-full items-center gap-1.5 text-left disabled:cursor-default"
      >
        {/* Only a card with something to reveal gets a chevron; the spacer keeps titles aligned. */}
        {count === 0 ? (
          <span className="h-3 w-3 shrink-0" />
        ) : open ? (
          <ChevronDownIcon className="h-3 w-3 shrink-0 text-zinc-500" />
        ) : (
          <ChevronRightIcon className="h-3 w-3 shrink-0 text-zinc-500" />
        )}
        <span className="min-w-0 flex-1">
          <span className="block truncate text-sm text-zinc-100" title={title}>
            {title}
          </span>
          <span className="block truncate text-[10px] text-zinc-500">{subtitle}</span>
        </span>
        {count > 0 && (
          <span
            title={`${count} mid-run snapshot${count === 1 ? '' : 's'}`}
            className="shrink-0 rounded bg-black/40 px-1.5 py-0.5 text-[10px] tabular-nums text-zinc-400"
          >
            {count}
          </span>
        )}
      </button>
      {note && <span className="text-[10px] text-amber-400/80">{note}</span>}
      {/* Below the name, as it was: the run's own file is not something to go looking for. */}
      <div className="flex flex-wrap gap-2 pt-0.5">{action}</div>
      {open && children}
    </div>
  )
}
