/**
 * The Trainer sidebar's Outputs tab: what this project's training has produced.
 *
 * Run-centric rather than a file listing, because a run is what yields both artifacts - a finished
 * LoRA, or a checkpoint you can resume. (The global `models/loras/` catalog is a different thing;
 * the LoRA loader node's dropdown already covers that.)
 */
import { useEffect, useState } from 'react'
import type { TrainingRun } from '@shared/types'
import { useTrainingStore } from '../../store/trainingStore'
import { DownloadIcon, EyeIcon, PlayIcon } from '../../components/icons'
import { ReviewDialog } from './ReviewDialog'
import { DownloadLora } from './DownloadLora'
import { FinetunedModels } from './FinetunedModels'
import { RunCard } from './RunCard'
import { formatSize, loraName, snapshotName, when } from './outputFormat'

/** Opens the checkpoint review, which renders each saved LoRA on the same prompts and seed. */
function ReviewButton({ run }: { run: TrainingRun }): React.JSX.Element {
  const [open, setOpen] = useState(false)
  const video = run.hyperparams.arch === 'minimax-h3' || run.hyperparams.arch === 'ltx-2-5'
  return (
    <>
      <button
        onClick={() => setOpen(true)}
        disabled={video}
        title={
          video
            ? 'Review renders stills, so video LoRAs are not covered yet'
            : 'Render every checkpoint on the same prompts and compare'
        }
        className="flex items-center gap-1 whitespace-nowrap rounded border border-border px-1.5 py-0.5 text-[10px] text-zinc-200 hover:bg-panel disabled:opacity-40"
      >
        <EyeIcon className="h-3 w-3" /> Review checkpoints
      </button>
      {open && <ReviewDialog run={run} onClose={() => setOpen(false)} />}
    </>
  )
}

function ResumeButton({ run }: { run: TrainingRun }): React.JSX.Element {
  const resume = useTrainingStore((s) => s.resume)
  const runs = useTrainingStore((s) => s.runs)
  const blocked = runs.some((r) => r.status === 'training' || r.status === 'queued')
  return (
    <button
      onClick={() => void resume(run.id)}
      disabled={blocked}
      title={blocked ? 'Another run is using the GPU' : 'Resume from the last checkpoint'}
      className="flex items-center gap-1 rounded border border-border px-1.5 py-0.5 text-[10px] text-emerald-300 hover:bg-panel disabled:opacity-40"
    >
      <PlayIcon className="h-3 w-3" /> Resume
    </button>
  )
}

/**
 * The mid-run LoRAs a run wrote, so a run can be judged (or salvaged) without waiting for it to
 * finish. They live in the project's working dir, which no model picker scans, so "Add to models"
 * copies one into `models/loras/` where a Load LoRA node can select it.
 */
function SnapshotRows({ run }: { run: TrainingRun }): React.JSX.Element | null {
  const snapshots = useTrainingStore((s) => s.snapshotsByRun[run.id])
  const exportSnapshot = useTrainingStore((s) => s.exportSnapshot)
  const [added, setAdded] = useState<Record<number, string>>({})

  if (!snapshots || snapshots.length === 0) return null
  return (
    <div className="flex flex-col">
      <div className="pb-0.5 pl-4 pt-1 text-[10px] uppercase tracking-wide text-zinc-600">
        Snapshots
      </div>
      {snapshots.map((snap) => (
        <div key={snap.step} className="flex items-center gap-2 py-1 pl-4">
          <div className="min-w-0 flex-1">
            <span className="block truncate text-[11px] text-zinc-200" title={snapshotName(snap)}>
              {snapshotName(snap)}
            </span>
            <span className="text-[10px] text-zinc-500">
              {formatSize(snap.sizeBytes)}
              {(added[snap.step] ?? snap.loraPath)
                ? ` · added as ${(added[snap.step] ?? snap.loraPath ?? '').split('/').pop()}`
                : ''}
            </span>
          </div>
          <button
            onClick={() =>
              void exportSnapshot(run.id, snap.step).then((path) => {
                if (path) setAdded((prev) => ({ ...prev, [snap.step]: path }))
              })
            }
            disabled={!!(added[snap.step] ?? snap.loraPath)}
            title="Copy into models/loras so a Load LoRA node can pick it"
            className="shrink-0 rounded border border-border px-1.5 py-0.5 text-[10px] text-zinc-300 hover:bg-panel disabled:opacity-40"
          >
            {(added[snap.step] ?? snap.loraPath) ? 'Added' : 'Add to models'}
          </button>
          <a
            href={`${window.location.origin}/download/snapshot/${run.id}/${snap.step}`}
            download={snapshotName(snap)}
            title="Download this snapshot"
            className="shrink-0 rounded border border-border p-1 text-emerald-300 hover:bg-panel"
          >
            <DownloadIcon className="h-3 w-3" />
          </a>
        </div>
      ))}
    </div>
  )
}

export function OutputsPanel(): React.JSX.Element {
  const runs = useTrainingStore((s) => s.runs)
  const loadRuns = useTrainingStore((s) => s.loadRuns)
  const loadDatasets = useTrainingStore((s) => s.loadDatasets)

  // Opened from the side rail with no Trainer node on the canvas, so nothing else has loaded runs.
  useEffect(() => {
    void loadRuns()
    void loadDatasets()
  }, [loadRuns, loadDatasets])
  const models = runs.filter((r) => r.status === 'done' && r.outputModelPath)
  const done = runs.filter((r) => r.status === 'done' && r.outputLoraPath && !r.outputModelPath)
  const resumable = runs.filter((r) => r.status === 'interrupted' || r.status === 'failed')

  if (models.length === 0 && done.length === 0 && resumable.length === 0) {
    return (
      <div className="flex flex-1 items-center justify-center p-6 text-center text-sm text-zinc-500">
        Trained LoRAs, fine-tuned models and resumable runs show up here.
      </div>
    )
  }
  return (
    <div className="min-h-0 flex-1 overflow-y-auto">
      <FinetunedModels models={models} />
      {done.length > 0 && (
        <>
          <div className="px-3 py-1.5 text-[10px] uppercase tracking-wide text-zinc-500">
            LoRAs ({done.length})
          </div>
          {done.map((r) => (
            <RunCard
              key={r.id}
              run={r}
              title={loraName(r)}
              subtitle={`rank ${r.hyperparams.rank} · ${r.totalSteps} steps · ${r.hyperparams.resolution}px · ${when(r.updatedAt)}`}
              action={
                <>
                  <DownloadLora run={r} />
                  <ReviewButton run={r} />
                </>
              }
            >
              <SnapshotRows run={r} />
            </RunCard>
          ))}
        </>
      )}
      {resumable.length > 0 && (
        <>
          <div className="px-3 py-1.5 text-[10px] uppercase tracking-wide text-zinc-500">
            Resumable ({resumable.length})
          </div>
          {resumable.map((r) => (
            <RunCard
              key={r.id}
              run={r}
              title={r.name}
              subtitle={`stopped at ${r.step}/${r.totalSteps} · ${when(r.updatedAt)}`}
              action={<ResumeButton run={r} />}
              note={r.error}
            >
              <SnapshotRows run={r} />
            </RunCard>
          ))}
        </>
      )}
    </div>
  )
}
