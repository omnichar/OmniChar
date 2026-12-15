/** The Trained tab's fine-tuned models: each one's size, its download and its extracted LoRA. */
import { useState } from 'react'
import type { TrainingRun } from '@shared/types'
import { useTrainingStore } from '../../store/trainingStore'
import { DownloadIcon } from '../../components/icons'
import { DownloadLora } from './DownloadLora'
import { RunCard } from './RunCard'
import { formatSize, modelName, when } from './outputFormat'

/** A full fine-tune's model. It is already in diffusion_models/, so the Generate node can pick it. */
function DownloadModel({ run }: { run: TrainingRun }): React.JSX.Element {
  return (
    <a
      href={`${window.location.origin}/download/model/${run.id}`}
      download={modelName(run)}
      title={`Download ${modelName(run)}`}
      className="flex items-center gap-1 whitespace-nowrap rounded border border-border px-1.5 py-0.5 text-[10px] text-emerald-300 hover:bg-panel"
    >
      <DownloadIcon className="h-3 w-3" /> Download model
    </a>
  )
}

/** Distils the fine-tune into a LoRA, or offers the one already extracted. */
function ExtractButton({ run }: { run: TrainingRun }): React.JSX.Element {
  const extractLora = useTrainingStore((s) => s.extractLora)
  const runs = useTrainingStore((s) => s.runs)
  const [working, setWorking] = useState(false)
  if (run.outputLoraPath) return <DownloadLora run={run} />
  const blocked = runs.some((r) => r.status === 'training' || r.status === 'queued')
  const rank = run.hyperparams.extractRank || 64
  return (
    <button
      onClick={() => {
        setWorking(true)
        void extractLora(run.id, rank).finally(() => setWorking(false))
      }}
      disabled={blocked || working}
      title={blocked ? 'Another run is using the GPU' : `Save the change as a rank ${rank} LoRA`}
      className="flex items-center gap-1 whitespace-nowrap rounded border border-border px-1.5 py-0.5 text-[10px] text-zinc-200 hover:bg-panel disabled:opacity-40"
    >
      {working ? 'Extracting' : `Extract LoRA (rank ${rank})`}
    </button>
  )
}

export function FinetunedModels({ models }: { models: TrainingRun[] }): React.JSX.Element | null {
  if (models.length === 0) return null
  return (
    <>
      <div className="px-3 py-1.5 text-[10px] uppercase tracking-wide text-zinc-500">
        Fine-tuned models ({models.length})
      </div>
      {models.map((r) => (
        <RunCard
          key={r.id}
          run={r}
          title={modelName(r)}
          subtitle={`full · ${r.totalSteps} steps · ${r.hyperparams.resolution}px${
            r.outputModelBytes ? ` · ${formatSize(r.outputModelBytes)}` : ''
          } · ${when(r.updatedAt)}`}
          action={
            <>
              <DownloadModel run={r} />
              <ExtractButton run={r} />
            </>
          }
        >
          {/* Full checkpoints are whole models, so they are resumed from, not added as LoRAs. */}
          {null}
        </RunCard>
      ))}
    </>
  )
}
