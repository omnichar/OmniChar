/** The body every trainer node shares; the bound `runId` persists so a reload can Resume. */
import { TRAIN_FULL_NODE, TRAIN_LOKR_NODE, TRAIN_LORA_NODE } from '@shared/trainingNodes'
import { useEffect, useMemo } from 'react'
import { PortHandle } from '../../Moodboard/nodes/PortHandle'
import { topStyle } from '../../Moodboard/nodes/nodeSize'
import type { TrainingHyperparams, TrainingRun } from '@shared/types'
import { SHARED_LOKR_FACTOR } from '@shared/loraDefaults'
import { useTrainingStore } from '../../../store/trainingStore'
import { useGenerationStore } from '../../../store/generationStore'
import { useCoreNodesStore } from '../../../store/coreNodesStore'
import { activeDownload, useModelRequirementsStore } from '../../../store/modelRequirementsStore'
import { NodeFrame } from '../../Moodboard/nodes/NodeFrame'
import { AdjustIcon, AlertIcon, NodeBadge, NodeBadgeRow } from '../../Moodboard/nodes/NodeBadge'
import { NodeRunToolbar } from '../../Moodboard/nodes/NodeRunToolbar'
import { useGraphMenu } from '../../Moodboard/nodes/useGraphMenu'
import { fullFinetuneBlock } from '@shared/trainingVram'
import {
  DATASET_HANDLE,
  LORA_HANDLE,
  METRICS_HANDLE,
  MODEL_HANDLE,
  wiredDatasetId,
} from './handles'
import { useBoardActions } from '../../Moodboard/nodes/boardActions'
import { hyperparamsFor } from '../trainingDefaults'
import { TrainingLog } from './TrainingLog'

export interface TrainingJobProps {
  id: string
  selected: boolean
  /** The node's own type, which is what declares the base checkpoint it needs. */
  nodeType: typeof TRAIN_LORA_NODE | typeof TRAIN_LOKR_NODE | typeof TRAIN_FULL_NODE
  title: string
  icon: React.JSX.Element
}

/** Run / Stop / Resume, derived from the bound run's status. */
type Control = 'run' | 'stop' | 'resume'

function controlFor(run: TrainingRun | null): Control {
  if (!run) return 'run'
  if (run.status === 'training' || run.status === 'queued') return 'stop'
  if (run.status === 'interrupted' || run.status === 'failed') return 'resume'
  return 'run'
}

export function TrainingJobNode({
  id,
  selected,
  nodeType,
  title,
  icon,
}: TrainingJobProps): React.JSX.Element {
  const { items, connectors, toggleSettings, settingsItemId, patchData } = useBoardActions()
  const item = items.find((i) => i.id === id)

  const runWorkflow = useGenerationStore((s) => s.runWorkflow)
  const runs = useTrainingStore((s) => s.runs)
  const loadRuns = useTrainingStore((s) => s.loadRuns)
  const cancel = useTrainingStore((s) => s.cancel)
  const resume = useTrainingStore((s) => s.resume)
  const datasets = useTrainingStore((s) => s.datasets)

  const wired = wiredDatasetId(id, connectors, items)
  const own = (item?.data.datasetId as string | null | undefined) ?? null
  const datasetId = wired ?? own
  const dataset = datasets.find((d) => d.id === datasetId) ?? null
  const runId = (item?.data.runId as string | null | undefined) ?? null
  const run = runs.find((r) => r.id === runId) ?? null
  const progress = useTrainingStore((s) => (runId ? s.progressByRun[runId] : undefined))
  const logs = useTrainingStore((s) => (runId ? s.logsByRun[runId] : undefined)) ?? []

  // Datasets too: the node can carry its own dataset id with no Load Dataset node on the canvas.
  useEffect(() => {
    void loadRuns()
    void useTrainingStore.getState().loadDatasets()
  }, [loadRuns])

  // Another node holding the GPU blocks this one (the backend allows one run at a time).
  const otherRunning = runs.some(
    (r) => r.id !== runId && (r.status === 'training' || r.status === 'queued'),
  )
  const control = controlFor(run)
  const stored = item?.data.hyperparams
  const hp = hyperparamsFor(nodeType, stored)
  const full = hp.trainingType === 'full'
  const gpus = useTrainingStore((s) => s.systemStats?.gpus)
  // Refuse before the run, not mid-load: a card too small for a full fine-tune dies minutes in.
  const vramBlock = gpus ? fullFinetuneBlock(hp, gpus) : full ? 'Waiting for GPU info' : null

  // Asked of this node, not a generation node: Turbo's training adapter is on no generation node's list.
  const arch = hp.arch ?? 'z-image'
  const reqParams = useMemo(
    () => ({ hyperparams: { arch, baseMode: hp.baseMode } }),
    [arch, hp.baseMode],
  )
  // Keyed per arch and base, or two Train LoRA nodes would overwrite each other's answer.
  const reqKey = `${nodeType}:${arch}:${hp.baseMode}`
  useEffect(() => {
    void useModelRequirementsStore
      .getState()
      .checkOnUse(nodeType, 'Training needs the base model.', reqParams, reqKey)
  }, [nodeType, reqKey, reqParams])
  const registryVersion = useCoreNodesStore((s) => s.registryVersion)
  const loadReqs = useModelRequirementsStore((s) => s.load)
  const openReqs = useModelRequirementsStore((s) => s.open)
  const reqs = useModelRequirementsStore((s) => s.byType[reqKey])
  const downloadsForType = useModelRequirementsStore((s) => s.downloads[reqKey])
  useEffect(() => {
    void loadReqs(nodeType, reqParams, reqKey)
  }, [nodeType, reqKey, reqParams, registryVersion, loadReqs])
  const modelsMissing = reqs ? !reqs.allPresent : false
  const download = downloadsForType ? activeDownload(downloadsForType, reqs) : null

  const fraction = progress?.fraction ?? run?.progressFraction ?? 0
  const step = progress?.step ?? run?.step ?? 0
  const totalSteps = progress?.totalSteps || run?.totalSteps || hp.steps

  const onControl = async (): Promise<void> => {
    if (control === 'stop' && runId) return void cancel(runId)
    // Resume goes straight to the service: re-running the graph would recaption and start over.
    if (control === 'resume' && runId) return void resume(runId)
    if (!datasetId) return
    // Stores the node's own type, so neither unopened defaults nor a stale `full` reach Core.
    if (stored?.trainingType !== hp.trainingType) await patchData(id, { hyperparams: hp })
    // Everything upstream runs first, in order. The node learns its run id from `trainingNodeBound`.
    await runWorkflow(id)
  }

  const busy = control === 'stop'
  const statusLabel = run ? run.status : 'idle'
  // `train/*` are all REBUILDABLE, so a recipe carries a dataset-and-settings setup to another project.
  const graphMenu = useGraphMenu(id, 'training')

  return (
    <>
      {/* Visible while training even when unselected, so a run can always be stopped. */}
      <NodeRunToolbar
        isTarget={!!selected || busy}
        busy={busy}
        onRun={() => void onControl()}
        onStop={() => void onControl()}
        disabled={!busy && (!datasetId || otherRunning || (control === 'run' && !!vramBlock))}
        disabledReason={
          !datasetId
            ? 'Wire a dataset first'
            : otherRunning
              ? 'Another training run is using the GPU'
              : (vramBlock ?? '')
        }
        runLabel={control === 'resume' ? 'Resume Training' : 'Start Training'}
        stopLabel="Stop Training"
        menuItems={graphMenu.items}
        menuNote={graphMenu.note}
      />
      <NodeBadgeRow dragNodeId={id}>
        <NodeBadge icon={icon}>{title}</NodeBadge>
        <NodeBadge tone="info" accent={busy ? 'text-emerald-400' : undefined}>
          {badgeText(hp)}
        </NodeBadge>
        {(modelsMissing || download) && (
          <button
            onClick={() => openReqs(reqKey)}
            title={download ? 'Downloading base model…' : 'Base model missing - click to download'}
            className={`nodrag flex h-6 items-center gap-1 rounded-full border px-2 text-[10px] font-medium shadow-sm backdrop-blur ${
              download
                ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                : 'animate-pulse border-amber-500/40 bg-amber-500/10 text-amber-300 hover:animate-none hover:bg-amber-500/20'
            }`}
          >
            <AlertIcon className="h-3.5 w-3.5" />
            {download ? `${Math.round(download.fraction * 100)}%` : 'Base model'}
          </button>
        )}
      </NodeBadgeRow>
      <NodeFrame id={id} selected={!!selected} padded={false} subtleSelect minWidth={260}>
        <div className="flex h-full flex-col">
          <div className="relative flex-1 overflow-hidden bg-black">
            {busy && (
              <span className="absolute left-2 top-2 z-10 rounded-full bg-black/70 px-2 py-0.5 text-[10px] text-emerald-300">
                {progress?.status ?? 'training'} · {step}/{totalSteps}
              </span>
            )}
            <TrainingLog
              logs={logs}
              padTop={busy}
              empty={
                <span className={vramBlock && dataset ? 'text-amber-300/80' : 'text-zinc-500'}>
                  {!dataset
                    ? 'Wire a dataset to train'
                    : control === 'run' && vramBlock
                      ? vramBlock
                      : `Ready · ${dataset.name}`}
                </span>
              }
            />
            {busy && (
              <div className="absolute bottom-0 left-0 h-px w-full bg-zinc-800">
                <div
                  className="h-full bg-emerald-500 transition-[width] duration-500"
                  style={{ width: `${Math.min(100, fraction * 100)}%` }}
                />
              </div>
            )}
          </div>
          <div className="flex items-center justify-between border-t border-border bg-surface/90 px-2 py-1">
            <span className="truncate text-[10px] text-zinc-500">
              {statusLabel}
              {run ? ` · ${step}/${totalSteps}` : ''}
            </span>
            <button
              data-gen-settings-toggle
              onClick={() => toggleSettings(id)}
              title="Adjust training settings"
              className={`nodrag rounded p-1 hover:bg-panel ${
                settingsItemId === id ? 'text-zinc-100' : 'text-zinc-400'
              }`}
            >
              <AdjustIcon className="h-4 w-4" />
            </button>
          </div>
        </div>
      </NodeFrame>
      <PortHandle
        id={DATASET_HANDLE}
        label="Dataset"
        kind="dataset"
        side="input"
        style={topStyle(0)}
      />
      {/* A LoRA run's adapter files as a character payload; a fine-tune's model feeds Extract LoRA. */}
      {full ? (
        <PortHandle
          id={MODEL_HANDLE}
          label="Model"
          kind="model"
          side="output"
          style={topStyle(0)}
        />
      ) : (
        <PortHandle
          id={LORA_HANDLE}
          label={hp.trainingType === 'lokr' ? 'LoKr' : 'LoRA'}
          kind="lora"
          side="output"
          style={topStyle(0)}
        />
      )}
      <PortHandle
        id={METRICS_HANDLE}
        label="Graph"
        kind="metrics"
        side="output"
        style={topStyle(1)}
      />
    </>
  )
}

/** What the run trains, at a glance: the scope, the factor or the rank. */
function badgeText(hp: TrainingHyperparams): string {
  if (hp.trainingType === 'full') return `full · ${hp.fullScope ?? 'blocks'}`
  if (hp.trainingType !== 'lokr') return `rank ${hp.rank}`
  const rank = hp.lokrRank ?? 0
  return `factor ${hp.lokrFactor ?? SHARED_LOKR_FACTOR}${rank ? ` · rank ${rank}` : ''}`
}
