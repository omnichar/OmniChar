/** "Extract LoRA" node: distils the wired fine-tune into an adapter that loads like any LoRA. */
import { useEffect } from 'react'
import { type NodeProps } from '@xyflow/react'
import { PortHandle } from '../../Moodboard/nodes/PortHandle'
import { topStyle } from '../../Moodboard/nodes/nodeSize'
import { useTrainingStore } from '../../../store/trainingStore'
import { useGenerationStore } from '../../../store/generationStore'
import { NodeFrame } from '../../Moodboard/nodes/NodeFrame'
import { AdjustIcon, FunnelIcon, NodeBadge, NodeBadgeRow } from '../../Moodboard/nodes/NodeBadge'
import { NodeRunToolbar } from '../../Moodboard/nodes/NodeRunToolbar'
import { useBoardActions } from '../../Moodboard/nodes/boardActions'
import { LORA_HANDLE, MODEL_HANDLE, wiredRunId } from './handles'

const fileName = (path: string | null | undefined): string => (path ?? '').split('/').pop() ?? ''

export function ExtractLoraNode({ id, selected }: NodeProps): React.JSX.Element {
  const { items, connectors, toggleSettings, settingsItemId } = useBoardActions()
  const item = items.find((i) => i.id === id)
  const runWorkflow = useGenerationStore((s) => s.runWorkflow)
  const runs = useTrainingStore((s) => s.runs)
  const loadRuns = useTrainingStore((s) => s.loadRuns)

  useEffect(() => {
    void loadRuns()
  }, [loadRuns])

  const sourceRunId = wiredRunId(id, connectors, items)
  const source = runs.find((r) => r.id === sourceRunId) ?? null
  const ownRunId = (item?.data.runId as string | null | undefined) ?? null
  const progress = useTrainingStore((s) => (ownRunId ? s.progressByRun[ownRunId] : undefined))
  const rank = Number(item?.data.rank ?? 64)
  const wired = connectors.some((c) => c.toItemId === id)
  const busy = !!progress && progress.fraction < 1
  const otherRunning = runs.some((r) => r.status === 'training' || r.status === 'queued')
  const extracted = source?.outputLoraPath ? fileName(source.outputLoraPath) : null

  const message = !wired
    ? 'Wire a Fine-tune Model node'
    : !source
      ? 'Runs after the fine-tune finishes'
      : source.status !== 'done'
        ? `Fine-tune ${source.status} · ${source.step}/${source.totalSteps}`
        : extracted
          ? `Extracted · ${extracted}`
          : `Ready · ${fileName(source.outputModelPath)}`

  return (
    <>
      <NodeRunToolbar
        isTarget={!!selected}
        // Extraction is a few minutes of SVD with no checkpoint to stop at, so it offers no Stop.
        busy={false}
        onRun={() => void runWorkflow(id)}
        onStop={() => undefined}
        disabled={!wired || busy || otherRunning}
        disabledReason={
          !wired ? 'Wire a Fine-tune Model node first' : busy ? 'Extracting' : 'The GPU is busy'
        }
        runLabel="Extract LoRA"
      />
      <NodeBadgeRow dragNodeId={id}>
        <NodeBadge icon={<FunnelIcon />}>Extract LoRA</NodeBadge>
        <NodeBadge tone="info" accent={busy ? 'text-emerald-400' : undefined}>
          rank {rank}
        </NodeBadge>
      </NodeBadgeRow>
      <NodeFrame id={id} selected={!!selected} padded={false} subtleSelect minWidth={240}>
        <div className="flex h-full flex-col">
          <div className="relative flex flex-1 items-center justify-center overflow-hidden bg-black px-3">
            {busy && (
              <span className="absolute left-2 top-2 z-10 rounded-full bg-black/70 px-2 py-0.5 text-[10px] text-emerald-300">
                {progress?.status ?? 'extracting'}
              </span>
            )}
            <span className="truncate text-center text-[11px] text-zinc-400" title={message}>
              {message}
            </span>
            {busy && (
              <div className="absolute bottom-0 left-0 h-px w-full bg-zinc-800">
                <div
                  className="h-full bg-emerald-500 transition-[width] duration-500"
                  style={{ width: `${Math.min(100, (progress?.fraction ?? 0) * 100)}%` }}
                />
              </div>
            )}
          </div>
          <div className="flex items-center justify-between border-t border-border bg-surface/90 px-2 py-1">
            <span className="truncate text-[10px] text-zinc-500">
              {extracted ? 'in models/loras' : 'SVD of the weight change'}
            </span>
            <button
              data-gen-settings-toggle
              onClick={() => toggleSettings(id)}
              title="Adjust extraction settings"
              className={`nodrag rounded p-1 hover:bg-panel ${
                settingsItemId === id ? 'text-zinc-100' : 'text-zinc-400'
              }`}
            >
              <AdjustIcon className="h-4 w-4" />
            </button>
          </div>
        </div>
      </NodeFrame>
      <PortHandle id={MODEL_HANDLE} label="Model" kind="model" side="input" style={topStyle(0)} />
      <PortHandle id={LORA_HANDLE} label="LoRA" kind="lora" side="output" style={topStyle(0)} />
    </>
  )
}
