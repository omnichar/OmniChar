/** A finished run's results: every checkpoint on the same prompts and seed, scored for identity. */
import { useEffect, useState } from 'react'
import type { TrainingRun } from '@shared/types'
import { Modal } from '../../components/Modal'
import { DownloadIcon, PlayIcon } from '../../components/icons'
import { useCharacterStore } from '../../store/characterStore'
import { useMoodboardStore } from '../../store/moodboardStore'
import { useReviewStore } from '../../store/reviewStore'
import { useTrainingStore } from '../../store/trainingStore'
import { useUiStore } from '../../store/uiStore'
import { ReviewGrid } from './ReviewGrid'
import { ReviewPrompts } from './ReviewPrompts'
import { ReviewSummary } from './ReviewSummary'
import { ARCHS } from './trainingArchs'
import {
  defaultReviewPrompts,
  formatDuration,
  initialStep,
  loraPickerName,
  scoreBasis,
} from './reviewGrid'

const BTN =
  'flex items-center gap-1.5 whitespace-nowrap rounded-md border border-border px-3 py-1.5 text-xs text-zinc-200 hover:bg-panel disabled:opacity-40'

export function ReviewDialog({
  run,
  onClose,
}: {
  run: TrainingRun
  onClose: () => void
}): React.JSX.Element {
  const review = useReviewStore((s) => s.byRun[run.id])
  const error = useReviewStore((s) => s.errorByRun[run.id])
  const { load, start, cancel } = useReviewStore.getState()
  const trigger = useTrainingStore(
    (s) => s.datasets.find((d) => d.id === run.datasetId)?.triggerWord ?? '',
  )
  const snapshots = useTrainingStore((s) => s.snapshotsByRun[run.id])
  const exportSnapshot = useTrainingStore((s) => s.exportSnapshot)
  const characters = useCharacterStore((s) => s.characters)
  const loadCharacters = useCharacterStore((s) => s.load)
  const [prompts, setPrompts] = useState<string[]>(() => defaultReviewPrompts(trigger))
  const [character, setCharacter] = useState('')
  const [confirm, setConfirm] = useState(false)
  const [selected, setSelected] = useState<number | null>(null)
  const [exported, setExported] = useState<Record<number, string>>({})
  const [seededFrom, setSeededFrom] = useState<string | null>(null)

  useEffect(() => {
    void load(run.id)
    void loadCharacters()
  }, [load, loadCharacters, run.id])

  // Reopening shows what the last review used, adjusted during render rather than in an effect.
  if (review && seededFrom !== review.runId) {
    setSeededFrom(review.runId)
    setPrompts(review.prompts)
    setCharacter(review.character ?? '')
    setSelected(initialStep(review))
  }

  const running = review?.status === 'running'
  const renders = ((snapshots?.length ?? 0) + 1) * prompts.filter((p) => p.trim()).length
  const pickedFinal = review?.checkpoints.find((c) => c.step === selected)?.final ?? false
  const snapPath = (step: number): string | undefined =>
    exported[step] ?? snapshots?.find((s) => s.step === step)?.loraPath
  const modelPath =
    selected === null
      ? undefined
      : pickedFinal
        ? (run.outputLoraPath ?? undefined)
        : snapPath(selected)
  const arch = ARCHS.find((a) => a.value === (run.hyperparams.arch ?? 'z-image'))?.label ?? 'LoRA'
  const meta = [
    arch,
    `rank ${run.hyperparams.rank}`,
    `${run.totalSteps} steps`,
    formatDuration(run.trainedMs),
    typeof run.finalLoss === 'number' ? `final loss ${run.finalLoss.toFixed(3)}` : null,
  ].filter(Boolean)

  /** Copy the selected snapshot into models/loras if it is not there yet, then return its path. */
  async function ensureInModels(): Promise<string | null> {
    if (selected === null) return null
    if (modelPath) return modelPath
    const path = await exportSnapshot(run.id, selected)
    if (path) setExported((e) => ({ ...e, [selected]: path }))
    return path
  }

  async function testInStudio(): Promise<void> {
    const path = await ensureInModels()
    if (!path) return
    const { x, y } = useUiStore.getState().canvasCenter
    const node = await useMoodboardStore.getState().addCoreNode('load/lora', x, y)
    if (!node) return
    await useMoodboardStore.getState().patchItemData(node.id, {
      core: { type: 'load/lora', params: { file: loraPickerName(path), strength: 1 } },
    })
    onClose()
  }

  return (
    <Modal
      open
      onClose={onClose}
      title={`Results · ${run.name}`}
      panelClassName="max-h-[92vh] w-full max-w-6xl"
    >
      <div className="flex flex-col gap-4 p-5">
        <div className="flex flex-wrap items-end gap-4">
          <div>
            <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-emerald-300">
              ● Training complete
            </div>
            <div className="mt-1 text-lg font-semibold text-zinc-100">
              {loraPickerName(run.outputLoraPath ?? run.name)}
            </div>
            <div className="mt-1 font-mono text-[11px] text-zinc-500">{meta.join(' · ')}</div>
          </div>
          <div className="ml-auto flex flex-wrap gap-2">
            <a href={`${window.location.origin}/download/lora/${run.id}`} download className={BTN}>
              <DownloadIcon className="h-3.5 w-3.5" /> Download .safetensors
            </a>
            <button
              type="button"
              onClick={() => void testInStudio()}
              disabled={selected === null || !review || running}
              title="Add a Load LoRA node with this checkpoint to the canvas"
              className={BTN}
            >
              <PlayIcon className="h-3 w-3" /> Test in Studio
            </button>
            <button
              type="button"
              onClick={() => void ensureInModels()}
              disabled={selected === null || !!modelPath || running}
              title="Copy this checkpoint into models/loras so any Load LoRA node can pick it"
              className="whitespace-nowrap rounded-md bg-accent px-3.5 py-1.5 text-xs font-semibold text-panel hover:brightness-110 disabled:opacity-40"
            >
              {selected === null
                ? 'Pick a checkpoint'
                : modelPath
                  ? `Step ${selected} is in models`
                  : `Use step ${selected}`}
            </button>
          </div>
        </div>

        {review ? (
          <section className="overflow-hidden rounded-lg border border-border">
            <div className="flex flex-wrap items-center gap-3 border-b border-border px-3.5 py-2.5">
              <h3 className="text-sm font-semibold text-zinc-100">Pick a checkpoint</h3>
              <span className="text-[11px] text-zinc-500">
                Same prompts and seed {review.seed} at every save. {scoreBasis(review)}
              </span>
              <span className="ml-auto font-mono text-[11px] tabular-nums text-zinc-500">
                {running
                  ? `${review.done}/${review.total} rendered`
                  : review.status === 'cancelled'
                    ? `Stopped at ${review.done}/${review.total}`
                    : `${review.total} renders`}
              </span>
            </div>
            {running && (
              <div className="h-px w-full bg-border">
                <div
                  className="h-px bg-emerald-400 transition-all"
                  style={{ width: `${(review.done / Math.max(1, review.total)) * 100}%` }}
                />
              </div>
            )}
            <ReviewGrid review={review} selected={selected} onSelect={setSelected} />
          </section>
        ) : (
          <p className="rounded-lg border border-dashed border-border px-4 py-6 text-center text-xs text-zinc-500">
            No review yet. Run one below to render every checkpoint side by side.
          </p>
        )}

        {review && review.status !== 'running' && (
          <ReviewSummary review={review} selected={selected} inModels={!!modelPath} />
        )}
        {error && <p className="text-xs text-rose-300">{error}</p>}

        <ReviewPrompts
          open={!review}
          prompts={prompts}
          setPrompts={setPrompts}
          character={character}
          setCharacter={setCharacter}
          characters={characters}
          renders={renders}
          confirm={confirm}
          setConfirm={setConfirm}
          running={running}
          hasReview={!!review}
          onRun={() =>
            void start(run.id, {
              prompts: prompts.filter((p) => p.trim()),
              character: character || null,
              confirm,
            })
          }
          onStop={() => void cancel(run.id)}
        />
      </div>
    </Modal>
  )
}
