/** The Adjust sidebar's full fine-tune settings, shown in place of rank, alpha and LoRA scope. */
import type { TrainingFullScope, TrainingHyperparams } from '@shared/types'
import { FULL_DEFAULTS, FULL_MIN_VRAM_GB } from '@shared/trainingVram'
import { NumberField } from './NumberField'

export function FullFinetuneFields({
  hp,
  set,
  block,
}: {
  hp: TrainingHyperparams
  set: <K extends keyof TrainingHyperparams>(key: K, value: TrainingHyperparams[K]) => void
  /** Why this machine cannot run it, from the same check the node's Run button uses. */
  block: string | null
}): React.JSX.Element {
  const need = FULL_MIN_VRAM_GB[hp.arch ?? 'z-image']
  return (
    <div className="flex flex-col gap-3 rounded-md border border-border bg-black/20 p-2.5">
      <span className="text-[11px] text-zinc-400">
        Trains every transformer weight and writes a new base model, about the size of the one you
        started from. Needs a <span className="text-zinc-200">{need}GB</span> card at 1024px.
      </span>
      {block && <span className="text-[11px] text-amber-300">{block}</span>}

      <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
        What trains
        <select
          value={hp.fullScope ?? FULL_DEFAULTS.fullScope}
          onChange={(e) => set('fullScope', e.target.value as TrainingFullScope)}
          className="rounded-md border border-border bg-black/30 px-2 py-1 text-sm text-zinc-100 outline-none focus:border-zinc-500"
        >
          <option value="blocks">Transformer blocks (recommended)</option>
          <option value="all">Everything, embeddings and norms too</option>
        </select>
        <span className="text-[10px] text-zinc-600">
          Leaving embeddings and norms frozen keeps a small dataset from shifting the whole model.
        </span>
      </label>

      <div className="grid grid-cols-2 gap-3">
        <NumberField
          label="Warmup steps"
          value={hp.warmupSteps ?? FULL_DEFAULTS.warmupSteps}
          step={50}
          onChange={(v) => set('warmupSteps', Math.max(0, Math.round(v)))}
        />
        <NumberField
          label="Grad clip"
          value={hp.maxGradNorm ?? FULL_DEFAULTS.maxGradNorm}
          step={0.1}
          onChange={(v) => set('maxGradNorm', Math.max(0, v))}
        />
        <NumberField
          label="Extract LoRA rank"
          value={hp.extractRank ?? FULL_DEFAULTS.extractRank}
          step={16}
          onChange={(v) => set('extractRank', Math.max(0, Math.round(v)))}
        />
      </div>
      <span className="-mt-1 text-[10px] text-zinc-600">
        At the end the change is also saved as a LoRA of this rank, small enough to share or load on
        another base build. 0 skips it.
      </span>
    </div>
  )
}
