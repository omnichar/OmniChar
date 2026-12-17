/** The Adjust sidebar's face-likeness settings, shown for the archs Core sets defaults for. */
import type { TrainingArch, TrainingHyperparams } from '@shared/types'
import {
  LIKENESS_DEFAULTS,
  LOW_NOISE_RANGE,
  MODEL_LOW_NOISE_SHARE,
  resolvedLikeness,
  supportsLikeness,
} from '@shared/likenessDefaults'
import { NumberField } from './NumberField'

const pct = (share: number): number => Math.round(share * 1000) / 10

export function TrainingLikenessFields({
  arch,
  hp,
  set,
}: {
  arch: TrainingArch
  hp: TrainingHyperparams
  set: <K extends keyof TrainingHyperparams>(key: K, value: TrainingHyperparams[K]) => void
}): React.JSX.Element | null {
  const defaults = LIKENESS_DEFAULTS[arch]
  if (!defaults || !supportsLikeness(arch) || hp.trainingType === 'full') return null
  const { lowNoiseShare, emaDecay } = resolvedLikeness(arch, hp)
  const modelShare = MODEL_LOW_NOISE_SHARE[arch] ?? 0
  const [low, high] = LOW_NOISE_RANGE

  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3">
        <NumberField
          label="Face detail share (%)"
          value={pct(lowNoiseShare)}
          step={1}
          // 0 hands the schedule back to the model; anything else is held inside Core's range.
          onChange={(v) =>
            set('lowNoiseShare', v <= 0 ? 0 : Math.min(high, Math.max(low, v / 100)))
          }
        />
      </div>
      <span className="-mt-1 text-[10px] text-zinc-600">
        {lowNoiseShare > 0
          ? `${pct(lowNoiseShare)}% of steps train near the finished image, where faces and fine detail are learned. The model's own schedule gives ${pct(modelShare)}%.`
          : `The model's own schedule: ${pct(modelShare)}% of steps near the finished image.`}{' '}
        {pct(defaults.lowNoiseShare)}% held a face best in our tests. 0 uses the model&apos;s own.
      </span>

      <label className="flex items-start gap-2 text-[11px] text-zinc-400">
        <input
          type="checkbox"
          checked={emaDecay > 0}
          onChange={(e) => set('emaDecay', e.target.checked ? defaults.emaDecay : 0)}
          className="mt-0.5 accent-emerald-500"
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-zinc-200">
            Save the averaged LoRA (EMA {emaDecay || defaults.emaDecay})
          </span>
          <span className="text-zinc-500">
            Saves a running average of the last steps instead of the last step alone, so one noisy
            batch does not reshape the face. On by default.
          </span>
        </span>
      </label>
    </div>
  )
}
