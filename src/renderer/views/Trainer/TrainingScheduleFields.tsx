/** The Adjust sidebar's learning-rate schedule and aspect-bucket settings, for LoRAs and fine-tunes. */
import type { TrainingHyperparams, TrainingLrSchedule } from '@shared/types'
import { NumberField } from './NumberField'

const SCHEDULES: { value: TrainingLrSchedule; label: string }[] = [
  { value: 'constant', label: 'Constant' },
  { value: 'cosine', label: 'Cosine decay' },
  { value: 'cosine_restarts', label: 'Cosine restarts' },
]

export function TrainingScheduleFields({
  hp,
  set,
  video,
}: {
  hp: TrainingHyperparams
  set: <K extends keyof TrainingHyperparams>(key: K, value: TrainingHyperparams[K]) => void
  /** Clips train on one frame grid, so buckets do not apply to them. */
  video: boolean
}): React.JSX.Element {
  const schedule = hp.lrSchedule ?? 'constant'
  const cycles = hp.lrCycles ?? 3
  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-2 gap-3">
        <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
          LR schedule
          <select
            value={schedule}
            onChange={(e) => set('lrSchedule', e.target.value as TrainingLrSchedule)}
            className="rounded-md border border-border bg-black/30 px-2 py-1 text-sm text-zinc-100 outline-none focus:border-zinc-500"
          >
            {SCHEDULES.map((o) => (
              <option key={o.value} value={o.value}>
                {o.label}
              </option>
            ))}
          </select>
        </label>
        {schedule === 'cosine_restarts' && (
          <NumberField
            label="Restarts"
            value={cycles}
            onChange={(v) => set('lrCycles', Math.min(20, Math.max(1, Math.round(v))))}
          />
        )}
      </div>
      <span className="-mt-1 text-[10px] text-zinc-600">
        {schedule === 'constant'
          ? 'The same rate every step.'
          : schedule === 'cosine'
            ? 'Starts at the learning rate and eases down to zero by the last step.'
            : `Eases down to zero and jumps back to the full rate, ${cycles} time${cycles === 1 ? '' : 's'} over the run, every ${Math.max(1, Math.round(hp.steps / cycles))} steps.`}
      </span>

      {!video && (
        <label className="flex items-start gap-2 text-[11px] text-zinc-400">
          <input
            type="checkbox"
            checked={hp.aspectBuckets ?? false}
            onChange={(e) => set('aspectBuckets', e.target.checked)}
            className="mt-0.5 accent-emerald-500"
          />
          <span className="flex flex-col gap-0.5">
            <span className="text-zinc-200">Train at each image&apos;s own shape</span>
            <span className="text-zinc-500">
              A tall card trains tall instead of being cropped to a square, so its top and bottom
              are kept. Each image stays at or under {hp.resolution}x{hp.resolution} pixels, up to
              2:1.
            </span>
          </span>
        </label>
      )}
    </div>
  )
}
