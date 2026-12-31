/** The Adjust sidebar's LoKr settings, shown in place of a LoRA's rank and alpha. */
import { lokrLayer } from '@shared/lokrSize'
import {
  LOKR_ALPHA_MAX,
  LOKR_LOW_RANK,
  LOKR_RANK_MAX,
  SHARED_LOKR_FACTOR,
} from '@shared/loraDefaults'
import type { TrainingHyperparams } from '@shared/types'
import { NumberField } from './NumberField'

const FACTORS = [
  { value: 4, label: '4 (largest, closest to a full fine-tune)' },
  { value: 8, label: '8 (recommended)' },
  { value: 16, label: '16 (smallest)' },
]

// A 3072-wide layer is typical of these models' attention, so it serves as the worked example.
const EXAMPLE_WIDTH = 3072

export function LokrFields({
  hp,
  set,
}: {
  hp: TrainingHyperparams
  set: <K extends keyof TrainingHyperparams>(key: K, value: TrainingHyperparams[K]) => void
}): React.JSX.Element {
  const factor = hp.lokrFactor ?? SHARED_LOKR_FACTOR
  const rank = hp.lokrRank ?? 0
  const lowRank = rank > 0
  const layer = lokrLayer(EXAMPLE_WIDTH, EXAMPLE_WIDTH, factor, rank)
  const second = rank > 0 ? `rank ${rank} pair for the ${layer.w2.join('x')}` : layer.w2.join('x')
  return (
    <div className="flex flex-col gap-3 rounded-md border border-border bg-black/20 p-2.5">
      <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
        Factor
        <select
          value={factor}
          onChange={(e) => set('lokrFactor', Number(e.target.value))}
          className="rounded-md border border-border bg-black/30 px-2 py-1 text-sm text-zinc-100 outline-none focus:border-zinc-500"
        >
          {FACTORS.map((o) => (
            <option key={o.value} value={o.value}>
              {o.label}
            </option>
          ))}
        </select>
        <span className="text-[10px] text-zinc-600">
          A {EXAMPLE_WIDTH}-wide layer trains an {layer.w1.join('x')} block and a {second}:{' '}
          {layer.weights.toLocaleString()} weights, about what a rank-{layer.loraRank} LoRA holds.
        </span>
      </label>

      <label className="flex items-start gap-2 text-[11px] text-zinc-400">
        <input
          type="checkbox"
          checked={lowRank}
          onChange={(e) => set('lokrRank', e.target.checked ? LOKR_LOW_RANK : 0)}
          className="mt-0.5 accent-emerald-500"
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-zinc-200">Low-rank second factor</span>
          <span className="text-zinc-500">
            Off trains both blocks in full. On makes the file smaller and the adapter weaker.
          </span>
        </span>
      </label>
      {lowRank && (
        <div className="grid grid-cols-2 gap-3">
          <NumberField
            label="Rank"
            value={rank}
            onChange={(v) => set('lokrRank', Math.min(LOKR_RANK_MAX, Math.max(1, Math.round(v))))}
          />
          <NumberField
            label="Alpha"
            value={hp.alpha || rank}
            onChange={(v) => set('alpha', Math.min(LOKR_ALPHA_MAX, Math.max(0.01, v)))}
          />
        </div>
      )}
    </div>
  )
}
