/** Mirrors Core's `training/likeness_defaults.py`, so the Adjust panel shows what a run trains with. */
import type { TrainingArch, TrainingHyperparams } from './types'

/** Ideogram 4.6's are from the 2026-12-17 Lin A/B: each scored +0.10 likeness over its default. */
export const LIKENESS_DEFAULTS: Partial<
  Record<TrainingArch, { lowNoiseShare: number; emaDecay: number }>
> = {
  'ideogram-4.6': { lowNoiseShare: 0.16, emaDecay: 0.98 },
  // EMA only: its own schedule already gives 24% below noise 0.5, more than Ideogram's 16%.
  'qwen-image-2.1': { lowNoiseShare: 0, emaDecay: 0.98 },
}

/** Each model's own share of steps below noise 0.5 at 1024; Ideogram's logit-normal mean gives 4.5%. */
export const MODEL_LOW_NOISE_SHARE: Partial<Record<TrainingArch, number>> = {
  'ideogram-4.6': 0.045,
  // Qwen-Image 2.1's shift of 2.0 at 1024 puts 24% of steps below noise 0.5.
  'qwen-image-2.1': 0.244,
}

/** Mirrors Core's `noise_share.SHARE_RANGE`. */
export const LOW_NOISE_RANGE = [0.02, 0.6] as const

export const supportsLikeness = (arch: TrainingArch): boolean => arch in LIKENESS_DEFAULTS

/** What the run will train with: the user's value, else the arch default; LoRA only. */
export function resolvedLikeness(
  arch: TrainingArch,
  hp: Pick<TrainingHyperparams, 'lowNoiseShare' | 'emaDecay' | 'trainingType'>,
): { lowNoiseShare: number; emaDecay: number } {
  const defaults = hp.trainingType === 'full' ? undefined : LIKENESS_DEFAULTS[arch]
  return {
    lowNoiseShare: hp.lowNoiseShare ?? defaults?.lowNoiseShare ?? 0,
    emaDecay: hp.emaDecay ?? defaults?.emaDecay ?? 0,
  }
}
