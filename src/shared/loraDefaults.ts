/** Mirrors Core's `studio/training_store.LORA_ARCH_DEFAULTS`, so the Adjust panel shows what a run trains with. */
import type { TrainingArch, TrainingBaseMode, TrainingType } from './types'

export const SHARED_LORA_STEPS = 1500
export const SHARED_LORA_RATE = 1e-4
export const SHARED_LORA_RESOLUTION = 1024
export const SHARED_CLIP_SECONDS = 1
/** Mirrors Core's `LOKR_DEFAULTS`: 5e-5, measured on Kara across seven image models. */
export const SHARED_LOKR_RATE = 5e-5
export const SHARED_LOKR_FACTOR = 8
/** Core's `kron.settings` bounds: rank 0 is a full-matrix second factor. */
export const LOKR_RANK_MAX = 128
export const LOKR_ALPHA_MAX = 1024
/** The rank the low-rank toggle starts at. */
export const LOKR_LOW_RANK = 16

export type LoraArchDefaults = {
  steps: number
  learningRate: number
  aspectBuckets: boolean
  resolution: number
  clipSeconds: number
}

// H3 measured 768px at 2.9x the step time of 512px; motion LoRAs start at 512px and a 3s clip.
const MOTION_DEFAULTS: Partial<LoraArchDefaults> = { resolution: 512, clipSeconds: 3 }

/** Keyed `arch:baseMode` before `arch`. Ideogram: internal A/B, 2026-12-20; the rest: Lin sweep, 2026-12-21. */
export const LORA_ARCH_DEFAULTS: Readonly<Record<string, Partial<LoraArchDefaults>>> = {
  'ideogram-4.6': { steps: 1200, learningRate: 5e-5, aspectBuckets: true },
  'qwen-image-2.1': { steps: 1000, aspectBuckets: true },
  'krea2:turbo_adapter': { steps: 1000, aspectBuckets: true },
  'z-image:deturbo': { steps: 1000 },
  flux1: { aspectBuckets: true },
  'minimax-h3': MOTION_DEFAULTS,
  'ltx-2-5': MOTION_DEFAULTS,
}

/** Mirrors Core's `LOKR_ARCH_DEFAULTS`, laid over the LoRA row for a LoKr run. */
export const LOKR_ARCH_DEFAULTS: Readonly<Record<string, Partial<LoraArchDefaults>>> = {
  flux1: { steps: 1000 },
  'krea2:raw': { steps: 2000, learningRate: 1e-4 },
}

/** A LoRA's starting steps, rate, aspect buckets, resolution and clip length on one architecture and base. */
export function loraDefaultsFor(
  arch: TrainingArch,
  baseMode?: TrainingBaseMode,
  trainingType?: TrainingType,
): LoraArchDefaults {
  const own = (baseMode && LORA_ARCH_DEFAULTS[`${arch}:${baseMode}`]) ?? LORA_ARCH_DEFAULTS[arch]
  const lokr =
    trainingType === 'lokr'
      ? {
          learningRate: SHARED_LOKR_RATE,
          ...((baseMode && LOKR_ARCH_DEFAULTS[`${arch}:${baseMode}`]) ?? LOKR_ARCH_DEFAULTS[arch]),
        }
      : {}
  return {
    steps: SHARED_LORA_STEPS,
    learningRate: SHARED_LORA_RATE,
    aspectBuckets: false,
    resolution: SHARED_LORA_RESOLUTION,
    clipSeconds: SHARED_CLIP_SECONDS,
    ...own,
    ...lokr,
  }
}
