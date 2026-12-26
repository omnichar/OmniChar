/** Mirrors Core's `studio/training_store.LORA_ARCH_DEFAULTS`, so the Adjust panel shows what a run trains with. */
import type { TrainingArch, TrainingBaseMode } from './types'

export const SHARED_LORA_STEPS = 1500
export const SHARED_LORA_RATE = 1e-4
export const SHARED_LORA_RESOLUTION = 1024
export const SHARED_CLIP_SECONDS = 1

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

/** A LoRA's starting steps, rate, aspect buckets, resolution and clip length on one architecture and base. */
export function loraDefaultsFor(arch: TrainingArch, baseMode?: TrainingBaseMode): LoraArchDefaults {
  const own = (baseMode && LORA_ARCH_DEFAULTS[`${arch}:${baseMode}`]) ?? LORA_ARCH_DEFAULTS[arch]
  return {
    steps: SHARED_LORA_STEPS,
    learningRate: SHARED_LORA_RATE,
    aspectBuckets: false,
    resolution: SHARED_LORA_RESOLUTION,
    clipSeconds: SHARED_CLIP_SECONDS,
    ...own,
  }
}
