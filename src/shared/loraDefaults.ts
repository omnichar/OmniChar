/** Mirrors Core's `studio/training_store.LORA_ARCH_DEFAULTS`, so the Adjust panel shows what a run trains with. */
import type { TrainingArch, TrainingBaseMode } from './types'

export const SHARED_LORA_STEPS = 1500
export const SHARED_LORA_RATE = 1e-4

export type LoraArchDefaults = { steps: number; learningRate: number; aspectBuckets: boolean }

/** Keyed `arch:baseMode` before `arch`. Ideogram: internal A/B, 2026-12-20; the rest: Lin sweep, 2026-12-21. */
export const LORA_ARCH_DEFAULTS: Readonly<Record<string, Partial<LoraArchDefaults>>> = {
  'ideogram-4.6': { steps: 1200, learningRate: 5e-5, aspectBuckets: true },
  'krea2:turbo_adapter': { steps: 1000, aspectBuckets: true },
  'z-image:deturbo': { steps: 1000 },
  flux1: { aspectBuckets: true },
}

/** A LoRA's starting steps, learning rate and aspect buckets on one architecture and base. */
export function loraDefaultsFor(arch: TrainingArch, baseMode?: TrainingBaseMode): LoraArchDefaults {
  const own = (baseMode && LORA_ARCH_DEFAULTS[`${arch}:${baseMode}`]) ?? LORA_ARCH_DEFAULTS[arch]
  return {
    steps: SHARED_LORA_STEPS,
    learningRate: SHARED_LORA_RATE,
    aspectBuckets: false,
    ...own,
  }
}
