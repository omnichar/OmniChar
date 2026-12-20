/** Mirrors Core's `studio/training_store.LORA_ARCH_DEFAULTS`, so the Adjust panel shows what a run trains with. */
import type { TrainingArch } from './types'

export const SHARED_LORA_STEPS = 1500
export const SHARED_LORA_RATE = 1e-4

export type LoraArchDefaults = { steps: number; learningRate: number; aspectBuckets: boolean }

/** Selena6 A/B, 2026-12-20: 1500 steps at 1e-4 broke the image at 1.0; 1200 at 5e-5 with buckets matched references. */
export const LORA_ARCH_DEFAULTS: Partial<Record<TrainingArch, LoraArchDefaults>> = {
  'ideogram-4.6': { steps: 1200, learningRate: 5e-5, aspectBuckets: true },
}

/** A LoRA's starting steps, learning rate and aspect buckets on one architecture. */
export function loraDefaultsFor(arch: TrainingArch): LoraArchDefaults {
  return (
    LORA_ARCH_DEFAULTS[arch] ?? {
      steps: SHARED_LORA_STEPS,
      learningRate: SHARED_LORA_RATE,
      aspectBuckets: false,
    }
  )
}
