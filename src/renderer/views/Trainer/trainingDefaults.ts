/** Hyperparameter defaults per training node type, shared by the nodes and the Adjust sidebar. */
import type { TrainingArch, TrainingBaseMode, TrainingHyperparams } from '@shared/types'
import { FULL_DEFAULTS } from '@shared/trainingVram'
import { TRAIN_FULL_NODE, TRAIN_LOKR_NODE, trainingTypeFor } from '@shared/trainingNodes'
import { SHARED_LOKR_FACTOR, SHARED_LOKR_RATE, loraDefaultsFor } from '@shared/loraDefaults'

export const LORA_DEFAULTS: TrainingHyperparams = {
  arch: 'z-image',
  baseMode: 'deturbo',
  baseQuant: 'auto',
  offload: 'auto',
  rank: 16,
  alpha: 16,
  learningRate: 1e-4,
  steps: 1500,
  batchSize: 1,
  resolution: 1024,
  saveEvery: 250,
  saveSnapshots: false,
  gpuIds: [],
  outputName: '',
  loraScope: 'full',
  captionDropout: 0.05,
  flipAugment: false,
  clipSeconds: 1,
}

// Krea 2 RAW first: the bf16 base every full-capable card can start from, and the one users ask for.
export const FINETUNE_DEFAULTS: TrainingHyperparams = {
  ...LORA_DEFAULTS,
  trainingType: 'full',
  arch: 'krea2',
  baseMode: 'raw',
  baseQuant: 'none',
  offload: 'auto',
  saveEvery: 500,
  ...FULL_DEFAULTS,
}

export const LOKR_DEFAULTS: TrainingHyperparams = {
  ...LORA_DEFAULTS,
  trainingType: 'lokr',
  learningRate: SHARED_LOKR_RATE,
  lokrFactor: SHARED_LOKR_FACTOR,
  lokrRank: 0,
}

export function defaultsFor(itemType: string): TrainingHyperparams {
  if (itemType === TRAIN_FULL_NODE) return FINETUNE_DEFAULTS
  return itemType === TRAIN_LOKR_NODE ? LOKR_DEFAULTS : LORA_DEFAULTS
}

/** Stored settings over the node's defaults, with the type pinned to the node, so a stale `full` on a LoRA node cannot run full. */
export function hyperparamsFor(
  itemType: string,
  stored: Partial<TrainingHyperparams> | undefined,
): TrainingHyperparams {
  const base = defaultsFor(itemType)
  const kind = trainingTypeFor(itemType)
  // A stored arch without its own steps or rate starts from that arch's LoRA defaults.
  const arch =
    kind === 'full'
      ? {}
      : loraDefaultsFor(
          stored?.arch ?? base.arch ?? 'z-image',
          stored?.baseMode ?? base.baseMode,
          kind,
        )
  return { ...base, ...arch, ...(stored ?? {}), trainingType: kind }
}

/** On a LoRA model or base switch, settings left at the old defaults move to the new ones; changed values stay. */
export function switchedLoraDefaults(
  current: TrainingHyperparams,
  next: TrainingArch,
  nextBase?: TrainingBaseMode,
): Partial<TrainingHyperparams> {
  const was = loraDefaultsFor(current.arch ?? 'z-image', current.baseMode, current.trainingType)
  const now = loraDefaultsFor(next, nextBase, current.trainingType)
  return {
    ...(current.steps === was.steps ? { steps: now.steps } : {}),
    ...(current.learningRate === was.learningRate ? { learningRate: now.learningRate } : {}),
    ...((current.aspectBuckets ?? false) === was.aspectBuckets
      ? { aspectBuckets: now.aspectBuckets }
      : {}),
    ...(current.resolution === was.resolution ? { resolution: now.resolution } : {}),
    ...((current.clipSeconds ?? was.clipSeconds) === was.clipSeconds
      ? { clipSeconds: now.clipSeconds }
      : {}),
  }
}
