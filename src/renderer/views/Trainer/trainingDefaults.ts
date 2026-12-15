/** Hyperparameter defaults per training node type, shared by the nodes and the Adjust sidebar. */
import type { TrainingHyperparams } from '@shared/types'
import { FULL_DEFAULTS } from '@shared/trainingVram'
import { TRAIN_FULL_NODE, trainingTypeFor } from '@shared/trainingNodes'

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

export function defaultsFor(itemType: string): TrainingHyperparams {
  return itemType === TRAIN_FULL_NODE ? FINETUNE_DEFAULTS : LORA_DEFAULTS
}

/** Stored settings over the node's defaults, with the type pinned to the node, so a stale `full` on a LoRA node cannot run full. */
export function hyperparamsFor(
  itemType: string,
  stored: Partial<TrainingHyperparams> | undefined,
): TrainingHyperparams {
  return { ...defaultsFor(itemType), ...(stored ?? {}), trainingType: trainingTypeFor(itemType) }
}
