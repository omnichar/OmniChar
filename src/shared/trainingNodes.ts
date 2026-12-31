/** Training node types, shared so the canvas, the store and the export agree on one spelling. */
import type { TrainingType } from './types'

export const TRAIN_LORA_NODE = 'train/lora'
export const TRAIN_LOKR_NODE = 'train/lokr'
export const TRAIN_FULL_NODE = 'train/full'
export const EXTRACT_LORA_NODE = 'train/extract_lora'

/** The node decides the training type; a stored value never overrides it. */
export const trainingTypeFor = (itemType: string): TrainingType =>
  itemType === TRAIN_FULL_NODE ? 'full' : itemType === TRAIN_LOKR_NODE ? 'lokr' : 'lora'

export type TrainerNodeType =
  | typeof TRAIN_LORA_NODE
  | typeof TRAIN_LOKR_NODE
  | typeof TRAIN_FULL_NODE

/** Whether a node type starts a training run, as Train LoRA, Train LoKr and Fine-tune Model do. */
export const isTrainerNode = (itemType: string): itemType is TrainerNodeType =>
  itemType === TRAIN_LORA_NODE || itemType === TRAIN_LOKR_NODE || itemType === TRAIN_FULL_NODE
