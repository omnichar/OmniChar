/** Training node types, shared so the canvas, the store and the export agree on one spelling. */
import type { TrainingType } from './types'

export const TRAIN_LORA_NODE = 'train/lora'
export const TRAIN_FULL_NODE = 'train/full'
export const EXTRACT_LORA_NODE = 'train/extract_lora'

/** The node decides the training type; a stored value never overrides it. */
export const trainingTypeFor = (itemType: string): TrainingType =>
  itemType === TRAIN_FULL_NODE ? 'full' : 'lora'
