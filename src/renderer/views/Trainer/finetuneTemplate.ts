/** The "Fine-tune a base model" graph, dropped as one recipe so its wiring matches the LoRA graph's. */
import { EXTRACT_LORA_NODE, TRAIN_FULL_NODE } from '@shared/trainingNodes'
import type { Recipe, RecipeConnector } from '../../lib/pngRecipe'
import { DATASET_HANDLE, METRICS_HANDLE, MODEL_HANDLE } from './nodes/handles'
import { FINETUNE_DEFAULTS } from './trainingDefaults'

const wire = (from: string, to: string, handle: string): RecipeConnector => ({
  fromItemId: from,
  toItemId: to,
  data: { sourceHandle: handle, targetHandle: handle },
})

export const FINETUNE_TEMPLATE: Recipe = {
  target: 'finetune',
  graph: {
    items: [
      { id: 'dataset', type: 'train/dataset', data: {}, x: 0, y: 0 },
      { id: 'caption', type: 'train/caption', data: { overwrite: false }, x: 340, y: 0 },
      {
        id: 'finetune',
        type: TRAIN_FULL_NODE,
        data: { hyperparams: FINETUNE_DEFAULTS },
        x: 680,
        y: 0,
      },
      { id: 'graph', type: 'train/loss', data: {}, x: 1160, y: 0 },
      { id: 'extract', type: EXTRACT_LORA_NODE, data: { rank: 64 }, x: 1160, y: 260 },
    ],
    connectors: [
      wire('dataset', 'caption', DATASET_HANDLE),
      wire('caption', 'finetune', DATASET_HANDLE),
      wire('finetune', 'graph', METRICS_HANDLE),
      wire('finetune', 'extract', MODEL_HANDLE),
    ],
  },
}
