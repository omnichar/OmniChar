import { describe, expect, it } from 'vitest'
import type { InlineStudioApi } from '@shared/ipc'
import type { MoodboardItem } from '@shared/types'
import { ok } from '@shared/result'
import { setStudioClient } from '../lib/studio'
import { useMoodboardStore } from './moodboardStore'

const HP = { arch: 'ideogram-4.6', trainingType: 'full', baseMode: 'bf16' }

describe('addTrainingNode', () => {
  it('puts an imported node on the board with its settings, never on the defaults', async () => {
    const seen: unknown[] = []
    const fresh = { id: 'n1', type: 'train/full', data: { datasetId: null, runId: null } }
    setStudioClient({
      moodboard: {
        addFinetune: async () => ok(fresh),
        updateItem: async (id: string, patch: { data: Record<string, unknown> }) => {
          // The node must not be on the board yet, or it mounts on Krea 2 defaults and asks for those models.
          seen.push(useMoodboardStore.getState().items.find((i) => i.id === id))
          return ok({ ...fresh, data: patch.data })
        },
      },
    } as unknown as InlineStudioApi)
    useMoodboardStore.setState({ items: [] })

    const item = await useMoodboardStore
      .getState()
      .addTrainingNode('train/full', 0, 0, { hyperparams: HP })

    expect(seen).toEqual([undefined])
    expect(item?.data.hyperparams).toEqual(HP)
    const onBoard = useMoodboardStore.getState().items as MoodboardItem[]
    expect(onBoard.map((i) => i.data.hyperparams)).toEqual([HP])
  })

  it('adds a node from the menu without a patch', async () => {
    let patches = 0
    setStudioClient({
      moodboard: {
        addTrainer: async () => ok({ id: 'n2', type: 'train/lora', data: {} }),
        updateItem: async () => {
          patches += 1
          return ok(null)
        },
      },
    } as unknown as InlineStudioApi)
    useMoodboardStore.setState({ items: [] })

    await useMoodboardStore.getState().addTrainingNode('train/lora', 0, 0)

    expect(patches).toBe(0)
    expect(useMoodboardStore.getState().items.map((i) => i.id)).toEqual(['n2'])
  })
})
