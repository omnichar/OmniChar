import { describe, expect, it } from 'vitest'
import { LORA_DEFAULTS, hyperparamsFor, switchedLoraDefaults } from './trainingDefaults'
import { TRAIN_FULL_NODE, TRAIN_LORA_NODE } from '@shared/trainingNodes'

describe('motion LoRA defaults on a model switch', () => {
  it('moves an untouched resolution and clip length to 512px and 3s, and back', () => {
    const onH3 = { ...LORA_DEFAULTS, ...switchedLoraDefaults(LORA_DEFAULTS, 'minimax-h3') }
    expect(onH3).toMatchObject({ resolution: 512, clipSeconds: 3 })
    expect(switchedLoraDefaults({ ...onH3, arch: 'minimax-h3' }, 'krea2')).toMatchObject({
      resolution: 1024,
      clipSeconds: 1,
    })
  })

  it('keeps a resolution and clip length the user set', () => {
    const typed = { ...LORA_DEFAULTS, resolution: 768, clipSeconds: 6 }
    const moved = switchedLoraDefaults(typed, 'ltx-2-5')
    expect(moved.resolution).toBeUndefined()
    expect(moved.clipSeconds).toBeUndefined()
  })

  it('opens a new H3 node at 512px and 3s, and keeps a stored node as it was', () => {
    expect(hyperparamsFor(TRAIN_LORA_NODE, { arch: 'minimax-h3' })).toMatchObject({
      resolution: 512,
      clipSeconds: 3,
    })
    expect(
      hyperparamsFor(TRAIN_LORA_NODE, { arch: 'minimax-h3', resolution: 1024 }).resolution,
    ).toBe(1024)
    expect(hyperparamsFor(TRAIN_FULL_NODE, { arch: 'krea2' }).resolution).toBe(1024)
  })
})
