import { describe, expect, it } from 'vitest'
import { LORA_DEFAULTS, hyperparamsFor, switchedLoraDefaults } from './trainingDefaults'
import { TRAIN_FULL_NODE, TRAIN_LOKR_NODE, TRAIN_LORA_NODE } from '@shared/trainingNodes'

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

describe('LoKr defaults', () => {
  it('pins a LoKr node to lokr at the LoKr rate, factor 8 and a full-matrix second factor', () => {
    const hp = hyperparamsFor(TRAIN_LOKR_NODE, { trainingType: 'lora' })
    expect(hp).toMatchObject({
      trainingType: 'lokr',
      learningRate: 5e-5,
      lokrFactor: 8,
      lokrRank: 0,
    })
  })

  it('keeps the LoKr rate over an arch whose LoRA row sets its own, as Core does', () => {
    expect(hyperparamsFor(TRAIN_LOKR_NODE, { arch: 'ideogram-4.6' }).learningRate).toBe(5e-5)
    expect(hyperparamsFor(TRAIN_LOKR_NODE, { arch: 'ideogram-4.6' }).steps).toBe(1200)
  })

  it('keeps an untouched LoKr rate on a model switch', () => {
    const hp = hyperparamsFor(TRAIN_LOKR_NODE, undefined)
    expect(switchedLoraDefaults(hp, 'ideogram-4.6').learningRate).toBe(5e-5)
  })
})
