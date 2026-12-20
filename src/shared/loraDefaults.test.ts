import { describe, expect, it } from 'vitest'
import { loraDefaultsFor } from './loraDefaults'

describe('LoRA defaults per architecture', () => {
  it('trains Ideogram 4.6 slower with aspect buckets, as Core does', () => {
    expect(loraDefaultsFor('ideogram-4.6')).toEqual({
      steps: 1200,
      learningRate: 5e-5,
      aspectBuckets: true,
    })
  })

  it('keeps the shared defaults everywhere else', () => {
    expect(loraDefaultsFor('flux2')).toEqual({
      steps: 1500,
      learningRate: 1e-4,
      aspectBuckets: false,
    })
  })
})
