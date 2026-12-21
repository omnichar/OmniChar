import { describe, expect, it } from 'vitest'
import { loraDefaultsFor } from './loraDefaults'

describe('LoRA defaults per architecture', () => {
  it('trains Ideogram 4.6 slower with aspect buckets, as Core does', () => {
    expect(loraDefaultsFor('ideogram-4.6', 'bf16')).toEqual({
      steps: 1200,
      learningRate: 5e-5,
      aspectBuckets: true,
    })
  })

  it('gives Krea 2 Turbo its own defaults and leaves Krea 2 RAW on the shared ones', () => {
    expect(loraDefaultsFor('krea2', 'turbo_adapter')).toEqual({
      steps: 1000,
      learningRate: 1e-4,
      aspectBuckets: true,
    })
    expect(loraDefaultsFor('krea2', 'raw').steps).toBe(1500)
  })

  it('stops Z-Image De-Turbo at 1000 steps and turns buckets on for FLUX.1', () => {
    expect(loraDefaultsFor('z-image', 'deturbo').steps).toBe(1000)
    expect(loraDefaultsFor('z-image', 'turbo_adapter').steps).toBe(1500)
    expect(loraDefaultsFor('flux1', 'raw')).toEqual({
      steps: 1500,
      learningRate: 1e-4,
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
