import { describe, expect, it } from 'vitest'
import { loraDefaultsFor } from './loraDefaults'

describe('LoRA defaults per architecture', () => {
  it('trains Ideogram 4.6 slower with aspect buckets, as Core does', () => {
    expect(loraDefaultsFor('ideogram-4.6', 'bf16')).toEqual({
      steps: 1200,
      learningRate: 5e-5,
      aspectBuckets: true,
      resolution: 1024,
      clipSeconds: 1,
    })
  })

  it('trains Qwen-Image 2.1 for 1000 steps at its own aspect and the shared rate, as Core does', () => {
    expect(loraDefaultsFor('qwen-image-2.1', 'bf16')).toEqual({
      steps: 1000,
      learningRate: 1e-4,
      aspectBuckets: true,
      resolution: 1024,
      clipSeconds: 1,
    })
  })

  it('gives Krea 2 Turbo its own defaults and leaves Krea 2 RAW on the shared ones', () => {
    expect(loraDefaultsFor('krea2', 'turbo_adapter')).toMatchObject({
      steps: 1000,
      learningRate: 1e-4,
      aspectBuckets: true,
    })
    expect(loraDefaultsFor('krea2', 'raw').steps).toBe(1500)
  })

  it('stops Z-Image De-Turbo at 1000 steps and turns buckets on for FLUX.1', () => {
    expect(loraDefaultsFor('z-image', 'deturbo').steps).toBe(1000)
    expect(loraDefaultsFor('z-image', 'turbo_adapter').steps).toBe(1500)
    expect(loraDefaultsFor('flux1', 'raw')).toMatchObject({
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
      resolution: 1024,
      clipSeconds: 1,
    })
  })

  it('starts motion LoRAs at 512px and a 3s clip', () => {
    for (const arch of ['minimax-h3', 'ltx-2-5'] as const) {
      expect(loraDefaultsFor(arch)).toMatchObject({ resolution: 512, clipSeconds: 3, steps: 1500 })
    }
  })

  it('trains a Krea 2 RAW LoKr at 1e-4 for 2,000 steps and leaves Turbo on the shared rate', () => {
    expect(loraDefaultsFor('krea2', 'raw', 'lokr')).toMatchObject({
      steps: 2000,
      learningRate: 1e-4,
    })
    expect(loraDefaultsFor('krea2', 'turbo_adapter', 'lokr')).toMatchObject({
      steps: 1000,
      learningRate: 5e-5,
    })
    expect(loraDefaultsFor('krea2', 'raw', 'lora').learningRate).toBe(1e-4)
    expect(loraDefaultsFor('flux1', 'raw', 'lokr').steps).toBe(1000)
  })
})
