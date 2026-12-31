import { describe, expect, it } from 'vitest'
import { factorize, lokrLayer } from './lokrSize'

describe('factorize mirrors Core', () => {
  // The same cases core/tests/test_lokr.py pins against models/kron.factorize.
  it.each([
    [1024, 8, 8, 128],
    [4096, -1, 64, 64],
    [3072, 8, 8, 384],
    [3072, 16, 16, 192],
    [3072, -1, 48, 64],
    [12, 8, 3, 4],
    [7, 8, 1, 7],
  ])('%i at factor %i', (dimension, factor, small, large) => {
    expect(factorize(dimension, factor)).toEqual({ small, large })
  })
})

describe('lokrLayer', () => {
  it('counts a full-matrix layer', () => {
    const layer = lokrLayer(3072, 3072, 8, 0)
    expect(layer.w1).toEqual([8, 8])
    expect(layer.w2).toEqual([384, 384])
    expect(layer.weights).toBe(64 + 384 * 384)
    expect(layer.loraRank).toBe(24)
  })

  it('counts a low-rank second factor', () => {
    expect(lokrLayer(3072, 3072, 8, 16).weights).toBe(64 + 16 * 768)
  })

  it('falls back to full matrix when the rank saves nothing', () => {
    expect(lokrLayer(64, 64, 8, 16).weights).toBe(64 + 8 * 8)
  })
})
