import { describe, expect, it } from 'vitest'
import { LIKENESS_DEFAULTS, LOW_NOISE_RANGE, resolvedLikeness } from './likenessDefaults'

describe('likeness defaults', () => {
  it('pins the values Core applies in training/likeness_defaults.py', () => {
    expect(LIKENESS_DEFAULTS['ideogram-4.6']).toEqual({ lowNoiseShare: 0.16, emaDecay: 0.98 })
    expect(LOW_NOISE_RANGE).toEqual([0.02, 0.6])
  })

  it('resolves an unset Ideogram LoRA to the measured defaults', () => {
    expect(resolvedLikeness('ideogram-4.6', {})).toEqual({ lowNoiseShare: 0.16, emaDecay: 0.98 })
  })

  it('keeps an explicit zero as off', () => {
    expect(resolvedLikeness('ideogram-4.6', { lowNoiseShare: 0, emaDecay: 0 })).toEqual({
      lowNoiseShare: 0,
      emaDecay: 0,
    })
  })

  it('applies nothing to other archs or to a full fine-tune', () => {
    expect(resolvedLikeness('z-image', {})).toEqual({ lowNoiseShare: 0, emaDecay: 0 })
    expect(resolvedLikeness('ideogram-4.6', { trainingType: 'full' })).toEqual({
      lowNoiseShare: 0,
      emaDecay: 0,
    })
  })
})
