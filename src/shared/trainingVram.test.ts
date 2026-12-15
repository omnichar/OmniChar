import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import type { GpuStat, TrainingHyperparams } from './types'
import {
  FULL_ARCHS,
  FULL_DEFAULTS,
  FULL_LEARNING_RATES,
  FULL_MIN_VRAM_GB,
  fullBaseFor,
  fullFinetuneBlock,
  fullLearningRate,
} from './trainingVram'
import { trainingTypeFor } from './trainingNodes'

/** Core's table is the authority; if the two drift the panel promises a card the run refuses. */
const TRAINING = join(__dirname, '../../core/src/inline_core/training')

/** Core keys the table by `archs.NAME`, so each name is resolved through arch.py. */
function coreTable(): Record<string, number> {
  const consts = readFileSync(join(TRAINING, 'arch.py'), 'utf8')
  const value = (name: string): string =>
    new RegExp(`^${name}\\s*=\\s*["']([^"']+)["']`, 'm').exec(consts)?.[1] ?? name
  const src = readFileSync(join(TRAINING, 'full_vram.py'), 'utf8')
  const body = /FULL_MIN_VRAM_GB[^=]*=\s*\{([^}]*)\}/.exec(src)?.[1] ?? ''
  return Object.fromEntries(
    [...body.matchAll(/(?:archs\.(\w+)|["']([\w.-]+)["'])\s*:\s*(\d+(?:\.\d+)?)/g)].map((m) => [
      m[1] ? value(m[1]) : m[2],
      Number(m[3]),
    ]),
  )
}

const gpu = (gb: number, index = 0): GpuStat => ({
  index,
  name: 'test',
  utilization: 0,
  memoryUsed: 0,
  memoryTotal: gb * 1e9,
  temperature: null,
})

const hp = (over: Partial<TrainingHyperparams>): TrainingHyperparams => ({
  arch: 'krea2',
  baseMode: 'raw',
  trainingType: 'full',
  rank: 16,
  alpha: 16,
  learningRate: 1e-5,
  steps: 2000,
  batchSize: 1,
  resolution: 1024,
  saveEvery: 250,
  gpuIds: [],
  ...over,
})

describe('full fine-tune VRAM minimums', () => {
  it('match Core', () => {
    expect(coreTable()).toEqual(FULL_MIN_VRAM_GB)
  })

  it('cover exactly the archs that offer full', () => {
    expect(Object.keys(FULL_MIN_VRAM_GB).sort()).toEqual([...FULL_ARCHS].sort())
  })
})

/** Core's merged defaults for a full run; the panel shows these, so they must be what trains. */
function coreFullDefaults(): Record<string, number> {
  const src = readFileSync(join(TRAINING, '../studio/training_store.py'), 'utf8')
  const body = /^FULL_DEFAULTS[^=]*=\s*\{([^}]*)\}/m.exec(src)?.[1] ?? ''
  return Object.fromEntries(
    [...body.matchAll(/["'](\w+)["']\s*:\s*([\d.e-]+)/g)].map((m) => [m[1], Number(m[2])]),
  )
}

describe('full fine-tune defaults', () => {
  it('match Core for learning rate, steps and resolution', () => {
    const { learningRate, steps, resolution } = FULL_DEFAULTS
    expect(coreFullDefaults()).toEqual({ learningRate, steps, resolution })
  })

  it('match Core for the per-model learning rates', () => {
    const src = readFileSync(join(TRAINING, '../studio/training_store.py'), 'utf8')
    const body = /^FULL_LEARNING_RATES[^=]*=\s*\{([^}]*)\}/m.exec(src)?.[1] ?? ''
    const core = Object.fromEntries(
      [...body.matchAll(/["']([\w.-]+)["']\s*:\s*([\d.e-]+)/g)].map((m) => [m[1], Number(m[2])]),
    )
    expect(core).toEqual(FULL_LEARNING_RATES)
    expect(fullLearningRate('ideogram-4.6')).toBe(2e-6)
    expect(fullLearningRate('krea2')).toBe(FULL_DEFAULTS.learningRate)
  })
})

describe('trainingTypeFor', () => {
  it('derives the type from the node, so only Fine-tune Model trains full', () => {
    expect(trainingTypeFor('train/full')).toBe('full')
    expect(trainingTypeFor('train/lora')).toBe('lora')
  })
})

describe('fullFinetuneBlock', () => {
  it('lets a LoRA run through untouched', () => {
    expect(fullFinetuneBlock(hp({ trainingType: 'lora' }), [])).toBeNull()
  })

  it('refuses a card under the minimum and names both numbers', () => {
    expect(fullFinetuneBlock(hp({}), [gpu(48)])).toBe(
      'Needs 64GB of VRAM; the largest GPU here has 48GB.',
    )
    expect(fullFinetuneBlock(hp({}), [gpu(80)])).toBeNull()
  })

  it('fails closed when no GPU is reported', () => {
    expect(fullFinetuneBlock(hp({}), [])).toMatch(/none was detected/)
  })

  it('refuses more than one GPU, as Core does', () => {
    expect(fullFinetuneBlock(hp({ gpuIds: [0, 1] }), [gpu(80, 0), gpu(80, 1)])).toMatch(/one GPU/)
  })

  it('checks only the GPU picked', () => {
    expect(fullFinetuneBlock(hp({ gpuIds: [1] }), [gpu(80, 0), gpu(24, 1)])).toMatch(/24GB/)
  })

  it('refuses an int8 base and an arch without full', () => {
    expect(fullFinetuneBlock(hp({ arch: 'moss-image', baseMode: 'sft' }), [gpu(80)])).toMatch(
      /bf16 base/,
    )
    expect(fullFinetuneBlock(hp({ arch: 'flux2' }), [gpu(80)])).toMatch(/offered for/)
  })

  it('maps an int8 MOSS pick to its bf16 twin', () => {
    expect(fullBaseFor('moss-image', 'sft')).toBe('sft_bf16')
    expect(fullBaseFor('moss-image', 'raw')).toBe('raw_bf16')
    expect(fullBaseFor('ideogram-4.6', 'int8')).toBe('bf16')
    expect(fullBaseFor('krea2', 'turbo_adapter')).toBe('raw')
  })
})
