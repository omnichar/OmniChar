/** What a full fine-tune needs, mirrored from Core's `training/full_vram.py` and pinned by a test. */
import type { GpuStat, TrainingArch, TrainingBaseMode, TrainingHyperparams } from './types'

/** Smallest card per arch in GB, from the peaks measured in TRAINING.md. */
export const FULL_MIN_VRAM_GB: Partial<Record<TrainingArch, number>> = {
  'moss-image': 24,
  'ideogram-4.6': 48,
  krea2: 64,
}

/** The archs that offer a full fine-tune. */
export const FULL_ARCHS: TrainingArch[] = ['krea2', 'moss-image', 'ideogram-4.6']

export const supportsFull = (arch: TrainingArch): boolean => FULL_ARCHS.includes(arch)

/** A full fine-tune trains the weights themselves, so only a bf16 base can be its starting point. */
export const FULL_BASES: Partial<Record<TrainingArch, TrainingBaseMode[]>> = {
  krea2: ['raw'],
  'moss-image': ['sft_bf16', 'raw_bf16'],
  'ideogram-4.6': ['bf16'],
}

/** Settings a switch to full lands on; lr is ten times below LoRA because every weight moves. */
export const FULL_DEFAULTS = {
  learningRate: 1e-5,
  steps: 2000,
  resolution: 1024,
  fullScope: 'blocks',
  extractRank: 64,
  warmupSteps: 100,
  maxGradNorm: 1.0,
} as const

/** Mirrors Core's FULL_LEARNING_RATES: Ideogram kept unrelated prompts only at 2e-6. */
export const FULL_LEARNING_RATES: Partial<Record<TrainingArch, number>> = {
  'ideogram-4.6': 2e-6,
}

export const fullLearningRate = (arch: TrainingArch): number =>
  FULL_LEARNING_RATES[arch] ?? FULL_DEFAULTS.learningRate

/** The bf16 base that matches the one picked, so SFT stays SFT when the type flips to full. */
export function fullBaseFor(arch: TrainingArch, current: TrainingBaseMode): TrainingBaseMode {
  const allowed = FULL_BASES[arch] ?? []
  if (allowed.includes(current)) return current
  if (arch === 'moss-image') return current === 'raw' ? 'raw_bf16' : 'sft_bf16'
  return allowed[0] ?? current
}

// Decimal, as Core divides by 1e9; GiB would refuse an 80GB card Core accepts.
const GB = 1e9

/** Why a full fine-tune cannot run on these GPUs, or null when it can. Unknown hardware refuses. */
export function fullFinetuneBlock(hp: TrainingHyperparams, gpus: GpuStat[]): string | null {
  if (hp.trainingType !== 'full') return null
  const arch = hp.arch ?? 'z-image'
  const need = FULL_MIN_VRAM_GB[arch]
  if (need === undefined)
    return 'Full fine-tuning is offered for Krea 2, MOSS-Image and Ideogram 4.6.'
  const allowed = FULL_BASES[arch] ?? []
  if (!allowed.includes(hp.baseMode)) return 'A full fine-tune needs a bf16 base.'
  if (hp.gpuIds.length > 1) return 'A full fine-tune runs on one GPU. Pick a single card.'
  const picked = hp.gpuIds.length ? gpus.filter((g) => hp.gpuIds.includes(g.index)) : gpus
  if (picked.length === 0) return `Needs a GPU with ${need}GB; none was detected.`
  const best = Math.max(...picked.map((g) => g.memoryTotal / GB))
  if (best < need) return `Needs ${need}GB of VRAM; the largest GPU here has ${Math.floor(best)}GB.`
  return null
}
