/** Labels the Trained tab prints for a run and its files. */
import type { TrainingRun, TrainingSnapshot } from '@shared/types'

export function when(ms: number): string {
  const d = new Date(ms)
  return `${d.toLocaleDateString()} ${d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`
}

/** The filename a run produced, without the `loras/` prefix. */
export function loraName(run: TrainingRun): string {
  return (run.outputLoraPath ?? '').split('/').pop() ?? ''
}

/** The model file a full fine-tune wrote, without the `diffusion_models/` prefix. */
export function modelName(run: TrainingRun): string {
  return (run.outputModelPath ?? '').split('/').pop() ?? ''
}

/** The snapshot's filename on disk, e.g. `step-000500.safetensors`. */
export function snapshotName(snap: TrainingSnapshot): string {
  return snap.path.split('/').pop() || `step-${snap.step}.safetensors`
}

export function formatSize(bytes: number): string {
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(1)} GB`
  return bytes >= 1024 ** 2
    ? `${Math.round(bytes / 1024 ** 2)} MB`
    : `${Math.round(bytes / 1024)} KB`
}
