/** The architectures the Trainer offers, with the labels its panels show. */
import type { TrainingArch } from '@shared/types'

export const ARCHS: { value: TrainingArch; label: string }[] = [
  { value: 'z-image', label: 'Z-Image' },
  { value: 'krea2', label: 'Krea 2' },
  { value: 'flux1', label: 'FLUX.1' },
  { value: 'flux2', label: 'FLUX.2' },
  { value: 'minimax-h3', label: 'MiniMax H3 (video)' },
  // "(video)" like H3, not "(video + audio)": the model generates a soundtrack, but training only
  // adapts the video branch, and this label sits in the Trainer.
  { value: 'ltx-2-5', label: 'LTX-2.5 (video)' },
  { value: 'moss-image', label: 'MOSS-Image' },
  { value: 'ideogram-4.6', label: 'Ideogram 4.6' },
  { value: 'qwen-image-2.1', label: 'Qwen-Image 2.1' },
]
