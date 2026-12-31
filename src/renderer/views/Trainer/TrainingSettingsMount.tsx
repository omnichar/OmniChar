/** Mounts the training Adjust sidebar off the same slot the Core one uses, so only one can show. */
import { EXTRACT_LORA_NODE, TRAIN_FULL_NODE, TRAIN_LOKR_NODE } from '@shared/trainingNodes'
import { useGenerationStore } from '../../store/generationStore'
import { useMoodboardStore } from '../../store/moodboardStore'
import { TrainerSettingsPanel } from './TrainerSettingsPanel'

const ADJUSTABLE = new Set([
  'train/lora',
  TRAIN_LOKR_NODE,
  TRAIN_FULL_NODE,
  EXTRACT_LORA_NODE,
  'train/caption',
])

export function TrainingSettingsMount(): React.JSX.Element | null {
  const itemId = useGenerationStore((s) => s.settingsCoreItemId)
  const item = useMoodboardStore((s) => s.items.find((i) => i.id === itemId))
  if (!item || !ADJUSTABLE.has(item.type)) return null
  return <TrainerSettingsPanel itemId={item.id} />
}
