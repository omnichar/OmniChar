/** "Train LoRA" node: trains an adapter on a wired dataset. */
import { type NodeProps } from '@xyflow/react'
import { WandIcon } from '../../Moodboard/nodes/NodeBadge'
import { TrainingJobNode } from './TrainingJobNode'

export function TrainerNode({ id, selected }: NodeProps): React.JSX.Element {
  return (
    <TrainingJobNode
      id={id}
      selected={!!selected}
      nodeType="train/lora"
      title="Train LoRA"
      icon={<WandIcon />}
    />
  )
}
