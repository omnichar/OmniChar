/** "Fine-tune Model" node: trains every transformer weight of a base model on a wired dataset. */
import { TRAIN_FULL_NODE } from '@shared/trainingNodes'
import { type NodeProps } from '@xyflow/react'
import { TargetIcon } from '../../Moodboard/nodes/NodeBadge'
import { TrainingJobNode } from './TrainingJobNode'

export function FinetuneNode({ id, selected }: NodeProps): React.JSX.Element {
  return (
    <TrainingJobNode
      id={id}
      selected={!!selected}
      nodeType={TRAIN_FULL_NODE}
      title="Fine-tune Model"
      icon={<TargetIcon />}
    />
  )
}
