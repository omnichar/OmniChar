/** "Train LoKr" node: trains a Kronecker-product adapter on a wired dataset. */
import { TRAIN_LOKR_NODE } from '@shared/trainingNodes'
import { type NodeProps } from '@xyflow/react'
import { GridIcon } from '../../Moodboard/nodes/NodeBadge'
import { TrainingJobNode } from './TrainingJobNode'

export function LokrTrainerNode({ id, selected }: NodeProps): React.JSX.Element {
  return (
    <TrainingJobNode
      id={id}
      selected={!!selected}
      nodeType={TRAIN_LOKR_NODE}
      title="Train LoKr"
      icon={<GridIcon />}
    />
  )
}
