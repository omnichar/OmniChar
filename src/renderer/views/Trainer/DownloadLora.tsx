import type { TrainingRun } from '@shared/types'
import { DownloadIcon } from '../../components/icons'
import { loraName } from './outputFormat'

/** The finished LoRA. Always on the card, never behind the collapse: it is what the run produced. */
export function DownloadLora({ run }: { run: TrainingRun }): React.JSX.Element {
  return (
    <a
      href={`${window.location.origin}/download/lora/${run.id}`}
      download={loraName(run)}
      title={`Download ${loraName(run)}`}
      className="flex items-center gap-1 whitespace-nowrap rounded border border-border px-1.5 py-0.5 text-[10px] text-emerald-300 hover:bg-panel"
    >
      <DownloadIcon className="h-3 w-3" /> Download .safetensors
    </a>
  )
}
