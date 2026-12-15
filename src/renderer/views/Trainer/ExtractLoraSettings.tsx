/** Extract LoRA node settings: the rank and filename of the adapter it writes. */
import { useBoardActions } from '../Moodboard/nodes/boardActions'
import { XIcon } from '../Moodboard/nodes/NodeBadge'
import { NumberField } from './NumberField'

export function ExtractLoraSettings({ itemId }: { itemId: string }): React.JSX.Element | null {
  const { items, patchData, toggleSettings } = useBoardActions()
  const item = items.find((i) => i.id === itemId)
  if (!item) return null
  const rank = Number(item.data.rank ?? 64)
  return (
    <div className="absolute right-0 top-0 z-40 flex h-full w-80 flex-col gap-3 overflow-y-auto border-l border-border bg-panel p-4 shadow-2xl">
      <div className="flex items-center justify-between">
        <span className="text-sm font-medium text-zinc-200">Extract LoRA settings</span>
        <button
          onClick={() => toggleSettings(itemId)}
          className="rounded p-1 text-zinc-400 hover:bg-panel hover:text-zinc-200"
          title="Close"
        >
          <XIcon className="h-3.5 w-3.5" />
        </button>
      </div>
      <NumberField
        label="Rank"
        value={rank}
        step={16}
        onChange={(v) =>
          void patchData(itemId, { rank: Math.min(256, Math.max(4, Math.round(v))) })
        }
      />
      <span className="-mt-1 text-[10px] text-zinc-600">
        Higher keeps more of the fine-tune and makes a bigger file. 64 is about 0.3GB on Krea 2.
      </span>
      <label className="flex flex-col gap-1 text-[11px] text-zinc-400">
        Output LoRA name
        <input
          value={String(item.data.outputName ?? '')}
          placeholder="auto (from the model name)"
          onChange={(e) => void patchData(itemId, { outputName: e.target.value })}
          className="rounded-md border border-border bg-black/30 px-2 py-1 text-sm text-zinc-100 outline-none focus:border-zinc-500"
        />
        <span className="text-[10px] text-zinc-600">
          Saved as models/loras/&lt;name&gt;.safetensors
        </span>
      </label>
    </div>
  )
}
