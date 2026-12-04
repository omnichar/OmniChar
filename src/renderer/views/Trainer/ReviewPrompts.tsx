/** What a review renders and scores against; collapsed once a review exists. */
import type { CharacterSummary } from '@shared/types'
import { PlayIcon } from '../../components/icons'

const FIELD =
  'rounded-md border border-border bg-black/30 px-2 py-1.5 text-xs text-zinc-100 outline-none focus:border-zinc-500 disabled:opacity-60'

export function ReviewPrompts({
  open,
  prompts,
  setPrompts,
  character,
  setCharacter,
  characters,
  renders,
  confirm,
  setConfirm,
  running,
  hasReview,
  onRun,
  onStop,
}: {
  open: boolean
  prompts: string[]
  setPrompts: (next: string[]) => void
  character: string
  setCharacter: (next: string) => void
  characters: CharacterSummary[]
  renders: number
  confirm: boolean
  setConfirm: (next: boolean) => void
  running: boolean
  hasReview: boolean
  onRun: () => void
  onStop: () => void
}): React.JSX.Element {
  return (
    <details open={open} className="group rounded-lg border border-border">
      <summary className="flex cursor-pointer items-center gap-2 px-3.5 py-2.5 text-xs text-zinc-300">
        <span className="font-medium">Prompts and scoring</span>
        <span className="text-zinc-500">
          {prompts.filter((p) => p.trim()).length} prompts · about {renders} renders
        </span>
      </summary>
      <div className="flex flex-col gap-3 border-t border-border px-3.5 py-3">
        <p className="text-[11px] text-zinc-500">
          Every checkpoint renders on these prompts with one seed, so the only difference between
          columns is how far the LoRA trained. The base reloads once per checkpoint.
        </p>
        <div className="grid gap-3 md:grid-cols-[1fr_240px]">
          <div className="flex flex-col gap-1.5">
            {prompts.map((p, i) => (
              <input
                key={i}
                value={p}
                maxLength={500}
                disabled={running}
                aria-label={`Prompt ${i + 1}`}
                onChange={(e) => setPrompts(prompts.map((x, j) => (j === i ? e.target.value : x)))}
                className={FIELD}
              />
            ))}
          </div>
          <div className="flex flex-col gap-2">
            <label className="flex flex-col gap-1 text-[11px] text-zinc-500">
              Score against
              <select
                value={character}
                disabled={running}
                onChange={(e) => setCharacter(e.target.value)}
                className={FIELD}
              >
                <option value="">The dataset’s own faces</option>
                {character && !characters.some((c) => c.file === character) && (
                  <option value={character}>{character}</option>
                )}
                {characters.map((c) => (
                  <option key={c.file} value={c.file}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>
            {renders > 24 && (
              <label className="flex items-center gap-2 text-[11px] text-zinc-400">
                <input
                  type="checkbox"
                  checked={confirm}
                  onChange={(e) => setConfirm(e.target.checked)}
                />
                Run all {renders} renders
              </label>
            )}
            {running ? (
              <button
                type="button"
                onClick={onStop}
                className="rounded-md border border-border px-3 py-1.5 text-xs text-zinc-200 hover:bg-panel"
              >
                Stop
              </button>
            ) : (
              <button
                type="button"
                onClick={onRun}
                className="flex items-center justify-center gap-1.5 rounded-md border border-emerald-500/60 px-3 py-1.5 text-xs font-medium text-emerald-300 hover:bg-emerald-500/10"
              >
                <PlayIcon className="h-3 w-3" />
                {hasReview ? 'Run again' : 'Run review'}
              </button>
            )}
          </div>
        </div>
      </div>
    </details>
  )
}
