/** The trainer's streamed stdout, one unwrapped line per entry, with per-line and whole-log copy. */
import { useEffect, useRef, useState } from 'react'
import { copyText } from '../../../lib/clipboard'
import { CopyIcon } from '../../../components/icons'

export function TrainingLog({
  logs,
  padTop,
  empty,
}: {
  logs: string[]
  /** Leaves room for the status pill above the first line. */
  padTop: boolean
  empty: React.ReactNode
}): React.JSX.Element {
  // Follows the tail only while already at the bottom, so scrolling back is never yanked away.
  const logRef = useRef<HTMLDivElement>(null)
  const stickToBottom = useRef(true)
  useEffect(() => {
    const el = logRef.current
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight
  }, [logs.length])

  const [copied, setCopied] = useState<string | null>(null)
  const copy = async (text: string, key: string): Promise<void> => {
    if (await copyText(text)) {
      setCopied(key)
      setTimeout(() => setCopied((k) => (k === key ? null : k)), 1200)
    }
  }

  return (
    <>
      {/* `nowheel` keeps the wheel from zooming the canvas; `nodrag` keeps text selection from moving the node. */}
      <div
        ref={logRef}
        onScroll={(e) => {
          const el = e.currentTarget
          stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 24
        }}
        className={`nowheel nodrag h-full cursor-text select-text overflow-auto px-2 pb-2 font-mono text-[10px] leading-snug text-zinc-300 ${
          padTop ? 'pt-8' : 'pt-2'
        }`}
      >
        {logs.length === 0
          ? empty
          : logs.slice(-200).map((line, i) => (
              <div
                key={i}
                onDoubleClick={() => void copy(line, `line-${i}`)}
                title="Double-click to copy this line"
                className={`whitespace-pre rounded-sm px-1 -mx-1 hover:bg-white/5 ${
                  copied === `line-${i}` ? 'bg-emerald-500/25' : ''
                }`}
              >
                {line}
              </div>
            ))}
      </div>
      {logs.length > 0 && (
        <button
          onClick={() => void copy(logs.join('\n'), 'all')}
          title="Copy the whole log"
          className="nodrag absolute right-1.5 top-1.5 z-10 flex items-center gap-1 rounded border border-border bg-black/70 px-1.5 py-0.5 text-[10px] text-zinc-300 backdrop-blur hover:border-zinc-500 hover:text-white"
        >
          <CopyIcon className="h-3 w-3" />
          {copied === 'all' ? 'Copied' : `Copy ${logs.length}`}
        </button>
      )}
    </>
  )
}
