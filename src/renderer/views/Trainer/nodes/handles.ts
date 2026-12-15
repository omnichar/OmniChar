/** Port ids for the training nodes. `dataset` flows Load Dataset → Caption → Train LoRA, whose two
 * outputs are the adapter and its step/loss series. One colour per port kind, as everywhere else. */
export const DATASET_HANDLE = 'dataset'
/** The step/loss series the curve plots; named `run` in graphs made before it had its own kind. */
export const METRICS_HANDLE = 'metrics'
/** The trained adapter, so Attach Adapter can file it as a character's payload. */
export const LORA_HANDLE = 'lora'
/** A full fine-tune's model, which Extract LoRA distils. */
export const MODEL_HANDLE = 'model'

/** Walk a node's incoming `dataset` edge to the dataset it was wired to, if any. */
export function wiredDatasetId(
  itemId: string,
  connectors: { fromItemId: string; toItemId: string }[],
  items: { id: string; data: { datasetId?: string | null } }[],
): string | null {
  const seen = new Set<string>()
  let current = itemId
  // Follow the chain upstream (Trainer ← Caption ← Load Dataset) until a node names a dataset.
  while (!seen.has(current)) {
    seen.add(current)
    const incoming = connectors.find((c) => c.toItemId === current)
    if (!incoming) return null
    const source = items.find((i) => i.id === incoming.fromItemId)
    if (!source) return null
    if (source.data.datasetId) return source.data.datasetId
    current = source.id
  }
  return null
}

/** The run bound to the node feeding this one (Trainer to Graph, Fine-tune to Extract LoRA). */
export function wiredRunId(
  itemId: string,
  connectors: { fromItemId: string; toItemId: string }[],
  items: { id: string; data: { runId?: string | null } }[],
): string | null {
  const incoming = connectors.find((c) => c.toItemId === itemId)
  if (!incoming) return null
  return items.find((i) => i.id === incoming.fromItemId)?.data.runId ?? null
}
