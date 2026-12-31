/** Mirrors Core's `models/kron.factorize`, so the Adjust panel shows the blocks a factor trains. */

export type LokrSplit = { small: number; large: number }

/** `small * large === dimension`, small within `factor` (-1 lifts the bound), nearest sqrt otherwise. */
export function factorize(dimension: number, factor: number): LokrSplit {
  if (factor > 0 && dimension % factor === 0 && factor * factor <= dimension) {
    return { small: factor, large: dimension / factor }
  }
  const bound = factor <= 0 ? dimension : factor
  let best: LokrSplit = { small: 1, large: dimension }
  for (let small = 1; small * small <= dimension; small++) {
    if (dimension % small === 0 && small <= bound) best = { small, large: dimension / small }
  }
  return best
}

export type LokrLayer = {
  w1: [number, number]
  w2: [number, number]
  /** Trainable weights in this layer's adapter. */
  weights: number
  /** The LoRA rank with the same weight count on this layer, for comparison. */
  loraRank: number
}

/** What one `out x in` Linear trains at this factor, with `rank` 0 meaning a full-matrix `w2`. */
export function lokrLayer(out: number, inp: number, factor: number, rank: number): LokrLayer {
  const o = factorize(out, factor)
  const i = factorize(inp, factor)
  // Core drops to full matrix when the rank would not save anything; mirrored here.
  const lowRank = rank > 0 && rank < Math.floor(Math.max(o.large, i.large) / 2)
  const w2 = lowRank ? rank * (o.large + i.large) : o.large * i.large
  const weights = o.small * i.small + w2
  return {
    w1: [o.small, i.small],
    w2: [o.large, i.large],
    weights,
    loraRank: Math.round(weights / (out + inp)),
  }
}
