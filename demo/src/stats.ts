import type { Mode } from "./data";

/** Rank-based AUROC (Mann-Whitney U), ties count one half. Same value as sklearn's roc_auc_score. */
export function auroc(p: number[], y: number[]): number {
  const n = p.length;
  const n1 = y.reduce((a, b) => a + b, 0);
  const n0 = n - n1;
  if (n1 === 0 || n0 === 0) return NaN;
  const order = p.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0]);
  const ranks = new Array<number>(n);
  for (let i = 0; i < n; ) {
    let j = i;
    while (j + 1 < n && order[j + 1][0] === order[i][0]) j++;
    const r = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[order[k][1]] = r;
    i = j + 1;
  }
  let s = 0;
  for (let i = 0; i < n; i++) if (y[i] === 1) s += ranks[i];
  return (s - (n1 * (n1 + 1)) / 2) / (n1 * n0);
}

/** Share of values in each of `bins` equal-width bins on [0, 1]. */
export function histogram(values: number[], bins = 20): number[] {
  const out = new Array<number>(bins).fill(0);
  for (const v of values) out[Math.min(bins - 1, Math.max(0, Math.floor(v * bins)))] += 1;
  return values.length ? out.map((c) => c / values.length) : out;
}

export interface CascadeResult {
  stop: number; // 0-based index of the rung that accepts
  right: boolean;
  cost: number;
}

/**
 * The paper's cost rules. The cascade accepts the first rung whose score is at least tau; the last rung always
 * accepts and is never scored. Router cost is paid for every rung that is scored.
 * query-only: cost of the accepted model + router cost of each scored rung.
 * query+answer: cost of every model run up to the accepted one + router cost of each scored rung.
 */
export function runCascade(p: number[], rc: number[], correct: number[], cost: number[], tau: number, mode: Mode): CascadeResult {
  const K = p.length;
  let stop = K - 1;
  for (let k = 0; k < K - 1; k++) {
    if (p[k] >= tau) {
      stop = k;
      break;
    }
  }
  const lastScored = Math.min(stop, K - 2);
  let routerCost = 0;
  for (let k = 0; k <= lastScored; k++) routerCost += rc[k];
  const modelCost = mode === "qo" ? cost[stop] : cost.slice(0, stop + 1).reduce((a, b) => a + b, 0);
  return { stop, right: correct[stop] === 1, cost: modelCost + routerCost };
}

export function formatUsd(x: number): string {
  if (x === 0) return "$0";
  if (x >= 0.01) return `$${x.toFixed(3)}`;
  return `$${x.toPrecision(2)}`;
}
