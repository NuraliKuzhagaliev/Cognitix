import type { Box } from "../types";

/** IoU at or above which a drawn box counts as covering a validated box (the usual detection threshold). */
export const MATCH_IOU = 0.5;

export function iou(a: Box, b: Box): number {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const inter = ix * iy;
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
  return union > 0 ? inter / union : 0;
}

export interface FrameScore {
  ious: number[];
  missed: number;
  extra: number;
}

/** Greedy one-to-one matching: take the highest-IoU pair first, never reuse a box. Class is ignored. */
export function scoreFrame(drawn: Box[], truth: Box[]): FrameScore {
  const pairs: { d: number; g: number; v: number }[] = [];
  drawn.forEach((d, di) =>
    truth.forEach((g, gi) => {
      const v = iou(d, g);
      if (v >= MATCH_IOU) pairs.push({ d: di, g: gi, v });
    }),
  );
  pairs.sort((x, y) => y.v - x.v);
  const usedD = new Set<number>();
  const usedG = new Set<number>();
  const ious: number[] = [];
  for (const p of pairs) {
    if (usedD.has(p.d) || usedG.has(p.g)) continue;
    usedD.add(p.d);
    usedG.add(p.g);
    ious.push(p.v);
  }
  return { ious, missed: truth.length - usedG.size, extra: drawn.length - usedD.size };
}

/** Evenly spaced pick so the sample covers the whole clip rather than its first seconds. */
export function spreadPick<T>(items: T[], n: number): T[] {
  if (items.length <= n) return items;
  const out: T[] = [];
  for (let i = 0; i < n; i++) out.push(items[Math.floor((i * items.length) / n)]);
  return out;
}
