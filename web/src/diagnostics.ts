import type { DriftFile, TripRow } from "./data";

export interface ErrorSummary {
  count: number;
  mae: number;
  bias: number;
  p90AbsError: number;
  meanActual: number;
  within2MinPct: number;
  over5MinPct: number;
}

export interface HistogramBin {
  label: string;
  min: number;
  max: number;
  count: number;
}

export function summarizeTrips(rows: readonly TripRow[]): ErrorSummary {
  const n = rows.length;
  if (n === 0) {
    return {
      count: 0,
      mae: 0,
      bias: 0,
      p90AbsError: 0,
      meanActual: 0,
      within2MinPct: 0,
      over5MinPct: 0,
    };
  }
  const absErrors: number[] = [];
  let sumAbs = 0;
  let sumSigned = 0;
  let sumActual = 0;
  let within2 = 0;
  let over5 = 0;

  for (const r of rows) {
    const signed = r.pred_minutes - r.minutes;
    const abs = Math.abs(signed);
    absErrors.push(abs);
    sumAbs += abs;
    sumSigned += signed;
    sumActual += r.minutes;
    if (abs <= 2) within2 += 1;
    if (abs >= 5) over5 += 1;
  }

  absErrors.sort((a, b) => a - b);
  const p90Idx = Math.min(n - 1, Math.floor(0.9 * (n - 1)));

  return {
    count: n,
    mae: sumAbs / n,
    bias: sumSigned / n,
    p90AbsError: absErrors[p90Idx],
    meanActual: sumActual / n,
    within2MinPct: (within2 / n) * 100,
    over5MinPct: (over5 / n) * 100,
  };
}

const BIN_EDGES = [-10, -6, -3, -1, 1, 3, 6, 10];

export function residualHistogram(rows: readonly TripRow[]): HistogramBin[] {
  const bins: HistogramBin[] = [
    { label: "< -10", min: -Infinity, max: -10, count: 0 },
  ];
  for (let i = 0; i < BIN_EDGES.length - 1; i++) {
    bins.push({
      label: `${BIN_EDGES[i]}..${BIN_EDGES[i + 1]}`,
      min: BIN_EDGES[i],
      max: BIN_EDGES[i + 1],
      count: 0,
    });
  }
  bins.push({ label: "> +10", min: 10, max: Infinity, count: 0 });

  for (const r of rows) {
    const err = r.pred_minutes - r.minutes;
    let placed = false;
    for (let i = 0; i < bins.length; i++) {
      if (err < bins[i].max) {
        bins[i].count += 1;
        placed = true;
        break;
      }
    }
    if (!placed) bins[bins.length - 1].count += 1;
  }
  return bins;
}

export function renderHistogramSvg(bins: readonly HistogramBin[]): string {
  const w = 312;
  const h = 76;
  const padL = 6;
  const padR = 6;
  const padT = 8;
  const padB = 18;
  const maxCount = Math.max(1, ...bins.map((b) => b.count));
  const innerW = w - padL - padR;
  const innerH = h - padT - padB;
  const gap = 3;
  const barW = (innerW - gap * (bins.length - 1)) / bins.length;

  const bars = bins
    .map((b, i) => {
      const x = padL + i * (barW + gap);
      const bh = Math.max(b.count > 0 ? 2 : 0, (b.count / maxCount) * innerH);
      const y = padT + (innerH - bh);
      const isCenter = b.min === -1 && b.max === 1;
      const isTail = b.max <= -6 || b.min >= 6;
      const fill = isCenter
        ? "var(--status-ok-fg)"
        : isTail
          ? "var(--status-danger-fg)"
          : "var(--accent)";
      const title = `${b.label} min: ${b.count} trips`;
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${bh.toFixed(1)}" rx="2" fill="${fill}" opacity="${isCenter ? "0.95" : "0.75"}"><title>${title}</title></rect>`;
    })
    .join("");

  const zeroX = padL + innerW / 2;
  const labels = [
    `<text x="${padL}" y="${h - 4}" text-anchor="start" font-size="9" fill="var(--text-muted)">-10m (under)</text>`,
    `<text x="${zeroX.toFixed(1)}" y="${h - 4}" text-anchor="middle" font-size="9" fill="var(--text-muted)">0m</text>`,
    `<text x="${w - padR}" y="${h - 4}" text-anchor="end" font-size="9" fill="var(--text-muted)">+10m (over)</text>`,
  ].join("");

  return `<svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Prediction residual distribution in minutes">${bars}<line x1="${zeroX.toFixed(1)}" y1="${padT - 2}" x2="${zeroX.toFixed(1)}" y2="${padT + innerH}" stroke="var(--control-border)" stroke-width="1" stroke-dasharray="2 2"/>${labels}</svg>`;
}

export function errorColorRgb(absErrorMin: number): [number, number, number] {
  if (absErrorMin <= 2.0) return [52, 211, 153]; // <= 2 min: emerald
  if (absErrorMin <= 5.0) return [251, 191, 36]; // 2..5 min: amber
  return [248, 113, 113]; // > 5 min: coral red
}

export interface MonthSnapshot {
  month: string;
  degraded: boolean;
  staticCoverage: number | null;
  policies: {
    name: string;
    mae: number | null;
    retrained: boolean;
  }[];
  signals: {
    key: string;
    label: string;
    value: number | null;
    threshold: number | null;
    alarm: boolean;
  }[];
}

const POLICY_NAMES = ["static", "monthly", "drift", "drift_v2"] as const;

export function getMonthSnapshot(
  drift: DriftFile,
  monthIndex: number,
): MonthSnapshot | null {
  const month = drift.months[monthIndex];
  if (!month) return null;

  const policies = POLICY_NAMES.filter((p) => p in (drift.policies ?? {})).map(
    (name) => {
      const pol = drift.policies[name];
      const mae = pol.monthly_mae[month];
      return {
        name,
        mae: Number.isFinite(mae) ? mae : null,
        retrained: (pol.retrain_months ?? []).includes(month),
      };
    },
  );

  const signalDefs: [string, string][] = [
    ["drift_share", "Feature drift share"],
    ["pred_wasserstein", "Prediction Wasserstein"],
    ["volume_ratio", "Trip volume ratio"],
  ];

  const signals = signalDefs.map(([key, label]) => {
    const raw = drift.signals?.[key]?.[month];
    const thr = drift.thresholds?.[key];
    const alarm = Boolean(drift.alarms?.[month]?.[key]);
    return {
      key,
      label,
      value: Number.isFinite(raw) ? raw : null,
      threshold: Number.isFinite(thr) ? thr : null,
      alarm,
    };
  });

  const cov = drift.static_coverage?.[month];
  return {
    month,
    degraded: Boolean(drift.degraded?.[month]),
    staticCoverage: Number.isFinite(cov) ? cov : null,
    policies,
    signals,
  };
}
