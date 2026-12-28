import { describe, expect, it } from "vitest";
import {
  errorColorRgb,
  getMonthSnapshot,
  residualHistogram,
  summarizeTrips,
} from "./diagnostics";
import type { DriftFile, TripRow } from "./data";

describe("diagnostics", () => {
  it("computes MAE, bias, p90 error, and buckets from trips", () => {
    const rows: TripRow[] = [
      { pu: 1, do: 2, minute: 10, minutes: 10, pred_minutes: 11 }, // +1
      { pu: 1, do: 3, minute: 20, minutes: 20, pred_minutes: 18 }, // -2
      { pu: 2, do: 3, minute: 30, minutes: 15, pred_minutes: 21 }, // +6
    ];
    const s = summarizeTrips(rows);
    expect(s.count).toBe(3);
    expect(s.mae).toBeCloseTo(3.0, 6);
    expect(s.bias).toBeCloseTo(5 / 3, 6);
    expect(s.within2MinPct).toBeCloseTo((2 / 3) * 100, 4);
    expect(s.over5MinPct).toBeCloseTo((1 / 3) * 100, 4);

    const hist = residualHistogram(rows);
    expect(hist.reduce((acc, b) => acc + b.count, 0)).toBe(3);
  });

  it("maps absolute errors into distinct RGB tiers", () => {
    expect(errorColorRgb(1.2)).toEqual([52, 211, 153]);
    expect(errorColorRgb(3.5)).toEqual([251, 191, 36]);
    expect(errorColorRgb(7.8)).toEqual([248, 113, 113]);
  });

  it("extracts per-month policy MAE, retrains, and drift signals", () => {
    const drift: DriftFile = {
      months: ["2020-03", "2020-04"],
      mae: { "2020-03": 3.5, "2020-04": 4.2 },
      signals: {
        drift_share: { "2020-03": 0.1, "2020-04": 0.5 },
        pred_wasserstein: { "2020-03": 0.4, "2020-04": 1.1 },
        volume_ratio: { "2020-03": 0.6, "2020-04": 0.03 },
      },
      degraded: { "2020-03": false, "2020-04": true },
      thresholds: { drift_share: 0.08, pred_wasserstein: 0.63, volume_ratio: 1.0 },
      alarms: {
        "2020-03": { drift_share: true, pred_wasserstein: false, volume_ratio: false, any: true },
        "2020-04": { drift_share: true, pred_wasserstein: true, volume_ratio: false, any: true },
      },
      static_coverage: { "2020-03": 0.78, "2020-04": 0.52 },
      val_mae: 3.4,
      degraded_cut: 3.74,
      policies: {
        static: { monthly_mae: { "2020-03": 3.5, "2020-04": 4.2 }, retrain_months: [] },
        drift_v2: { monthly_mae: { "2020-03": 3.4, "2020-04": 3.3 }, retrain_months: ["2020-04"] },
      },
    };
    const snap = getMonthSnapshot(drift, 1);
    expect(snap).not.toBeNull();
    expect(snap?.month).toBe("2020-04");
    expect(snap?.degraded).toBe(true);
    expect(snap?.staticCoverage).toBeCloseTo(0.52, 5);
    expect(snap?.policies.find((p) => p.name === "drift_v2")?.retrained).toBe(true);
    expect(snap?.signals.find((s) => s.key === "drift_share")?.alarm).toBe(true);
  });
});
