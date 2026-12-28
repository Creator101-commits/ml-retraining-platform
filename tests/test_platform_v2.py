"""Comprehensive v2 tests: schema guard, calibrated drift, ACI, full-feature HPO, replay & TCO."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nyc_eta import config, models
from nyc_eta.features import BOROUGH_CATEGORIES, ZONE_ID_CATEGORIES
from nyc_eta.monitoring import (
    ADWINResidualDetector,
    DriftReferenceState,
    PageHinkleyDetector,
    compute_daily_mae_series,
    compute_policy_tco,
    two_sided_log_volume_shock,
)
from nyc_eta.platform_v2_bench import run_v2_platform_stage
from nyc_eta.policies import PolicyResult
from nyc_eta.streaming import (
    HistoricalStreamReplayer,
    ReplayConfig,
    ZoneCongestionAggregator,
    validate_request_batch,
)
from nyc_eta.training import (
    AdaptiveConformalPredictor,
    GateThresholds,
    evaluate_champion_vs_challenger,
    run_hpo_sweep,
)


def _make_synthetic_month(
    rng: np.random.Generator,
    n: int,
    start: str,
    *,
    dur_shift: float = 0.0,
    slope: float = 1.8,
) -> pd.DataFrame:
    pu = rng.integers(1, 25, size=n)
    do = rng.integers(1, 25, size=n)
    hav = rng.uniform(0.5, 12.0, size=n)
    road = hav * 1.25
    # Spread trips across 28 days so daily MAE aggregation exercises calendar days.
    day_offsets = rng.integers(0, 28, size=n)
    min_offsets = rng.integers(0, 1440, size=n)
    base = pd.Timestamp(start)
    pickups = base + pd.to_timedelta(day_offsets * 1440 + min_offsets, unit="min")
    zone_effect = (pu % 5) * 0.6 - (do % 4) * 0.4
    mins = np.clip(
        4.0 + slope * road + zone_effect + dur_shift + rng.normal(0.0, 1.4, size=n),
        1.5,
        120.0,
    )
    boroughs = ["Manhattan", "Brooklyn", "Queens"]
    pu_b = [boroughs[int(z) % 3] for z in pu]
    do_b = [boroughs[int(z) % 3] for z in do]
    return pd.DataFrame(
        {
            "pickup": pd.to_datetime(pickups),
            "pu_zone": pd.Categorical(pu, categories=ZONE_ID_CATEGORIES),
            "do_zone": pd.Categorical(do, categories=ZONE_ID_CATEGORIES),
            "pu_borough": pd.Categorical(pu_b, categories=BOROUGH_CATEGORIES),
            "do_borough": pd.Categorical(do_b, categories=BOROUGH_CATEGORIES),
            "same_zone": (pu == do).astype(int),
            "pu_airport": np.zeros(n, dtype=int),
            "do_airport": np.zeros(n, dtype=int),
            "haversine_km": hav,
            "road_km": road,
            "pickup_hour": [p.hour for p in pickups],
            "pickup_dow": [p.day_of_week for p in pickups],
            "is_holiday": np.zeros(n, dtype=int),
            "minutes": mins,
        }
    )


def test_booking_schema_quarantines_post_trip_leakage_and_aggregates_congestion() -> None:
    t0 = datetime(2020, 4, 1, 8, 30, tzinfo=UTC)
    msgs = [
        {"trip_id": "ok-1", "pickup_zone": 132, "dropoff_zone": 236, "pickup_datetime": t0},
        {
            "trip_id": "leak-1",
            "pickup_zone": 132,
            "dropoff_zone": 236,
            "pickup_datetime": t0,
            "fare_amount": 52.0,
        },
        {
            "trip_id": "leak-2",
            "pickup_zone": 132,
            "dropoff_zone": 236,
            "pickup_datetime": t0,
            "tpep_dropoff_datetime": t0 + timedelta(minutes=25),
        },
    ]
    valid, quarantined = validate_request_batch(msgs)
    assert len(valid) == 1
    assert len(quarantined) == 2

    agg = ZoneCongestionAggregator()
    for i in range(5):
        agg.record_pickup(132, t0 + timedelta(minutes=i * 2))
    agg.record_completed_eta(132, t0 + timedelta(minutes=10), 22.5)
    snap = agg.snapshot_features(132, t0 + timedelta(minutes=12))
    assert snap["zone_pickups_15m"] == 5.0
    assert snap["zone_mean_eta_1h"] == pytest.approx(22.5)


def test_calibrated_drift_no_false_alarms_on_calm_heavy_tailed_stream_but_catches_shift() -> None:
    # 1. Two-sided volume catches BOTH 97% COVID collapse and 2x surge.
    assert two_sided_log_volume_shock(300, 10_000.0) > 3.0
    assert two_sided_log_volume_shock(20_000, 10_000.0) > 0.65

    rng = np.random.default_rng(7)
    # 2. Heavy-tailed stationary trip residuals aggregated by day must NOT false-alarm!
    n_days = 30
    trips_per_day = 150
    base = pd.Timestamp("2019-07-01")
    offsets = np.repeat(np.arange(n_days), trips_per_day) * 1440
    offsets += rng.integers(0, 1440, len(offsets))
    ts_calm = base + pd.to_timedelta(offsets, unit="min")
    # Log-normal heavy-tailed single-trip absolute residuals (mean ~3.5 min, occasional 35m tail).
    calm_ae = rng.lognormal(mean=0.95, sigma=0.75, size=n_days * trips_per_day)
    val_ae = rng.lognormal(mean=0.95, sigma=0.75, size=n_days * trips_per_day)

    ref_x = rng.normal(0.0, 1.0, size=(1000, 3))
    ref_p = rng.normal(15.0, 2.0, size=1000)
    state = DriftReferenceState.from_validation(
        ref_preds=ref_p,
        ref_abs_residuals=val_ae,
        ref_timestamps=ts_calm,
        ref_monthly_volume=10_000.0,
        ref_feature_matrix=ref_x,
    )
    ph = PageHinkleyDetector(delta=0.75, threshold=6.0, min_obs=5, reference_mean=0.0)
    adwin = ADWINResidualDetector(max_window=60, delta=0.005, min_split=7, min_abs_diff=0.50)

    daily_calm = compute_daily_mae_series(calm_ae, ts_calm)
    z_calm = state.standardize_daily_maes(daily_calm)
    assert not any(ph.update(float(z)) for z in z_calm)
    assert not any(adwin.update(float(v)) for v in daily_calm)

    # 3. Genuine +2.5 minute regime shift fires Page-Hinkley and ADWIN cleanly!
    shifted_ae = calm_ae + 2.5
    daily_shift = compute_daily_mae_series(shifted_ae, ts_calm)
    z_shift = state.standardize_daily_maes(daily_shift)
    assert any(ph.update(float(z)) for z in z_shift)
    assert any(adwin.update(float(v)) for v in daily_shift)

    # 4. Reference reset increments n_resets ONLY when explicitly called after promotion.
    assert state.n_resets == 0
    shock_x = rng.normal(1.2, 1.0, size=(500, 3))
    shock_p = rng.normal(11.0, 1.5, size=500)
    ev1 = state.evaluate_window(shock_p, cur_volume=300, cur_features=shock_x)
    assert ev1["vol_alarm"] is True and ev1["retrain_triggered"] is True
    assert state.n_resets == 0  # Still anchored until promotion!

    state.reset_reference(
        shock_p, 300.0, shock_x, new_abs_residuals=shifted_ae, new_timestamps=ts_calm
    )
    assert state.n_resets == 1
    ev2 = state.evaluate_window(
        rng.normal(11.0, 1.5, size=500),
        cur_volume=310,
        cur_features=rng.normal(1.2, 1.0, size=(500, 3)),
    )
    assert ev2["vol_alarm"] is False and ev2["retrain_triggered"] is False


def test_adaptive_conformal_recovers_coverage_and_tracks_width() -> None:
    rng = np.random.default_rng(42)
    cal_res = np.abs(rng.normal(0.0, 0.12, size=400))
    aci = AdaptiveConformalPredictor(cal_res, alpha_target=0.20, gamma=0.04, window_size=250)
    covered_flags: list[bool] = []
    widths: list[float] = []
    for _ in range(400):
        pred = 15.0
        actual = float(np.expm1(np.log1p(pred) + rng.normal(0.0, 0.38)))
        lo, hi, cov = aci.predict_and_update(pred, actual)
        covered_flags.append(cov)
        widths.append(hi - lo)
    late_cov = float(np.mean(covered_flags[150:]))
    assert 0.72 <= late_cov <= 0.88
    assert float(np.mean(widths[150:])) > float(np.mean(widths[:20]))

    aci.reset_residuals(cal_res, reset_alpha=True)
    assert aci.alpha_t == pytest.approx(0.20)


def test_hpo_preserves_categoricals_measures_latency_and_enforces_gate() -> None:
    rng = np.random.default_rng(11)
    tr = _make_synthetic_month(rng, 450, "2019-01-01")
    va = _make_synthetic_month(rng, 180, "2019-05-01")
    X_tr = tr[config.FEATURE_COLUMNS]
    X_va = va[config.FEATURE_COLUMNS]

    sweep = run_hpo_sweep(
        X_tr,
        tr["minutes"].to_numpy(dtype=np.float64),
        X_va,
        va["minutes"].to_numpy(dtype=np.float64),
        n_trials=3,
        seed=0,
        n_jobs=1,
    )
    assert set(sweep["categorical_features"]) == set(config.CATEGORICAL_FEATURES)
    assert sweep["best_val_mae"] < 3.0
    assert sweep["val_coverage_80"] >= 0.72
    assert sweep["val_mean_interval_width_80"] > 0.0
    assert sweep["val_p99_inference_ms"] > 0.0

    good = evaluate_champion_vs_challenger(
        champion_mae=3.50,
        challenger_mae=3.20,
        champion_rmse=5.0,
        challenger_rmse=4.8,
        champion_p90_error=7.0,
        challenger_p90_error=6.7,
        challenger_coverage_80=0.81,
        challenger_p99_ms=12.0,
    )
    bad_rmse = evaluate_champion_vs_challenger(
        champion_mae=3.50,
        challenger_mae=3.45,
        champion_rmse=5.0,
        challenger_rmse=5.9,
        challenger_coverage_80=0.81,
        challenger_p99_ms=12.0,
    )
    bad_lat = evaluate_champion_vs_challenger(
        champion_mae=3.50,
        challenger_mae=3.20,
        challenger_coverage_80=0.81,
        challenger_p99_ms=85.0,
    )
    assert good.promote is True
    assert bad_rmse.promote is False
    assert bad_lat.promote is False

    tco_static = compute_policy_tco("static", [3.90] * 30, n_retrains=0)
    tco_v2 = compute_policy_tco("drift_v2", [3.28] * 30, n_retrains=4, retrain_wall_seconds=42.5)
    assert tco_v2.total_cost_usd < tco_static.total_cost_usd
    assert tco_v2.retrain_wall_seconds == pytest.approx(42.5)


def test_historical_stream_replayer_promotes_challenger_and_resets_ref_only_on_promotion() -> None:
    rng = np.random.default_rng(99)
    tr = _make_synthetic_month(rng, 700, "2019-01-01", dur_shift=0.0)
    va = _make_synthetic_month(rng, 400, "2019-05-01", dur_shift=0.0)
    m_calm = _make_synthetic_month(rng, 500, "2019-07-01", dur_shift=0.0)
    m_shock1 = _make_synthetic_month(rng, 600, "2020-04-01", dur_shift=7.0, slope=2.4)
    m_shock2 = _make_synthetic_month(rng, 500, "2020-05-01", dur_shift=7.0, slope=2.4)

    cfg = models.LGBMConfig(num_leaves=15, min_data_in_leaf=10)
    initial_champ = models.train_lgbm(tr, va, cfg, seed=0)

    clean_counts = {
        "2019-07": {"dropoff_after_pickup": 6_600_000},
        "2020-04": {"dropoff_after_pickup": 240_000},
        "2020-05": {"dropoff_after_pickup": 260_000},
    }
    replayer = HistoricalStreamReplayer(
        replay_config=ReplayConfig(
            retrain_window=2,
            aci_sample_cap=400,
            gate_thresholds=GateThresholds(
                min_mae_improvement=0.05,
                min_coverage_80=0.70,
                max_p99_latency_ms=5000.0,
            ),
        )
    )
    res = replayer.run(
        initial_champion=initial_champ,
        val_df=va,
        labeled_pool={"2019-01": tr, "2019-05": va},
        deploy_frames={"2019-07": m_calm, "2020-04": m_shock1, "2020-05": m_shock2},
        deploy_months=["2019-07", "2020-04", "2020-05"],
        clean_counts=clean_counts,
        ref_monthly_volume=6_800_000.0,
        val_monthly_volumes=[6_700_000],
    )

    # Calm month should NOT trigger a false alarm.
    assert res.monthly["2019-07"]["retrain_triggered"] is False
    assert res.monthly["2019-07"]["challenger_trained"] is False

    # April 2020 shock triggers volume + concept alarm, trains challenger, promotes it.
    assert res.monthly["2020-04"]["vol_alarm"] is True
    assert res.monthly["2020-04"]["retrain_triggered"] is True
    assert res.monthly["2020-04"]["challenger_trained"] is True
    assert res.monthly["2020-04"]["challenger_promoted"] is True

    # Reference was reset upon promotion -> May 2020 volume ~260k vs 240k is NOT a volume shock!
    assert res.monthly["2020-05"]["vol_alarm"] is False
    assert res.monthly["2020-05"]["active_champion_version"] == "champion-1@2020-04"
    for row in res.monthly.values():
        if row["ph_fired"]:
            assert row["ph_max_stat"] > 0
        assert 0 <= row["matched_static_coverage_80"] <= 1
        assert row["matched_static_mean_width_80"] > 0
    assert res.summary["n_reference_resets"] == res.summary["n_promotions"]

    # Promoted champion must dramatically beat the stale pre-shock champion on May 2020!
    stale_preds = models.predict_minutes(initial_champ, m_shock2)
    stale_may_mae = float(np.mean(np.abs(m_shock2["minutes"].to_numpy() - stale_preds)))
    assert res.monthly["2020-05"]["mae"] < stale_may_mae - 1.5

    # ACI tracks BOTH coverage and finite positive width.
    assert res.summary["mean_aci_width_80"] > 0.0
    assert 0.65 <= res.summary["mean_aci_coverage_80"] <= 0.95


def test_run_v2_platform_stage_end_to_end(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    train_df = _make_synthetic_month(rng, 500, "2019-01-01", dur_shift=0.0)
    val_df = _make_synthetic_month(rng, 300, "2019-05-01", dur_shift=0.0)
    d_ok = _make_synthetic_month(rng, 300, "2019-10-01", dur_shift=0.0)
    d_covid = _make_synthetic_month(rng, 400, "2020-04-01", dur_shift=6.5)

    cfg = models.LGBMConfig(num_leaves=15, min_data_in_leaf=10)
    best = models.train_lgbm(train_df, val_df, cfg)
    val_pred = models.predict_minutes(best, val_df)
    feats = {"2019-10": d_ok, "2020-04": d_covid}
    clean_counts = {
        "2019-10": {"dropoff_after_pickup": 6_500_000},
        "2020-04": {"dropoff_after_pickup": 230_000},
    }
    monthly_records = {
        "2019-10": {"coverage": 0.80, "mae": 2.0},
        "2020-04": {"coverage": 0.52, "mae": 5.3},
    }
    pol_results = {
        "static": PolicyResult(
            name="static",
            monthly_mae={"2019-10": 2.0, "2020-04": 5.3},
            monthly_ae={},
            retrain_months=[],
        ),
        "monthly": PolicyResult(
            name="monthly",
            monthly_mae={"2019-10": 1.9, "2020-04": 3.2},
            monthly_ae={},
            retrain_months=["2019-10", "2020-04"],
        ),
    }

    res = run_v2_platform_stage(
        train_df=train_df,
        val_df=val_df,
        val_pred_min=val_pred,
        ref_monthly_mean=6_800_000.0,
        feats=feats,
        deploy_months=["2019-10", "2020-04"],
        best=best,
        clean_counts=clean_counts,
        monthly_records=monthly_records,
        pol_results=pol_results,
        out_dir=tmp_path,
        labeled_pool={"2019-01": train_df, "2019-05": val_df},
        val_monthly_volumes=[6_700_000],
        smoke=True,
    )
    assert res["schema_guard"]["quarantined_total"] == 20
    assert res["drift_v2"]["april_2020_vol_alarm"] is True
    assert res["drift_v2"]["april_2020_log_vol_shock"] > 3.0
    assert res["drift_v2"]["n_challengers_trained"] >= 1
    assert res["aci_conformal"]["mean_aci_width_80"] > 0.0
    assert set(res["hpo_and_gate"]["categorical_features"]) == set(config.CATEGORICAL_FEATURES)
    assert "drift_v2" in res["tco_ledger"]
    assert "feast_parity" not in res
    assert "canary_and_chaos" not in res

    saved = json.loads((tmp_path / "v2_platform_metrics.json").read_text())
    assert saved["protocol"] == "ml-retraining-platform-v2"
