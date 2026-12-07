"""Comprehensive v2 tests for streaming, Feast parity, drift v2, ACI, HPO, canary rollback & TCO."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nyc_eta.feature_store import (
    UnifiedFeatureStore,
    verify_training_serving_parity,
)
from nyc_eta.monitoring import (
    ADWINResidualDetector,
    DriftReferenceState,
    PageHinkleyDetector,
    compute_policy_tco,
    two_sided_log_volume_shock,
)
from nyc_eta.serving import (
    CanaryController,
    CanaryMetricsSnapshot,
    PlatformMetricsExporter,
    route_traffic,
)
from nyc_eta.streaming import (
    TOPIC_DLQ,
    TOPIC_RAW,
    InMemoryKafkaBus,
    ZoneCongestionAggregator,
    ingest_raw_trip_batch,
)
from nyc_eta.training import (
    AdaptiveConformalPredictor,
    evaluate_champion_vs_challenger,
    run_hpo_sweep,
)


def test_streaming_schema_rejects_post_trip_leakage_to_dlq() -> None:
    bus = InMemoryKafkaBus()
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
    valid, dlq = ingest_raw_trip_batch(msgs, bus)
    assert len(valid) == 1 and dlq == 2
    assert bus.topic_depth(TOPIC_RAW) == 1
    assert bus.topic_depth(TOPIC_DLQ) == 2

    agg = ZoneCongestionAggregator()
    for i in range(5):
        agg.record_pickup(132, t0 + timedelta(minutes=i * 2))
    agg.record_completed_eta(132, t0 + timedelta(minutes=10), 22.5)
    snap = agg.snapshot_features(132, t0 + timedelta(minutes=12))
    assert snap["zone_pickups_15m"] == 5.0
    assert snap["zone_mean_eta_1h"] == pytest.approx(22.5)


def test_feast_offline_online_point_in_time_parity() -> None:
    store = UnifiedFeatureStore(use_fakeredis=True)
    t_past = pd.Timestamp("2020-03-01T10:00:00Z")
    t_now = pd.Timestamp("2020-03-01T11:00:00Z")
    t_future = pd.Timestamp("2020-03-01T12:00:00Z")
    offline = pd.DataFrame(
        [
            {
                "pickup_zone": 100, "event_timestamp": t_past,
                "zone_pickups_15m": 12.0, "zone_pickups_1h": 45.0,
                "zone_pickups_24h": 500.0, "zone_mean_eta_1h": 14.2,
            },
            # Future row MUST NOT leak into t_now lookup!
            {
                "pickup_zone": 100, "event_timestamp": t_future,
                "zone_pickups_15m": 999.0, "zone_pickups_1h": 999.0,
                "zone_pickups_24h": 999.0, "zone_mean_eta_1h": 99.9,
            },
            {
                "pickup_zone": 132, "event_timestamp": t_past,
                "zone_pickups_15m": 30.0, "zone_pickups_1h": 110.0,
                "zone_pickups_24h": 1400.0, "zone_mean_eta_1h": 31.5,
            },
        ]
    )
    store.ingest_offline_features(offline)
    ent = pd.DataFrame({"pickup_zone": [100, 132], "event_timestamp": [t_now, t_now]})
    hist = store.get_historical_features(ent)
    # Zero future leakage: zone 100 at t_now sees t_past (12.0), never t_future (999.0).
    assert hist.loc[0, "zone_pickups_15m"] == pytest.approx(12.0)

    parity = verify_training_serving_parity(store, ent, as_of=t_now, atol=1e-6)
    assert parity["parity_ok"] is True
    assert float(parity["max_abs_diff"]) < 1e-6


def test_drift_v2_fixes_covid_collapse_and_reference_reset_and_concept_drift() -> None:
    # 1. Two-sided volume catches BOTH 97% COVID collapse (ratio=0.03) AND 2x surge!
    assert two_sided_log_volume_shock(300, 10_000.0) > 3.0
    assert two_sided_log_volume_shock(20_000, 10_000.0) > 0.65

    rng = np.random.default_rng(0)
    ref_x = rng.normal(0.0, 1.0, size=(1000, 3))
    ref_p = rng.normal(15.0, 2.0, size=1000)
    state = DriftReferenceState(
        ref_preds=ref_p, ref_monthly_volume=10_000.0, ref_feature_matrix=ref_x
    )

    # COVID shock: 97% volume collapse + shifted predictions -> alarm fires!
    shock_x = rng.normal(1.2, 1.0, size=(500, 3))
    shock_p = rng.normal(11.0, 1.5, size=500)
    ev1 = state.evaluate_window(shock_p, cur_volume=300, cur_features=shock_x)
    assert ev1["vol_alarm"] is True and ev1["retrain_triggered"] is True

    # After validated retrain, resetting reference to the new regime clears stuck false alarms!
    state.reset_reference(shock_p, 300.0, shock_x)
    ev2 = state.evaluate_window(
        rng.normal(11.0, 1.5, size=500),
        cur_volume=310,
        cur_features=rng.normal(1.2, 1.0, size=(500, 3)),
    )
    assert ev2["vol_alarm"] is False and ev2["retrain_triggered"] is False

    # 2. Delayed-label Page-Hinkley & ADWIN detect residual mean jump!
    ph = PageHinkleyDetector(delta=0.05, threshold=8.0, min_obs=20)
    adwin = ADWINResidualDetector(max_window=300, delta=0.01, min_split=30)
    ph_fired = False
    adwin_fired = False
    for _ in range(100):
        r = float(abs(rng.normal(1.0, 0.2)))
        assert not ph.update(r)
        adwin.update(r)
    for _ in range(100):
        r = float(abs(rng.normal(4.5, 0.3)))
        ph_fired = ph_fired or ph.update(r)
        adwin_fired = adwin_fired or adwin.update(r)
    assert ph_fired is True and adwin_fired is True


def test_adaptive_conformal_recovers_coverage_under_shock() -> None:
    rng = np.random.default_rng(42)
    cal_res = np.abs(rng.normal(0.0, 0.12, size=400))
    aci = AdaptiveConformalPredictor(cal_res, alpha_target=0.20, gamma=0.04, window_size=250)
    # Abrupt 3x residual shock (simulating COVID regime shift): ACI adapts alpha_t -> recovers ~80%!
    covered_flags: list[bool] = []
    for _ in range(400):
        pred = 15.0
        actual = float(np.expm1(np.log1p(pred) + rng.normal(0.0, 0.38)))
        _lo, _hi, cov = aci.predict_and_update(pred, actual)
        covered_flags.append(cov)
    # Coverage on the second half (after adaptation) must recover close to 0.80.
    late_cov = float(np.mean(covered_flags[150:]))
    assert 0.72 <= late_cov <= 0.88


def test_hpo_sweep_promotion_gate_canary_rollback_and_tco() -> None:
    rng = np.random.default_rng(7)
    X_tr = pd.DataFrame(rng.normal(size=(300, 4)), columns=["f0", "f1", "f2", "f3"])
    y_tr = np.clip(12.0 + 3.0 * X_tr["f0"] - 1.5 * X_tr["f1"] + rng.normal(0, 1.0, 300), 2.0, 60.0)
    X_va = pd.DataFrame(rng.normal(size=(120, 4)), columns=["f0", "f1", "f2", "f3"])
    y_va = np.clip(12.0 + 3.0 * X_va["f0"] - 1.5 * X_va["f1"] + rng.normal(0, 1.0, 120), 2.0, 60.0)

    sweep = run_hpo_sweep(X_tr, y_tr.to_numpy(), X_va, y_va.to_numpy(), n_trials=4, seed=0)
    assert sweep["best_val_mae"] < 3.0
    assert sweep["val_coverage_80"] >= 0.72

    good = evaluate_champion_vs_challenger(
        champion_mae=3.50, challenger_mae=3.20, challenger_coverage_80=0.81, challenger_p99_ms=12.0
    )
    bad_lat = evaluate_champion_vs_challenger(
        champion_mae=3.50, challenger_mae=3.20, challenger_coverage_80=0.81, challenger_p99_ms=85.0
    )
    assert good.promote is True and bad_lat.promote is False

    # Chaos test: healthy step promotes 10 -> 25%, then latency/5xx fault triggers instant rollback!
    exp = PlatformMetricsExporter()
    ctrl = CanaryController(exporter=exp)
    exp.observe_request("canary", 200, 8.5)
    act1 = ctrl.evaluate_step(
        CanaryMetricsSnapshot(
            canary_p99_ms=15.0,
            canary_5xx_rate=0.0,
            canary_mae=3.20,
            champion_mae=3.25,
            pred_wasserstein=0.2,
        )
    )
    assert act1.action == "promote" and act1.new_weight_pct == 25

    act_fault = ctrl.evaluate_step(
        CanaryMetricsSnapshot(
            canary_p99_ms=92.0,
            canary_5xx_rate=0.04,
            canary_mae=4.10,
            champion_mae=3.25,
            pred_wasserstein=2.4,
        )
    )
    assert act_fault.action == "rollback" and act_fault.new_weight_pct == 0 and ctrl.rolled_back
    assert len(act_fault.violations) == 4

    n_c, n_k = route_traffic(1000, canary_weight_pct=10, seed=0)
    assert n_c + n_k == 1000 and 70 <= n_k <= 130

    # TCO ledger compares static vs v2 retraining cleanly.
    tco_static = compute_policy_tco("static", [3.90] * 30, n_retrains=0)
    tco_v2 = compute_policy_tco("v2_drift_aci", [3.28] * 30, n_retrains=6)
    assert tco_v2.total_cost_usd < tco_static.total_cost_usd


def test_run_v2_platform_stage_end_to_end(tmp_path: pytest.TempPathFactory) -> None:
    import json
    from pathlib import Path

    from nyc_eta import config, models
    from nyc_eta.platform_v2_bench import run_v2_platform_stage
    from nyc_eta.policies import PolicyResult

    rng = np.random.default_rng(123)

    def _make_frame(n: int, start: str, dur_shift: float = 0.0) -> pd.DataFrame:
        pu = rng.integers(1, 30, size=n)
        do = rng.integers(1, 30, size=n)
        hav = rng.uniform(0.5, 12.0, size=n)
        road = hav * 1.25
        mins = np.clip(4.0 + 1.8 * road + dur_shift + rng.normal(0.0, 1.5, size=n), 1.5, 90.0)
        return pd.DataFrame(
            {
                "pickup": pd.date_range(start, periods=n, freq="min"),
                "pu_zone": pd.Categorical(pu),
                "do_zone": pd.Categorical(do),
                "pu_borough": pd.Categorical(["Manhattan"] * n),
                "do_borough": pd.Categorical(["Manhattan"] * n),
                "same_zone": (pu == do).astype(int),
                "pu_airport": np.zeros(n, dtype=int),
                "do_airport": np.zeros(n, dtype=int),
                "haversine_km": hav,
                "road_km": road,
                "pickup_hour": rng.integers(0, 24, size=n),
                "pickup_dow": rng.integers(0, 7, size=n),
                "is_holiday": np.zeros(n, dtype=int),
                "minutes": mins,
            }
        )

    train_df = _make_frame(400, "2019-01-01")
    val_df = _make_frame(200, "2019-05-01")
    d_ok = _make_frame(200, "2019-10-01", dur_shift=0.0)
    d_covid = _make_frame(200, "2020-04-01", dur_shift=5.5)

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

    out_dir = Path(str(tmp_path))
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
        out_dir=out_dir,
        smoke=True,
    )
    assert res["streaming_dlq"]["dlq_quarantined"] == 20
    assert res["feast_parity"]["parity_ok"] is True
    assert res["drift_v2"]["april_2020_vol_alarm"] is True
    assert res["drift_v2"]["april_2020_log_vol_shock"] > 3.0
    assert res["canary_and_chaos"]["chaos_rolled_back"] is True
    assert res["canary_and_chaos"]["healthy_final_weight_pct"] == 100
    assert "static" in res["tco_ledger"] and "monthly" in res["tco_ledger"]
    saved = json.loads((out_dir / "v2_platform_metrics.json").read_text())
    assert saved["protocol"] == "ml-retraining-platform-v2"
    assert config.FEATURE_COLUMNS

