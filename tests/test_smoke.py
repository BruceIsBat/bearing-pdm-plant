"""Smoke tests for gating, hysteresis, causal rolling, CMMS dedup, JSON scaler, and rule-only evaluation."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.features import CausalFeatureState, validate_and_gate
from src.decision_engine import CMMSStore, StateDetector
from src.evaluate_pdm import evaluate_alarms, simulate_policies
from src.model_loader import JsonStandardScaler


SD_CFG = {
    "hysteresis_escalate_n": 3,
    "hysteresis_clear_m": 5,
    "alert_rul_threshold": 0.22,
    "alarm_rul_threshold": 0.12,
    "alert_rms_rel": 1.35,
    "alarm_rms_rel": 1.80,
    "alert_kurtosis_rel": 1.75,
}


def test_shutdown_and_nan_gating():
    ok, flags = validate_and_gate({"rms": 0.001, "peak": 0.003, "kurtosis": 1.4})
    assert not ok and "SHUTDOWN_STOPPED" in flags

    ok, flags = validate_and_gate({"rms": float("nan"), "peak": 0.5, "kurtosis": 3.0})
    assert not ok and "BAD_VALUE_NAN" in flags

    ok, flags = validate_and_gate({"rms": 0.45, "peak": 5.01, "kurtosis": 12.0})
    assert ok and "SENSOR_CLIPPED" in flags


def test_hysteresis_ignores_isolated_spikes():
    det = StateDetector(SD_CFG)
    rel_spike = {"rms_rel": 2.2, "kurtosis_rel": 3.0, "crest_factor_rel": 1.8, "peak_rel": 3.5}
    rel_norm = {"rms_rel": 1.0, "kurtosis_rel": 1.0, "crest_factor_rel": 1.0, "peak_rel": 1.0}

    assert det.evaluate(0.08, rel_spike).confirmed_state == "NORMAL"
    assert det.evaluate(0.08, rel_spike).confirmed_state == "NORMAL"
    assert det.evaluate(0.29, rel_norm).confirmed_state == "NORMAL"
    assert det.evaluate(0.08, rel_spike).confirmed_state == "NORMAL"
    assert det.evaluate(0.08, rel_spike).confirmed_state == "NORMAL"
    r3 = det.evaluate(0.08, rel_spike)
    assert r3.confirmed_state == "ALARM" and r3.escalated is True
    r4 = det.evaluate(0.08, rel_spike)
    assert r4.confirmed_state == "ALARM" and r4.escalated is False


def test_causal_feature_state_and_clipping():
    base = {"rms": 0.1, "peak": 0.5, "kurtosis": 3.0, "crest_factor": 5.0}
    lo = {"rms_rel": 0.8, "peak_rel": 0.8, "kurtosis_rel": 0.8, "crest_factor_rel": 0.8}
    hi = {"rms_rel": 4.0, "peak_rel": 4.0, "kurtosis_rel": 4.0, "crest_factor_rel": 4.0}
    fs = CausalFeatureState(base, lo, hi, seq_len=3, start_idx=2)

    p0 = fs.update({"rms": 0.1, "peak": 0.5, "kurtosis": 3.0, "crest_factor": 5.0}, 0)
    assert not p0.ready_for_scoring
    fs.update({"rms": 0.2, "peak": 1.0, "kurtosis": 6.0, "crest_factor": 5.0}, 1)
    p2 = fs.update({"rms": 1.0, "peak": 5.0, "kurtosis": 30.0, "crest_factor": 5.0}, 2)
    assert p2.ready_for_scoring
    assert p2.rel_clipped["rms_rel"] == 4.0
    assert p2.rolling_vector.shape == (12,)
    assert np.isclose(p2.rolling_vector[4], np.mean([1.0, 2.0, 4.0]), atol=1e-5)


def test_cmms_dedup_and_closeout():
    with tempfile.TemporaryDirectory() as td:
        store = CMMSStore(Path(td) / "test_cmms.db")
        wo = {
            "model_name": "pred_lstm_seq30", "asset_id": "RIG-02", "bearing_id": "RIG-02-BRG-1",
            "run_id": "Test2_B1", "created_at_cycle": 800, "created_at_ts": "2004-02-18 00:00:00",
            "confirmed_state": "ALARM", "priority": "P1-URGENT", "fault_code": "BRG-WRN-SEV",
            "symptom": "Sustained severe rise", "evidence": {"rms_rel": 2.4},
            "rul_point": 0.08, "rul_low": 0.02, "rul_high": 0.14,
            "endpoint_definition": "Functional failure", "operating_assumptions": "2000 RPM / 6000 lbs",
            "spare_part": "ZA-2115-BRG", "recommended_action": "Inspect and replace",
        }
        id1 = store.open_work_order_if_new(wo)
        id2 = store.open_work_order_if_new(wo)
        assert id1 is not None and id2 is None
        store.close_work_order(id1, "Confirmed spalling on outer race", 2.5, "Swapped ZA-2115", "2004-02-18 04:00:00")
        rows = store.fetch_work_orders()
        assert len(rows) == 1 and rows[0]["status"] == "CLOSED" and rows[0]["actual_downtime_hours"] == 2.5
        store.close()


def test_json_scaler_parity():
    rng = np.random.default_rng(7)
    cols = ["rms_rel", "peak_rel", "kurtosis_rel", "crest_factor_rel"]
    df = pd.DataFrame(rng.normal(loc=1.1, scale=0.4, size=(40, 4)), columns=cols)
    sk = StandardScaler().fit(df)
    js = JsonStandardScaler(mean=sk.mean_.tolist(), scale=sk.scale_.tolist(), feature_names=cols)
    assert np.allclose(sk.transform(df), js.transform(df.to_numpy()), atol=1e-7)


def test_rule_only_evaluation_baseline():
    rows = []
    for i in range(100):
        rms_r = 1.0 if i < 60 else 2.0
        rows.append({
            "run_id": "SYN_1", "test_set": "T_SYN", "cycle_idx": i, "total_cycles": 100,
            "rul_pct": (99 - i) / 99.0, "rul_capped": min((99 - i) / 99.0, 0.30),
            "rms_rel": rms_r, "kurtosis_rel": 1.0, "crest_factor_rel": 1.0, "peak_rel": rms_r,
            "pred_lstm_seq30": 0.08 if i >= 45 else 0.30,
        })
    oof = pd.DataFrame(rows)
    al = evaluate_alarms(oof, SD_CFG, 10.0, 10, rul_cap=0.30, models=["pred_rule_only", "pred_lstm_seq30"])
    r_cyc = int(al[al["model"] == "pred_rule_only"]["first_alarm_cycle"].iloc[0])
    l_cyc = int(al[al["model"] == "pred_lstm_seq30"]["first_alarm_cycle"].iloc[0])
    assert r_cyc == 62  # cycles 60, 61, 62 -> 3 consecutive RMS_REL>=1.80 breaches
    assert l_cyc == 47  # cycles 45, 46, 47 -> 3 consecutive RUL<=0.12 breaches

    cost_cfg = {
        "bearing_spare_cost": 450.0, "planned_labor_cost": 600.0, "planned_downtime_hours": 2.0,
        "downtime_cost_per_hour": 1200.0, "emergency_labor_multiplier": 2.5,
        "emergency_downtime_hours": 8.0, "collateral_damage_cost": 2500.0,
        "required_lead_time_cycles": 10, "pm_intervals_cycles": [80],
    }
    pol = simulate_policies(oof, al, cost_cfg, downtime_mult=1.0, models=["pred_rule_only", "pred_lstm_seq30"])
    assert "PdM (pred_rule_only)" in pol["policy"].tolist()
    assert "PdM (pred_lstm_seq30)" in pol["policy"].tolist()


if __name__ == "__main__":
    test_shutdown_and_nan_gating()
    test_hysteresis_ignores_isolated_spikes()
    test_causal_feature_state_and_clipping()
    test_cmms_dedup_and_closeout()
    test_json_scaler_parity()
    test_rule_only_evaluation_baseline()
    print("All smoke tests PASSED.")
