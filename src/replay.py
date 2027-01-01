"""Simulated live edge replay: streams unseen Test2_B1 snapshot-by-snapshot into PdM + CMMS."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
import yaml

from src.features import (
    RAW_FEATURES,
    CausalFeatureState,
    build_da_envelope,
    validate_and_gate,
)
from src.model_loader import ModelBundle
from src.decision_engine import (
    CMMSStore,
    StateDetector,
    assess_health,
    build_advisory,
    generate_prognosis,
)


def run_replay(
    config_path: str = "configs/asset_spec.yaml",
    model_key: str = "pred_lstm_seq30",
    run_id: str | None = None,
    speed_ms: float = 0.0,
    inject_shutdown: bool = False,
    inject_spike: bool = False,
) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    p_cfg = cfg["pipeline"]
    eq_cfg = cfg["equipment"]
    sd_cfg = cfg["state_detection"]
    prog_cfg = cfg["prognostics"]

    bundle = ModelBundle(p_cfg["artifacts_dir"])
    if run_id is None:
        run_id = bundle.schema["test_runs_replay"][0]

    asset_meta = cfg["assets"][run_id]
    labeled_path = Path(p_cfg["artifacts_dir"]) / "ims_bearing_labeled.parquet"
    df_all = pd.read_parquet(labeled_path)
    stream_df = df_all[df_all["run_id"] == run_id].sort_values("cycle_idx").reset_index(drop=True)
    if "crest_factor" not in stream_df.columns:
        stream_df["crest_factor"] = stream_df["peak"] / np.maximum(stream_df["rms"], 1e-6)

    # Optional synthetic chaos rows to prove gating & hysteresis work live
    if inject_spike and len(stream_df) > 120:
        stream_df.loc[120, "kurtosis"] = stream_df.loc[120, "kurtosis"] * 6.0
        stream_df.loc[120, "rms"] = stream_df.loc[120, "rms"] * 2.5
    if inject_shutdown:
        stopped_row = stream_df.iloc[-1].copy()
        stopped_row["cycle_idx"] = int(stopped_row["cycle_idx"]) + 1
        stopped_row["rms"] = 0.0010
        stopped_row["peak"] = 0.0035
        stopped_row["kurtosis"] = 1.4
        stopped_row["crest_factor"] = 3.5
        stream_df = pd.concat([stream_df, stopped_row.to_frame().T], ignore_index=True)

    feat_state = CausalFeatureState(
        baseline_medians=bundle.baseline_stats[run_id],
        clip_lo=bundle.clip_bounds["lo"],
        clip_hi=bundle.clip_bounds["hi"],
        seq_len=bundle.seq_len,
        start_idx=bundle.start_idx,
        drift_rms_band=(sd_cfg["drift_rms_low_ratio"], sd_cfg["drift_rms_high_ratio"]),
        drift_min_cycles=sd_cfg["drift_min_healthy_cycles"],
    )
    detector = StateDetector(sd_cfg)
    cmms = CMMSStore(p_cfg["db_path"])
    cmms.clear_run(model_key, run_id)

    hw = bundle.uncertainty_hw.get(model_key, prog_cfg["default_uncertainty_half_width"][model_key])
    total_active_cycles = int(stream_df["total_cycles"].iloc[0])

    gated_dropped = 0
    scored_count = 0
    latencies = []
    events = []
    drift_flagged = False
    clipped_count = 0

    for _, row in stream_df.iterrows():
        raw = {c: float(row[c]) for c in RAW_FEATURES}
        cyc = int(row["cycle_idx"])
        ts = str(row["timestamp"])

        is_valid, qflags = validate_and_gate(
            raw,
            shutdown_rms_threshold=float(p_cfg["shutdown_rms_threshold"]),
            sensor_clip_peak_threshold=float(p_cfg["sensor_clip_peak_threshold"]),
        )
        env = build_da_envelope(asset_meta, run_id, ts, cyc, raw, qflags, eq_cfg)
        if not is_valid:
            gated_dropped += 1
            continue
        if "SENSOR_CLIPPED" in qflags:
            clipped_count += 1

        pf = feat_state.update(raw, cyc)
        if pf.drift_warning:
            drift_flagged = True
        if not pf.ready_for_scoring:
            continue

        rel_row = np.asarray([pf.rel_clipped[f"{c}_rel"] for c in RAW_FEATURES], dtype=np.float32)
        preds, lats = bundle.score_all(rel_row, pf.rolling_vector, pf.seq_array)
        rul_pred = preds[model_key]
        lat_ms = lats[model_key]
        latencies.append(lat_ms)
        scored_count += 1

        det = detector.evaluate(rul_pred, pf.rel_unclipped)
        ha = assess_health(det.confirmed_state, pf.rel_unclipped, qflags, sd_cfg)
        pa = generate_prognosis(rul_pred, hw, bundle.rul_cap, prog_cfg)

        cmms.log_prediction({
            "model_name": model_key,
            "asset_id": env["asset_id"],
            "bearing_id": env["bearing_id"],
            "run_id": run_id,
            "cycle_idx": cyc,
            "timestamp": ts,
            "quality_flags": ",".join(qflags),
            "rms": raw["rms"],
            "peak": raw["peak"],
            "kurtosis": raw["kurtosis"],
            "crest_factor": raw["crest_factor"],
            "rms_rel": pf.rel_unclipped["rms_rel"],
            "kurtosis_rel": pf.rel_unclipped["kurtosis_rel"],
            "rul_point": pa["rul_point"],
            "rul_low": pa["rul_low"],
            "rul_high": pa["rul_high"],
            "raw_state": det.raw_state,
            "confirmed_state": det.confirmed_state,
            "fault_code": ha["fault_code"],
            "drift_warning": int(pf.drift_warning),
            "latency_ms": lat_ms,
        })

        if det.escalated and det.confirmed_state in ("ALERT", "ALARM"):
            adv = build_advisory(det.confirmed_state, eq_cfg["spare_part_number"])
            wo_id = cmms.open_work_order_if_new({
                "model_name": model_key,
                "asset_id": env["asset_id"],
                "bearing_id": env["bearing_id"],
                "run_id": run_id,
                "created_at_cycle": cyc,
                "created_at_ts": ts,
                "confirmed_state": det.confirmed_state,
                "priority": adv["priority"],
                "fault_code": ha["fault_code"],
                "symptom": ha["symptom"],
                "evidence": {
                    "trigger_reasons": det.trigger_reasons,
                    "rms_rel": round(pf.rel_unclipped["rms_rel"], 3),
                    "kurtosis_rel": round(pf.rel_unclipped["kurtosis_rel"], 3),
                    "crest_factor_rel": round(pf.rel_unclipped["crest_factor_rel"], 3),
                    "quality_flags": qflags,
                },
                "rul_point": pa["rul_point"],
                "rul_low": pa["rul_low"],
                "rul_high": pa["rul_high"],
                "endpoint_definition": pa["endpoint_definition"],
                "operating_assumptions": pa["operating_assumptions"],
                "spare_part": eq_cfg["spare_part_number"],
                "recommended_action": adv["recommended_action"],
            })
            if wo_id is not None:
                lead_cycles = (total_active_cycles - 1) - cyc
                events.append({
                    "wo_id": wo_id,
                    "state": det.confirmed_state,
                    "cycle_idx": cyc,
                    "timestamp": ts,
                    "lead_time_cycles": lead_cycles,
                    "lead_time_op_hours": round(lead_cycles * eq_cfg["nominal_snapshot_interval_min"] / 60.0, 2),
                    "fault_code": ha["fault_code"],
                    "rul_range": [pa["rul_low"], pa["rul_high"]],
                    "triggers": det.trigger_reasons,
                })

        if speed_ms > 0:
            time.sleep(speed_ms / 1000.0)

    cmms.conn.commit()
    cmms.close()

    summary = {
        "run_id": run_id,
        "model_key": model_key,
        "snapshots_streamed": len(stream_df),
        "snapshots_gated_out": gated_dropped,
        "snapshots_scored": scored_count,
        "sensor_clipped_snapshots": clipped_count,
        "drift_warning_triggered": drift_flagged,
        "median_latency_ms": round(float(np.median(latencies)), 4) if latencies else None,
        "p95_latency_ms": round(float(np.quantile(latencies, 0.95)), 4) if latencies else None,
        "work_orders_opened": events,
    }

    reports_dir = Path(p_cfg["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / f"replay_summary_{run_id}_{model_key}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Simulated live bearing PdM replay")
    ap.add_argument("--config", default="configs/asset_spec.yaml")
    ap.add_argument("--model", default="pred_lstm_seq30",
                    choices=["pred_lstm_seq30", "pred_lgbm_roll30", "pred_lgbm_rel4"])
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--speed-ms", type=float, default=0.0)
    ap.add_argument("--inject-shutdown", action="store_true")
    ap.add_argument("--inject-spike", action="store_true")
    args = ap.parse_args()

    s = run_replay(
        config_path=args.config,
        model_key=args.model,
        run_id=args.run_id,
        speed_ms=args.speed_ms,
        inject_shutdown=args.inject_shutdown,
        inject_spike=args.inject_spike,
    )
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
