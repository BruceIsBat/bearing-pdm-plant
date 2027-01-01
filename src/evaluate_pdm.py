"""Evaluate OOF ML accuracy, rule-only ablation, alarm quality, and simulated policy costs.

Uses strictly out-of-fold predictions (`artifacts/oof_predictions.parquet`).
Includes `pred_rule_only` (constant healthy RUL = rul_cap) so broadband threshold triggers
are measured independently from ML predictions.
All dollar costs are explicitly ASSUMED ILLUSTRATIVE parameters from `configs/asset_spec.yaml`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.decision_engine import StateDetector


RULE_MODEL = "pred_rule_only"
ML_MODELS = ["pred_lgbm_rel4", "pred_lgbm_roll30", "pred_lstm_seq30"]
POLICY_MODELS = [RULE_MODEL] + ML_MODELS
MODELS = POLICY_MODELS  # backward-compatible alias


def safe_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if np.std(y_pred) < 1e-9 or np.std(y_true) < 1e-9:
        return float("nan")
    return float(spearmanr(y_true, y_pred).statistic)


def calc_costs(cost_cfg: Dict, downtime_mult: float = 1.0) -> tuple[float, float]:
    dt_rate = float(cost_cfg["downtime_cost_per_hour"]) * downtime_mult
    spare = float(cost_cfg["bearing_spare_cost"])
    planned_labor = float(cost_cfg["planned_labor_cost"])
    planned_dt = float(cost_cfg["planned_downtime_hours"]) * dt_rate
    planned_cost = spare + planned_labor + planned_dt

    emerg_labor = planned_labor * float(cost_cfg["emergency_labor_multiplier"])
    emerg_dt = float(cost_cfg["emergency_downtime_hours"]) * dt_rate
    collateral = float(cost_cfg["collateral_damage_cost"])
    emergency_cost = spare + emerg_labor + emerg_dt + collateral
    return planned_cost, emergency_cost


def evaluate_alarms(
    oof: pd.DataFrame,
    sd_cfg: Dict,
    interval_min: float,
    req_lead: int,
    rul_cap: float = 0.30,
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    active_models = models if models is not None else MODELS
    rows: List[Dict] = []
    for model in active_models:
        use_const_cap = model == RULE_MODEL and model not in oof.columns
        for rid in sorted(oof["run_id"].unique()):
            sub = oof[oof["run_id"] == rid].sort_values("cycle_idx").reset_index(drop=True)
            det = StateDetector(sd_cfg)
            total_cycles = int(sub["total_cycles"].iloc[0])

            first_alert_cyc = None
            first_alarm_cyc = None
            healthy_false_alarms = 0

            for _, r in sub.iterrows():
                rel = {
                    "rms_rel": float(r["rms_rel"]),
                    "kurtosis_rel": float(r["kurtosis_rel"]),
                    "crest_factor_rel": float(r["crest_factor_rel"]),
                    "peak_rel": float(r["peak_rel"]),
                }
                rul_val = float(rul_cap) if use_const_cap else float(r[model])
                res = det.evaluate(rul_val, rel)
                cyc = int(r["cycle_idx"])
                rul_pct = float(r["rul_pct"])

                if res.escalated and res.confirmed_state == "ALERT" and first_alert_cyc is None:
                    first_alert_cyc = cyc
                if res.escalated and res.confirmed_state == "ALARM" and first_alarm_cyc is None:
                    first_alarm_cyc = cyc
                if res.escalated and res.confirmed_state == "ALARM" and rul_pct > 0.50:
                    healthy_false_alarms += 1

            alarm_lead = (total_cycles - 1 - first_alarm_cyc) if first_alarm_cyc is not None else None
            alert_lead = (total_cycles - 1 - first_alert_cyc) if first_alert_cyc is not None else None
            sufficient = alarm_lead is not None and alarm_lead >= req_lead

            rows.append({
                "model": model,
                "run_id": rid,
                "total_cycles": total_cycles,
                "first_alert_cycle": first_alert_cyc,
                "alert_lead_cycles": alert_lead,
                "alert_lead_op_hrs": round(alert_lead * interval_min / 60.0, 2) if alert_lead is not None else None,
                "first_alarm_cycle": first_alarm_cyc,
                "alarm_lead_cycles": alarm_lead,
                "alarm_lead_op_hrs": round(alarm_lead * interval_min / 60.0, 2) if alarm_lead is not None else None,
                "healthy_half_false_alarms": healthy_false_alarms,
                "sufficient_lead_for_planned_swap": bool(sufficient),
            })
    return pd.DataFrame(rows)


def simulate_policies(
    oof: pd.DataFrame,
    alarm_df: pd.DataFrame,
    cost_cfg: Dict,
    downtime_mult: float = 1.0,
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    active_models = models if models is not None else MODELS
    planned_c, emerg_c = calc_costs(cost_cfg, downtime_mult=downtime_mult)
    req_lead = int(cost_cfg["required_lead_time_cycles"])
    runs = sorted(oof["run_id"].unique())
    run_lengths = {r: int(oof[oof["run_id"] == r]["total_cycles"].iloc[0]) for r in runs}

    policy_rows: List[Dict] = []

    def add_policy(
        name: str,
        per_run_cost: Dict[str, float],
        per_run_life_used: Dict[str, int],
        n_planned: int,
        n_emerg: int,
    ) -> None:
        tot_cost = sum(per_run_cost.values())
        tot_cycles = sum(per_run_life_used.values())
        tot_avail = sum(run_lengths.values())
        wasted_pct = (1.0 - (tot_cycles / tot_avail)) * 100.0 if tot_avail > 0 else 0.0
        policy_rows.append({
            "downtime_mult": downtime_mult,
            "policy": name,
            "planned_swaps": n_planned,
            "emergency_failures": n_emerg,
            "total_cost_assumed": round(tot_cost, 2),
            "cost_per_1k_cycles": round(tot_cost / (tot_cycles / 1000.0), 2) if tot_cycles > 0 else 0.0,
            "wasted_life_pct": round(wasted_pct, 1),
        })

    # 1. Run-to-Failure (RTF)
    add_policy("RTF (Run-to-Failure)", {r: emerg_c for r in runs}, run_lengths, 0, len(runs))

    # 2. Fixed-Interval Preventive Maintenance (PM)
    for iv in cost_cfg["pm_intervals_cycles"]:
        iv = int(iv)
        c_map, l_map = {}, {}
        n_p, n_e = 0, 0
        for r in runs:
            L = run_lengths[r]
            if iv < L:
                c_map[r] = planned_c
                l_map[r] = iv
                n_p += 1
            else:
                c_map[r] = emerg_c
                l_map[r] = L
                n_e += 1
        add_policy(f"Fixed PM (every {iv:,} cyc)", c_map, l_map, n_p, n_e)

    # 3. Rule-Only & Hybrid ML+Rule PdM (swap at first sustained ALARM if lead_time >= req_lead; else emergency)
    for model in active_models:
        sub_a = alarm_df[alarm_df["model"] == model]
        if sub_a.empty:
            continue
        c_map, l_map = {}, {}
        n_p, n_e = 0, 0
        for r in runs:
            row = sub_a[sub_a["run_id"] == r].iloc[0]
            L = run_lengths[r]
            cyc = row["first_alarm_cycle"]
            if pd.notna(cyc) and (L - 1 - int(cyc)) >= req_lead:
                c_map[r] = planned_c
                l_map[r] = int(cyc)
                n_p += 1
            else:
                c_map[r] = emerg_c
                l_map[r] = L
                n_e += 1
        add_policy(f"PdM ({model})", c_map, l_map, n_p, n_e)

    return pd.DataFrame(policy_rows)


def compute_ml_summary(
    oof: pd.DataFrame,
    rul_cap: float,
    models: Optional[List[str]] = None,
) -> pd.DataFrame:
    active_models = models if models is not None else ML_MODELS
    rows = []
    for model in active_models:
        rmses, l_rmses, maes, sps, late_pcts = [], [], [], [], []
        for tset in sorted(oof["test_set"].unique()):
            sub = oof[oof["test_set"] == tset]
            yt = sub["rul_capped"].to_numpy()
            yp = sub[model].to_numpy()
            lm = sub["rul_pct"].to_numpy() < rul_cap
            rmses.append(float(np.sqrt(mean_squared_error(yt, yp))))
            l_rmses.append(float(np.sqrt(mean_squared_error(yt[lm], yp[lm]))))
            maes.append(float(mean_absolute_error(yt, yp)))
            sps.append(safe_spearman(yt, yp))
            late_pcts.append(float(np.mean(yp > yt) * 100.0))
        rows.append({
            "model": model,
            "mean_fold_rmse": round(float(np.mean(rmses)), 4),
            "mean_late30_rmse": round(float(np.mean(l_rmses)), 4),
            "mean_fold_mae": round(float(np.mean(maes)), 4),
            "mean_spearman_r": round(float(np.nanmean(sps)), 4),
            "mean_late_err_pct": round(float(np.mean(late_pcts)), 1),
        })
    return pd.DataFrame(rows)


def fmt_table(frame: pd.DataFrame) -> str:
    try:
        return frame.to_markdown(index=False)
    except Exception:
        return "```\n" + frame.to_string(index=False) + "\n```"


def run_evaluation(config_path: str = "configs/asset_spec.yaml") -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    p_cfg = cfg["pipeline"]
    eq_cfg = cfg["equipment"]
    sd_cfg = cfg["state_detection"]
    cost_cfg = cfg["cost_simulation"]
    rul_cap = float(p_cfg["rul_cap"])
    art_dir = Path(p_cfg["artifacts_dir"])
    rep_dir = Path(p_cfg["reports_dir"])
    rep_dir.mkdir(parents=True, exist_ok=True)

    oof = pd.read_parquet(art_dir / "oof_predictions.parquet")
    if RULE_MODEL not in oof.columns:
        # Constant healthy RUL disables ML triggers so StateDetector relies strictly on RMS_REL / KURT_REL rules
        oof[RULE_MODEL] = rul_cap

    ml_df = compute_ml_summary(oof, rul_cap, models=ML_MODELS)
    alarm_df = evaluate_alarms(
        oof,
        sd_cfg,
        float(eq_cfg["nominal_snapshot_interval_min"]),
        int(cost_cfg["required_lead_time_cycles"]),
        rul_cap=rul_cap,
        models=POLICY_MODELS,
    )

    sens_frames = [
        simulate_policies(oof, alarm_df, cost_cfg, downtime_mult=float(m), models=POLICY_MODELS)
        for m in cost_cfg["downtime_multipliers_sensitivity"]
    ]
    policy_df = pd.concat(sens_frames, ignore_index=True)

    ml_df.to_csv(rep_dir / "oof_ml_summary.csv", index=False)
    alarm_df.to_csv(rep_dir / "alarm_metrics.csv", index=False)
    policy_df.to_csv(rep_dir / "policy_comparison.csv", index=False)

    base_pol = policy_df[policy_df["downtime_mult"] == 1.0].sort_values("cost_per_1k_cycles")
    sens_keep = [
        "PdM (pred_lstm_seq30)",
        "PdM (pred_rule_only)",
        "PdM (pred_lgbm_roll30)",
        "PdM (pred_lgbm_rel4)",
        "Fixed PM (every 2,000 cyc)",
        "RTF (Run-to-Failure)",
    ]
    sens_tbl = policy_df[policy_df["policy"].isin(sens_keep)].sort_values(
        ["downtime_mult", "cost_per_1k_cycles"]
    )
    planned_c, emerg_c = calc_costs(cost_cfg, 1.0)

    # Dynamic boundary note comparing minimum lead time across all runs (and Test1_B3 specifically)
    b3_note_line = ""
    b3_rule = alarm_df[(alarm_df["model"] == RULE_MODEL) & (alarm_df["run_id"] == "Test1_B3")]
    b3_lstm = alarm_df[(alarm_df["model"] == "pred_lstm_seq30") & (alarm_df["run_id"] == "Test1_B3")]
    if not b3_rule.empty and not b3_lstm.empty:
        rl = b3_rule["alarm_lead_cycles"].iloc[0]
        ll = b3_lstm["alarm_lead_cycles"].iloc[0]
        if pd.notna(rl) and pd.notna(ll) and int(ll) > int(rl):
            r_all = alarm_df[alarm_df["model"] == RULE_MODEL]["alarm_lead_cycles"]
            l_all = alarm_df[alarm_df["model"] == "pred_lstm_seq30"]["alarm_lead_cycles"]
            r_min = int(r_all.min()) if r_all.notna().all() else None
            l_min = int(l_all.min()) if l_all.notna().all() else None
            n_runs = len(r_all)
            b3_note_line = (
                f"- **Lead-time boundary note (`Test1_B3`):** `pred_lstm_seq30` alarms at "
                f"{int(ll)} cycles lead vs. {int(rl)} cycles for `pred_rule_only`."
            )
            if r_min is not None and l_min is not None:
                b3_note_line += (
                    f" Across all {n_runs} runs, `pred_rule_only` reaches {n_runs}/{n_runs} planned swaps "
                    f"when `required_lead_time_cycles <= {r_min}`, while `pred_lstm_seq30` reaches "
                    f"{n_runs}/{n_runs} up to `<= {l_min}` cycles."
                )

    md_lines = [
        "# Bearing PdM Simulation Evaluation Report",
        "",
        "> **Scope & Assumptions:** Strictly out-of-fold across 4 failed NASA IMS runs (3 test sets).",
        f"> Costs below are **ASSUMED ILLUSTRATIVE ({cost_cfg['currency']})**: planned swap = ${planned_c:,.0f}, emergency breakdown = ${emerg_c:,.0f}, required lead time = {cost_cfg['required_lead_time_cycles']} cycles.",
        "> `pred_rule_only` holds RUL at `rul_cap` so only broadband `RMS_REL` / `KURT_REL` thresholds can escalate (excluded from regression error metrics).",
        "",
        "## 1. Out-of-Fold ML Regression Metrics (3-Fold Mean, Capped RUL = 0.30)",
        fmt_table(ml_df),
        "",
        "## 2. Alarm Quality Per Bearing Run (Rule-Only Ablation + Hybrid ML Policies)",
        fmt_table(alarm_df),
        "",
        "## 3. Simulated Policy Comparison (Base Downtime Cost 1.0x)",
        fmt_table(base_pol),
        "",
        "## 4. Downtime-Cost Sensitivity (0.5x / 1.0x / 2.0x)",
        fmt_table(sens_tbl),
        "",
        "## 5. Honest Limitations",
        "- Only 4 failed bearings across 3 test rigs at fixed 2,000 RPM / 6,000 lbs load.",
        "- Timestamp gaps (overnight/weekend pauses) are excluded; operating hours multiply snapshot counts by nominal 10 min.",
        "- Test1_B4 terminated when the shared shaft stopped for B3, not necessarily full functional collapse.",
        "- Broadband scalar indicators (RMS, peak, kurtosis, crest factor) flag severity/impulsiveness, not exact race defect frequency.",
        "- Hardware safety trips stay separate from this advisory pipeline.",
    ]
    if b3_note_line:
        md_lines.append(b3_note_line)

    (rep_dir / "evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    print("=== ML Summary (OOF, Capped 0.30) ===")
    print(ml_df.to_string(index=False))
    print("\n=== Alarm Metrics (Incl. Rule-Only Ablation) ===")
    print(alarm_df.to_string(index=False))
    print("\n=== Policy Comparison (1.0x Downtime Cost, ASSUMED) ===")
    print(base_pol.to_string(index=False))
    print(f"\nSaved reports to {rep_dir}/")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate OOF PdM alarms and simulated costs")
    ap.add_argument("--config", default="configs/asset_spec.yaml")
    args = ap.parse_args()
    run_evaluation(args.config)


if __name__ == "__main__":
    main()
