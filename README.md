# bearing-pdm-plant

Local CPU Predictive Maintenance (PdM) simulation wrapping NASA IMS bearing Remaining Useful Life (RUL) models in plant-style data contracts, hysteresis alarms, a SQLite CMMS ticket register, and policy-cost evaluation.

This is the standalone operationalization of the bearing R&D benchmark originating in [90-days-ai-industrial-engineering](https://github.com/BruceIsBat/90-days-ai-industrial-engineering).

> **Safety & Scope Boundary:** Advisory simulation only. Never route ML outputs into hardware protection or emergency trip relays. All results come from 4 failed bearings across 3 constant-speed/load test runs (2,000 RPM, 6,000 lbs radial load), and all dollar figures in `configs/asset_spec.yaml` are **assumed illustrative values**, not real plant quotes.

## 1. Standards Mapping (Conceptual, Not Certified)

| Standard | Edition | Role in Pipeline |
| :--- | :--- | :--- |
| ISO 13374 | Parts 1-4 | Separates DA, DM, SD, HA, PA, and AG blocks across `src/` |
| ISO 17359 | 2018 | Commissioning baseline, alarm thresholds, prognosis, close-out review |
| ISO 20816-3 | 2026 | Broadband vibration context (bearing defects still need kurtosis/crest/FFT) |
| ISO 13381-1 | 2025 | Explicit failure endpoint, operating assumptions, and uncertainty bounds |
| ISO 14224 | 2016 (conf. 2022) | Asset/bearing tags (`RIG-01` to `RIG-03`) and structured fault codes |

## 2. Benchmark & Data Findings (Kaggle R&D)

Dataset: NASA IMS (Rexnord ZA-2115 bearings, 9,464 files, 20 kHz, 20,480 samples/file). Batch extraction produced 11,620 summary rows (`0.35 MB` Parquet); shutdown gating (`RMS < 0.01`) trimmed 3 trailing dead-rig snapshots (2 from `Test2_B1`, 1 from `Test3_B3`), leaving **11,617 active cycles** with 0 mid-run drops.

Two catches reshaped the experiment before locking `v1.0.0`:
- **Redundant FFT sum:** Unfiltered total `spectral_energy` equaled `10,240 * RMS^2` (Parseval's theorem), so it was dropped in favor of `crest_factor = peak / rms`.
- **Linear-RUL overfitting (negative result kept on record):** On `Test_2` with linear `1.0 -> 0.0` life, an unregularized LSTM dropped from `0.0989` train RMSE to `0.5098` test RMSE (`LightGBM raw`: `0.2146`, `LightGBM roll-30`: `0.2305`, `Train Mean`: `0.2806`). Even after per-bearing baseline normalization, train-only `0.5% / 99.5%` clipping, and equal bearing weights across 3-fold Leave-One-Test-Set-Out (LOTSO) CV, linear RUL stayed near `Train Mean` (`0.2812` vs. `0.2775` LGBM roll-30 and `0.3238` LSTM).

### Final 3-Fold LOTSO CV (Capped RUL = 0.30, Seed 42)

Target `min(rul_pct, 0.30)` keeps healthy flat vibration at `0.30` and counts down only inside the wear zone.

| Model | Train (s) | RMSE | Late-30% RMSE | MAE | Spearman r | Late Err % (OOF) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Train Mean | 0.0000 | 0.0844 | 0.1352 | 0.0663 | - | - |
| `pred_lgbm_rel4` | 0.0833 | 0.0697 | 0.1048 | 0.0399 | 0.4994 | 21.5 |
| `pred_lgbm_roll30` | 0.1200 | 0.0686 | 0.1088 | **0.0389** | 0.4825 | 21.4 |
| **`pred_lstm_seq30`** | 3.9133 | **0.0626** | **0.0972** | 0.0413 | **0.6497** | 45.8 |

*(RMSE, Late-30% RMSE, MAE, Spearman r, and Late Err % from `reports/oof_ml_summary.csv`; train times from latest Kaggle Cell 9 run. LSTM leads RMSE, Late-30% RMSE, and Spearman r on all 3 folds: `0.667`, `0.792`, `0.490`, at 32.6x to 47.0x longer training time than LightGBM and a higher point-wise late-error rate.)*

## 3. Local Replay & Out-of-Fold Policy Evaluation

### Rule-Only Ablation & Policy Trade-Off (1.0x Assumed Costs)

Assumed USD parameters (`configs/asset_spec.yaml`): planned swap = `$3,450`, emergency breakdown = `$14,050`, minimum required lead time = `36` cycles (~6 operating hours at 10 min/snapshot). `pred_rule_only` holds RUL at `0.30` so only broadband thresholds (`RMS_REL >= 1.80` / `KURT_REL >= 1.75`, 3 consecutive breaches) can fire.

| Policy | `Test1_B3` Lead | `Test1_B4` Lead | `Test2_B1` Lead | `Test3_B3` Lead | Planned / Emerg | Total Cost | Cost / 1k cyc | Wasted Life |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`PdM (pred_lstm_seq30)`** | **134 cyc** | 528 cyc | 277 cyc | 150 cyc | **4 / 0** | **$13,800** | **$1,311.29** | 9.4% |
| `PdM (pred_rule_only)` | 34 cyc | 528 cyc | 277 cyc | 150 cyc | 3 / 1 | $24,400 | $2,289.15 | 8.2% |
| `PdM (pred_lgbm_roll30)` | 34 cyc | 1,075 cyc | 277 cyc | 150 cyc | 3 / 1 | $24,400 | $2,412.97 | 13.0% |
| `PdM (pred_lgbm_rel4)` | 34 cyc | 1,252 cyc (2 FA) | 277 cyc | 150 cyc | 3 / 1 | $24,400 | $2,455.96 | 14.5% |
| Fixed PM (every 2,000 cyc) | - | - | - | - | 3 / 1 | $24,400 | $3,494.70 | 39.9% |
| RTF (Run-to-Failure) | - | - | - | - | 0 / 4 | $56,200 | $4,837.74 | 0.0% |

*FA = healthy-half false alarms (`rul_pct > 0.50`).*

Key empirical takeaways:
- **Rules drove `Test2_B1` and `Test3_B3`:** All 4 PdM strategies escalated on the exact same cycles (`693/704` on `Test2_B1`, `6161/6172` on `Test3_B3`), triggered by `RMS_REL >= 1.80` before any ML model crossed `RUL <= 0.12`.
- **Rule-only beat both LightGBM models:** Neither LightGBM model added lead time on `Test1_B3` (`34` cycles), yet both fired early on `Test1_B4` (`903` and `1080` vs. `1627`), increasing wasted life by `+4.8` to `+6.3` percentage points.
- **Planning-window sensitivity on `Test1_B3`:** The entire `$10,600` (`-43.4%`) gap between LSTM and Rule-only comes from `Test1_B3` (`134` vs. `34` cycles lead). If a crew can swap in `<= 34` cycles (~5.7 op hrs), Rule-only also gets 4/4 planned swaps (`$13,800`, `$1,298.95/1k`, `8.5%` wasted life). Between `35` and `134` cycles (~5.8-22.3 op hrs), only LSTM catches 4/4. Above `134` cycles, all 4 miss `Test1_B3`.

![Alarm lead time and policy trade-off](reports/pdm_evaluation_summary.png)

### Downtime-Cost Sensitivity (Assumed USD, 4-Run Total / Cost per 1k Cycles)

| Policy | 0.5x Downtime | 1.0x Downtime | 2.0x Downtime |
| :--- | :---: | :---: | :---: |
| `PdM (pred_lstm_seq30)` | `$9,000` (`$855.19`) | `$13,800` (`$1,311.29`) | `$23,400` (`$2,223.49`) |
| `PdM (pred_rule_only)` | `$16,000` (`$1,501.08`) | `$24,400` (`$2,289.15`) | `$41,200` (`$3,865.28`) |
| `PdM (pred_lgbm_roll30)` | `$16,000` (`$1,582.28`) | `$24,400` (`$2,412.97`) | `$41,200` (`$4,074.37`) |
| Fixed PM (every 2,000 cyc) | `$16,000` (`$2,291.61`) | `$24,400` (`$3,494.70`) | `$41,200` (`$5,900.89`) |
| RTF (Run-to-Failure) | `$37,000` (`$3,184.99`) | `$56,200` (`$4,837.74`) | `$94,600` (`$8,143.24`) |

### Local CPU Replay Verification (`Test2_B1`, 932 Active Rows Scored)

| Model | Median Latency | p95 Latency | Work Orders | Clean-Row Parity vs. Kaggle OOF |
| :--- | :---: | :---: | :---: | :---: |
| `pred_lgbm_roll30` | `0.1365 ms` | `0.2871 ms` | 2 (`693`, `704`) | `0.000050` max abs diff |
| `pred_lgbm_rel4` | `0.2296 ms` | `0.3931 ms` | 2 (`693`, `704`) | `0.000050` max abs diff |
| `pred_lstm_seq30` | `2.3567 ms` | `3.8894 ms` | 2 (`693`, `704`) | `0.000050` excl. spike window `120-149` |

*(The `0.000050` diff equals the 4-decimal rounding bound in SQLite. On the chaos replay with `--inject-shutdown --inject-spike`, the stopped row was gated out, the isolated spike did not open a ticket while perturbing LSTM's 30-step buffer up to `0.006843` at cycle `123`, `2` near-ceiling peaks were flagged `SENSOR_CLIPPED`, and `wo_id=2` moved cleanly to `CLOSED` with technician feedback saved.)*

## 4. Setup & Reproduce

1. Clone this repository and download `bearing_pdm_artifacts.zip` (`1.98 MB`, 12 files) from the `v1.0.0` GitHub Release.
2. Unzip the artifacts directly into `artifacts/`, install with `uv`, and export the warning-free JSON scaler once:

```bash
unzip /path/to/bearing_pdm_artifacts.zip -d artifacts/
uv sync --extra dev
uv run python scripts/export_scaler_json.py

# Tests, replay, and full evaluation (including rule-only ablation)
uv run pytest -q
uv run python -m src.replay --model pred_lstm_seq30 --inject-shutdown --inject-spike
uv run python -m src.replay --model pred_lgbm_rel4
uv run python -m src.replay --model pred_lgbm_roll30
uv run python -m src.evaluate_pdm
```

*(Without `uv`: install `numpy pandas pyarrow pyyaml scikit-learn lightgbm torch joblib scipy matplotlib pytest` with `pip` and omit `uv run`.)*

## 5. Honest Limitations

- Only 4 failed bearings across 3 test rigs at constant 2,000 RPM / 6,000 lbs load (proves pipeline architecture and evaluation discipline, not fleet-wide generalization).
- Single LSTM training seed (`42`); uncertainty bands use an 80% non-replay CV residual half-width (~`0.082` for LSTM on `Test2_B1`), not multi-seed conformal coverage guarantees.
- `Test1_B4` terminated when `Test1_B3` forced shaft shutdown, and `Test3_B3` kurtosis/crest ratios stayed at `0.82-0.93x` its first-50 break-in baseline.
- Timestamp gaps (overnight/weekend rig pauses) are excluded; operating hours multiply cycle counts by nominal 10 min.
- Broadband features (RMS, peak, kurtosis, crest factor) detect severity and impulsiveness, not specific race fault frequencies (BPFO/BPFI/BSF/FTF).
- Cost simulation parameters are illustrative assumptions in USD.

## 6. Repository Map

```text
bearing-pdm-plant/
├── configs/asset_spec.yaml         # Asset tags, thresholds, assumed costs
├── notebooks/                      # Synced Kaggle R&D notebook
├── scripts/export_scaler_json.py   # One-time joblib -> JSON scaler converter
├── src/
│   ├── features.py                 # DA/DM: gating, crest factor, causal buffers
│   ├── model_loader.py             # JSON scaler loader, LightGBM/LSTM inference
│   ├── decision_engine.py          # SD/HA/PA/AG: hysteresis, fault codes, SQLite CMMS
│   ├── replay.py                   # Edge replay simulation with chaos flags
│   └── evaluate_pdm.py             # OOF ML, rule-only ablation, policy sensitivity
├── reports/                        # Generated CSVs, JSONs, Markdown report, summary plot
└── tests/test_smoke.py             # Unit smoke tests
```
