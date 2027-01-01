# Bearing PdM Simulation Evaluation Report

> **Scope & Assumptions:** Strictly out-of-fold across 4 failed NASA IMS runs (3 test sets).
> Costs below are **ASSUMED ILLUSTRATIVE (USD)**: planned swap = $3,450, emergency breakdown = $14,050, required lead time = 36 cycles.
> `pred_rule_only` holds RUL at `rul_cap` so only broadband `RMS_REL` / `KURT_REL` thresholds can escalate (excluded from regression error metrics).

## 1. Out-of-Fold ML Regression Metrics (3-Fold Mean, Capped RUL = 0.30)
```
           model  mean_fold_rmse  mean_late30_rmse  mean_fold_mae  mean_spearman_r  mean_late_err_pct
  pred_lgbm_rel4          0.0697            0.1048         0.0399           0.4994               21.5
pred_lgbm_roll30          0.0686            0.1088         0.0389           0.4825               21.4
 pred_lstm_seq30          0.0626            0.0972         0.0413           0.6497               45.8
```

## 2. Alarm Quality Per Bearing Run (Rule-Only Ablation + Hybrid ML Policies)
```
           model   run_id  total_cycles  first_alert_cycle  alert_lead_cycles  alert_lead_op_hrs  first_alarm_cycle  alarm_lead_cycles  alarm_lead_op_hrs  healthy_half_false_alarms  sufficient_lead_for_planned_swap
  pred_rule_only Test1_B3          2156               1829                326              54.33               2121                 34               5.67                          0                             False
  pred_rule_only Test1_B4          2156                405               1750             291.67               1627                528              88.00                          0                              True
  pred_rule_only Test2_B1           982                693                288              48.00                704                277              46.17                          0                              True
  pred_rule_only Test3_B3          6323               6161                161              26.83               6172                150              25.00                          0                              True
  pred_lgbm_rel4 Test1_B3          2156               1821                334              55.67               2121                 34               5.67                          0                             False
  pred_lgbm_rel4 Test1_B4          2156                 52               2103             350.50                903               1252             208.67                          2                              True
  pred_lgbm_rel4 Test2_B1           982                693                288              48.00                704                277              46.17                          0                              True
  pred_lgbm_rel4 Test3_B3          6323               6161                161              26.83               6172                150              25.00                          0                              True
pred_lgbm_roll30 Test1_B3          2156                919               1236             206.00               2121                 34               5.67                          0                             False
pred_lgbm_roll30 Test1_B4          2156                 73               2082             347.00               1080               1075             179.17                          0                              True
pred_lgbm_roll30 Test2_B1           982                693                288              48.00                704                277              46.17                          0                              True
pred_lgbm_roll30 Test3_B3          6323               6161                161              26.83               6172                150              25.00                          0                              True
 pred_lstm_seq30 Test1_B3          2156               1822                333              55.50               2021                134              22.33                          0                              True
 pred_lstm_seq30 Test1_B4          2156                405               1750             291.67               1627                528              88.00                          0                              True
 pred_lstm_seq30 Test2_B1           982                693                288              48.00                704                277              46.17                          0                              True
 pred_lstm_seq30 Test3_B3          6323               6161                161              26.83               6172                150              25.00                          0                              True
```

## 3. Simulated Policy Comparison (Base Downtime Cost 1.0x)
```
 downtime_mult                     policy  planned_swaps  emergency_failures  total_cost_assumed  cost_per_1k_cycles  wasted_life_pct
           1.0      PdM (pred_lstm_seq30)              4                   0             13800.0             1311.29              9.4
           1.0       PdM (pred_rule_only)              3                   1             24400.0             2289.15              8.2
           1.0     PdM (pred_lgbm_roll30)              3                   1             24400.0             2412.97             13.0
           1.0       PdM (pred_lgbm_rel4)              3                   1             24400.0             2455.96             14.5
           1.0 Fixed PM (every 2,000 cyc)              3                   1             24400.0             3494.70             39.9
           1.0 Fixed PM (every 1,500 cyc)              3                   1             24400.0             4450.93             52.8
           1.0       RTF (Run-to-Failure)              0                   4             56200.0             4837.74              0.0
           1.0 Fixed PM (every 3,000 cyc)              1                   3             45600.0             5497.95             28.6
           1.0 Fixed PM (every 2,500 cyc)              1                   3             45600.0             5850.65             32.9
           1.0 Fixed PM (every 1,000 cyc)              3                   1             24400.0             6127.57             65.7
```

## 4. Downtime-Cost Sensitivity (0.5x / 1.0x / 2.0x)
```
 downtime_mult                     policy  planned_swaps  emergency_failures  total_cost_assumed  cost_per_1k_cycles  wasted_life_pct
           0.5      PdM (pred_lstm_seq30)              4                   0              9000.0              855.19              9.4
           0.5       PdM (pred_rule_only)              3                   1             16000.0             1501.08              8.2
           0.5     PdM (pred_lgbm_roll30)              3                   1             16000.0             1582.28             13.0
           0.5       PdM (pred_lgbm_rel4)              3                   1             16000.0             1610.47             14.5
           0.5 Fixed PM (every 2,000 cyc)              3                   1             16000.0             2291.61             39.9
           0.5       RTF (Run-to-Failure)              0                   4             37000.0             3184.99              0.0
           1.0      PdM (pred_lstm_seq30)              4                   0             13800.0             1311.29              9.4
           1.0       PdM (pred_rule_only)              3                   1             24400.0             2289.15              8.2
           1.0     PdM (pred_lgbm_roll30)              3                   1             24400.0             2412.97             13.0
           1.0       PdM (pred_lgbm_rel4)              3                   1             24400.0             2455.96             14.5
           1.0 Fixed PM (every 2,000 cyc)              3                   1             24400.0             3494.70             39.9
           1.0       RTF (Run-to-Failure)              0                   4             56200.0             4837.74              0.0
           2.0      PdM (pred_lstm_seq30)              4                   0             23400.0             2223.49              9.4
           2.0       PdM (pred_rule_only)              3                   1             41200.0             3865.28              8.2
           2.0     PdM (pred_lgbm_roll30)              3                   1             41200.0             4074.37             13.0
           2.0       PdM (pred_lgbm_rel4)              3                   1             41200.0             4146.96             14.5
           2.0 Fixed PM (every 2,000 cyc)              3                   1             41200.0             5900.89             39.9
           2.0       RTF (Run-to-Failure)              0                   4             94600.0             8143.24              0.0
```

## 5. Honest Limitations
- Only 4 failed bearings across 3 test rigs at fixed 2,000 RPM / 6,000 lbs load.
- Timestamp gaps (overnight/weekend pauses) are excluded; operating hours multiply snapshot counts by nominal 10 min.
- Test1_B4 terminated when the shared shaft stopped for B3, not necessarily full functional collapse.
- Broadband scalar indicators (RMS, peak, kurtosis, crest factor) flag severity/impulsiveness, not exact race defect frequency.
- Hardware safety trips stay separate from this advisory pipeline.
- **Lead-time boundary note (`Test1_B3`):** `pred_lstm_seq30` alarms at 134 cycles lead vs. 34 cycles for `pred_rule_only`. Across all 4 runs, `pred_rule_only` reaches 4/4 planned swaps when `required_lead_time_cycles <= 34`, while `pred_lstm_seq30` reaches 4/4 up to `<= 134` cycles.