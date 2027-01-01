"""ISO 13374 Blocks DA (Data Acquisition) & DM (Data Manipulation).

Provides:
  - Time-domain vibration features (RMS, peak, kurtosis, crest factor)
  - Run-state gating & sensor quality flags (stopped shaft, NaN, clipping)
  - Standardized DA message envelope
  - CausalFeatureState: streaming per-bearing baseline normalization, clipping,
    rolling statistics, and scaled sequence buffer with zero future leakage.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numpy as np


RAW_FEATURES = ["rms", "peak", "kurtosis", "crest_factor"]
REL_FEATURES = [f"{c}_rel" for c in RAW_FEATURES]


def compute_time_features(sig: np.ndarray) -> Dict[str, float]:
    """Compute centered time-domain vibration indicators from a 1-D waveform."""
    sig_c = sig - np.mean(sig)
    m2 = float(np.mean(sig_c * sig_c))
    rms = float(math.sqrt(m2))
    peak = float(np.max(np.abs(sig_c)))
    kurtosis_val = float(np.mean(sig_c ** 4) / (m2 * m2)) if m2 > 0 else 0.0
    crest_factor = float(peak / max(rms, 1e-6))
    return {
        "rms": rms,
        "peak": peak,
        "kurtosis": kurtosis_val,
        "crest_factor": crest_factor,
    }


def validate_and_gate(
    raw: Dict[str, float],
    shutdown_rms_threshold: float = 0.01,
    sensor_clip_peak_threshold: float = 4.90,
) -> Tuple[bool, List[str]]:
    """Run-state gating and basic data-quality checks.

    Returns:
      (is_valid_active, quality_flags)
    """
    flags: List[str] = []
    for k in ("rms", "peak", "kurtosis"):
        val = raw.get(k)
        if val is None or not np.isfinite(val):
            return False, ["BAD_VALUE_NAN"]
    if raw["rms"] < 0 or raw["peak"] < 0:
        return False, ["BAD_VALUE_NEGATIVE"]
    if raw["rms"] < shutdown_rms_threshold:
        return False, ["SHUTDOWN_STOPPED"]
    if raw["peak"] >= sensor_clip_peak_threshold:
        flags.append("SENSOR_CLIPPED")
    if not flags:
        flags.append("OK")
    return True, flags


def build_da_envelope(
    asset_meta: Dict,
    run_id: str,
    timestamp: str,
    cycle_idx: int,
    raw: Dict[str, float],
    quality_flags: List[str],
    equipment_cfg: Dict,
) -> Dict:
    """Create a structured ISO 13374-style Data Acquisition message envelope."""
    return {
        "asset_id": asset_meta["asset_id"],
        "bearing_id": asset_meta["bearing_id"],
        "run_id": run_id,
        "test_set": asset_meta["test_set"],
        "sensor_channel": asset_meta["sensor_channel"],
        "timestamp": str(timestamp),
        "cycle_idx": int(cycle_idx),
        "rpm": equipment_cfg["nominal_rpm"],
        "load_lbs": equipment_cfg["nominal_radial_load_lbs"],
        "sampling_rate_hz": equipment_cfg["sampling_rate_hz"],
        "rms": float(raw["rms"]),
        "peak": float(raw["peak"]),
        "kurtosis": float(raw["kurtosis"]),
        "crest_factor": float(raw.get("crest_factor", raw["peak"] / max(raw["rms"], 1e-6))),
        "quality_flags": quality_flags,
    }


@dataclass
class ProcessedFeatures:
    rel_unclipped: Dict[str, float]
    rel_clipped: Dict[str, float]
    rolling_vector: Optional[np.ndarray]  # shape (12,) matching feature_schema rolling_features
    seq_array: Optional[np.ndarray]       # shape (seq_len, 4) unscaled clipped rel features
    ready_for_scoring: bool
    drift_warning: bool


class CausalFeatureState:
    """Stateful single-bearing streaming feature builder (zero future leakage)."""

    def __init__(
        self,
        baseline_medians: Dict[str, float],
        clip_lo: Dict[str, float],
        clip_hi: Dict[str, float],
        seq_len: int = 30,
        start_idx: int = 50,
        drift_rms_band: Tuple[float, float] = (0.65, 1.35),
        drift_min_cycles: int = 30,
    ):
        self.baseline = {k: max(float(v), 1e-6) for k, v in baseline_medians.items()}
        self.clip_lo = {k: float(v) for k, v in clip_lo.items()}
        self.clip_hi = {k: float(v) for k, v in clip_hi.items()}
        self.seq_len = int(seq_len)
        self.start_idx = int(start_idx)
        self.drift_lo, self.drift_hi = drift_rms_band
        self.drift_min_cycles = int(drift_min_cycles)

        self.window: deque[List[float]] = deque(maxlen=self.seq_len)
        self.early_rms_rel: List[float] = []
        self.active_count = 0

    def update(self, raw: Dict[str, float], cycle_idx: int) -> ProcessedFeatures:
        cf = raw.get("crest_factor", raw["peak"] / max(raw["rms"], 1e-6))
        raw_full = {
            "rms": float(raw["rms"]),
            "peak": float(raw["peak"]),
            "kurtosis": float(raw["kurtosis"]),
            "crest_factor": float(cf),
        }

        rel_unclipped: Dict[str, float] = {}
        rel_clipped: Dict[str, float] = {}
        clipped_row: List[float] = []

        for c in RAW_FEATURES:
            rc = f"{c}_rel"
            val = raw_full[c] / self.baseline[c]
            rel_unclipped[rc] = float(val)
            c_val = float(np.clip(val, self.clip_lo[rc], self.clip_hi[rc]))
            rel_clipped[rc] = c_val
            clipped_row.append(c_val)

        self.window.append(clipped_row)
        self.active_count += 1

        # Track early-life baseline sanity for drift detection (cycles start_idx .. start_idx + drift_min_cycles)
        drift_warning = False
        if self.start_idx <= cycle_idx < self.start_idx + self.drift_min_cycles:
            self.early_rms_rel.append(rel_unclipped["rms_rel"])
        if len(self.early_rms_rel) >= self.drift_min_cycles:
            med_early = float(np.median(self.early_rms_rel))
            drift_warning = not (self.drift_lo <= med_early <= self.drift_hi)

        ready = len(self.window) == self.seq_len and cycle_idx >= self.start_idx
        if ready:
            arr = np.asarray(self.window, dtype=np.float32)  # (seq_len, 4)
            # Build [rel_4, c0_rm, c0_rs, c1_rm, c1_rs, ...] matching Notebook Cell 8/9/10 order
            roll_feats: List[float] = list(clipped_row)
            for j in range(len(RAW_FEATURES)):
                col_vals = arr[:, j]
                roll_feats.append(float(np.mean(col_vals)))
                roll_feats.append(float(np.std(col_vals, ddof=0)))
            rolling_vec = np.asarray(roll_feats, dtype=np.float32)
        else:
            arr = None
            rolling_vec = None

        return ProcessedFeatures(
            rel_unclipped=rel_unclipped,
            rel_clipped=rel_clipped,
            rolling_vector=rolling_vec,
            seq_array=arr,
            ready_for_scoring=ready,
            drift_warning=drift_warning,
        )
