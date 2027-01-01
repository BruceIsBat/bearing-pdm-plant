"""Load frozen Kaggle artifacts with strict schema validation and warning-free JSON scaling."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


class JsonStandardScaler:
    """Portable, pickle-free equivalent of sklearn.preprocessing.StandardScaler."""

    def __init__(
        self,
        mean: List[float],
        scale: List[float],
        feature_names: Optional[List[str]] = None,
    ):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        if np.any(self.scale == 0):
            raise ValueError("JsonStandardScaler scale contains zero.")
        if self.mean.shape != self.scale.shape:
            raise ValueError(f"mean/scale shape mismatch: {self.mean.shape} vs {self.scale.shape}")
        self.feature_names = feature_names

    @classmethod
    def from_json(cls, path: str | Path) -> "JsonStandardScaler":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            mean=payload["mean"],
            scale=payload["scale"],
            feature_names=payload.get("feature_names"),
        )

    def transform(self, x: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = x.to_numpy(dtype=np.float64) if isinstance(x, pd.DataFrame) else np.asarray(x, dtype=np.float64)
        return (arr - self.mean) / self.scale


class RegularizedLSTM(nn.Module):
    """Matches notebook Cell 8/9/10 architecture exactly."""

    def __init__(self, in_dim: int, hidden: int = 16, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


class ModelBundle:
    def __init__(self, artifacts_dir: str | Path):
        self.dir = Path(artifacts_dir)
        self.schema = self._load_json("feature_schema.json")
        self.baseline_stats = self._load_json("baseline_stats.json")
        self.clip_bounds = self._load_json("clip_bounds_cap30.json")
        self.rul_cap = float(self.schema["rul_cap"])
        self.seq_len = int(self.schema["seq_len"])
        self.start_idx = int(self.schema["start_idx"])

        # Validate feature ordering contract
        expected_rel = ["rms_rel", "peak_rel", "kurtosis_rel", "crest_factor_rel"]
        assert self.schema["relative_features"] == expected_rel, (
            f"Unexpected relative_features: {self.schema['relative_features']}"
        )

        # Prefer warning-free JSON scaler; fall back to legacy joblib if JSON not exported yet
        scaler_json = self.dir / "scaler_cap30.json"
        scaler_joblib = self.dir / "scaler_cap30.joblib"
        if scaler_json.exists():
            self.scaler = JsonStandardScaler.from_json(scaler_json)
            if self.scaler.feature_names is not None:
                assert self.scaler.feature_names == expected_rel, (
                    f"Scaler feature order mismatch: {self.scaler.feature_names}"
                )
            self.scaler_source = scaler_json.name
        elif scaler_joblib.exists():
            import joblib
            warnings.warn(
                "Using legacy scaler_cap30.joblib. Run `uv run python scripts/export_scaler_json.py` "
                "once to convert it to scaler_cap30.json and eliminate pickle version warnings.",
                UserWarning,
                stacklevel=2,
            )
            self.scaler = joblib.load(scaler_joblib)
            self.scaler_source = scaler_joblib.name
        else:
            raise FileNotFoundError(
                f"Missing scaler artifact: expected {scaler_json} or {scaler_joblib}"
            )

        # Lazy LightGBM import
        import lightgbm as lgb
        self.lgbm_rel4 = lgb.Booster(model_file=str(self.dir / "lgbm_rel4_cap30.txt"))
        self.lgbm_roll30 = lgb.Booster(model_file=str(self.dir / "lgbm_roll30_cap30.txt"))

        # Load PyTorch LSTM on CPU for deterministic plant-floor inference
        arch = self.schema["lstm_arch"]
        self.lstm = RegularizedLSTM(
            in_dim=int(arch["in_dim"]),
            hidden=int(arch["hidden"]),
            dropout=float(arch["dropout"]),
        )
        state = torch.load(self.dir / "lstm_rul_cap30.pt", map_location="cpu", weights_only=True)
        self.lstm.load_state_dict(state)
        self.lstm.eval()

        self.uncertainty_hw = self._estimate_cv_uncertainty()

    def _load_json(self, filename: str) -> Dict:
        p = self.dir / filename
        if not p.exists():
            raise FileNotFoundError(f"Missing required artifact: {p}")
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def _estimate_cv_uncertainty(self) -> Dict[str, float]:
        """Derive symmetric 80%-residual half-widths from non-replay CV folds if available.

        Excludes replay_hold_out so test-set residuals never leak into replay uncertainty bands.
        """
        defaults = {
            "pred_lstm_seq30": 0.0626,
            "pred_lgbm_roll30": 0.0686,
            "pred_lgbm_rel4": 0.0697,
        }
        oof_path = self.dir / "oof_predictions.parquet"
        if not oof_path.exists():
            return defaults

        oof = pd.read_parquet(oof_path)
        replay_fold = self.schema.get("replay_hold_out")
        train_oof = oof[oof["test_set"] != replay_fold]
        if train_oof.empty:
            return defaults

        out: Dict[str, float] = {}
        for col in defaults:
            if col in train_oof.columns:
                abs_res = np.abs(train_oof[col].to_numpy() - train_oof["rul_capped"].to_numpy())
                out[col] = round(float(np.quantile(abs_res, 0.80)), 4)
            else:
                out[col] = defaults[col]
        return out

    def score_all(
        self,
        rel_clipped_row: np.ndarray,
        rolling_vec: np.ndarray,
        seq_unscaled: np.ndarray,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Score all three models on one active snapshot.

        Returns:
          (predictions_dict, latencies_ms_dict)
        """
        preds: Dict[str, float] = {}
        lat: Dict[str, float] = {}

        t0 = time.perf_counter()
        p_r4 = float(self.lgbm_rel4.predict(rel_clipped_row.reshape(1, -1))[0])
        lat["pred_lgbm_rel4"] = round((time.perf_counter() - t0) * 1000.0, 4)
        preds["pred_lgbm_rel4"] = float(np.clip(p_r4, 0.0, self.rul_cap))

        t0 = time.perf_counter()
        p_rr = float(self.lgbm_roll30.predict(rolling_vec.reshape(1, -1))[0])
        lat["pred_lgbm_roll30"] = round((time.perf_counter() - t0) * 1000.0, 4)
        preds["pred_lgbm_roll30"] = float(np.clip(p_rr, 0.0, self.rul_cap))

        t0 = time.perf_counter()
        if isinstance(self.scaler, JsonStandardScaler):
            seq_scaled = self.scaler.transform(seq_unscaled).astype(np.float32)
        else:
            seq_df = pd.DataFrame(seq_unscaled, columns=self.schema["relative_features"])
            seq_scaled = self.scaler.transform(seq_df).astype(np.float32)
        with torch.no_grad():
            x_t = torch.from_numpy(seq_scaled).unsqueeze(0)
            p_ls = float(self.lstm(x_t).item())
        lat["pred_lstm_seq30"] = round((time.perf_counter() - t0) * 1000.0, 4)
        preds["pred_lstm_seq30"] = float(np.clip(p_ls, 0.0, self.rul_cap))

        return preds, lat
