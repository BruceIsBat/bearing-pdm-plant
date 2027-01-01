"""One-time converter: artifacts/scaler_cap30.joblib -> artifacts/scaler_cap30.json.

Removes cross-version scikit-learn pickle warnings (InconsistentVersionWarning)
during local replay without retraining on Kaggle.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def export_scaler_to_json(
    artifacts_dir: str | Path = "artifacts",
    joblib_name: str = "scaler_cap30.joblib",
    json_name: str = "scaler_cap30.json",
) -> Path:
    art = Path(artifacts_dir)
    src = art / joblib_name
    dst = art / json_name
    if not src.exists():
        raise FileNotFoundError(f"Missing scaler joblib: {src}")

    scaler = joblib.load(src)
    feature_names = (
        [str(c) for c in scaler.feature_names_in_]
        if hasattr(scaler, "feature_names_in_")
        else None
    )
    payload = {
        "feature_names": feature_names,
        "mean": [float(x) for x in scaler.mean_],
        "scale": [float(x) for x in scaler.scale_],
        "n_features_in": int(scaler.n_features_in_),
    }

    # Verify exact numerical parity on a synthetic probe matrix
    rng = np.random.default_rng(0)
    probe = rng.normal(loc=1.2, scale=0.6, size=(25, payload["n_features_in"]))
    if feature_names is not None:
        probe_in = pd.DataFrame(probe, columns=feature_names)
    else:
        probe_in = probe
    ref = scaler.transform(probe_in)
    arr_out = (probe - np.asarray(payload["mean"], dtype=np.float64)) / np.asarray(
        payload["scale"], dtype=np.float64
    )
    max_diff = float(np.max(np.abs(ref - arr_out)))
    if max_diff >= 1e-7:
        raise ValueError(f"Parity check failed: max_diff={max_diff:.2e}")

    with open(dst, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {dst} | n_features={payload['n_features_in']} | max_abs_diff={max_diff:.2e}")
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert StandardScaler joblib to portable JSON")
    ap.add_argument("--artifacts-dir", default="artifacts")
    args = ap.parse_args()
    export_scaler_to_json(args.artifacts_dir)


if __name__ == "__main__":
    main()
