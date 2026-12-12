"""Validated command-line scoring for persisted metricsad models."""

import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn

from metricsad.data import METRICS

REQUIRED = ["timestamp", "host", *METRICS]


def error(message):
    print(f"ERROR: {message}", file=sys.stderr)
    return 2


def main(argv=None):
    p = argparse.ArgumentParser(
        description="Score server metrics for anomalies"
    )

    p.add_argument(
        "--model", default="models/model.joblib"
    )

    p.add_argument(
        "--meta", default="models/model_meta.json"
    )

    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)

    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="override the tuned threshold",
    )

    a = p.parse_args(argv)

    try:
        with open(a.meta) as f:
            meta = json.load(f)
    except (OSError, ValueError) as exc:
        return error(f"cannot read model metadata: {exc}")

    trained_with = meta.get(
        "versions", {}
    ).get("sklearn")

    if trained_with and trained_with != sklearn.__version__:
        print(
            f"WARNING: model trained with scikit-learn "
            f"{trained_with}, running {sklearn.__version__}",
            file=sys.stderr,
        )

    try:
        df = pd.read_csv(a.input)
    except (OSError, ValueError) as exc:
        return error(f"cannot read input CSV: {exc}")

    missing = [
        c for c in REQUIRED
        if c not in df.columns
    ]

    if missing:
        return error(
            f"input is missing required columns: {missing}"
        )

    if df.empty:
        return error("input contains no metric records")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    if df["timestamp"].isna().any():
        return error("input contains invalid timestamps")

    if df["host"].isna().any():
        return error("input contains missing host values")

    df["host"] = df["host"].astype(str).str.strip()

    if df["host"].eq("").any():
        return error("input contains empty host values")

    if df[METRICS].isna().any().any():
        return error("input contains missing metric values")

    for metric in METRICS:
        df[metric] = pd.to_numeric(
            df[metric], errors="coerce"
        )

    if not np.isfinite(
        df[METRICS].to_numpy(dtype=float)
    ).all():
        return error(
            "input contains nonnumeric or nonfinite metric values"
        )

    if df.duplicated(["timestamp", "host"]).any():
        return error("duplicate host/timestamp records")

    try:
        thr = (
            a.threshold
            if a.threshold is not None
            else float(meta["threshold"])
        )
    except (KeyError, TypeError, ValueError):
        return error("invalid threshold metadata")

    if not np.isfinite(thr) or not 0 <= thr <= 1:
        return error("threshold must be between 0 and 1")

    # Load only trusted, locally generated joblib artifacts.
    pipe = joblib.load(a.model)

    # Deterministic RandomForest inference avoids changes
    # in floating-point accumulation order across threads.
    # This changes only the in-memory inference configuration.
    if "n_jobs" in pipe[-1].get_params(deep=False):
        pipe[-1].set_params(n_jobs=1)

    X = df.drop(columns=["label"], errors="ignore")

    scores = pipe.predict_proba(X)[:, 1]

    # Preserve precision to avoid threshold rounding errors.
    df["anomaly_score"] = scores
    df["is_anomaly"] = (scores >= thr).astype(int)

    df.to_csv(a.output, index=False)

    print(
        f"scored {len(df)} rows, "
        f"threshold {thr:.6f}, "
        f"flagged {int(df['is_anomaly'].sum())} "
        f"rows -> {a.output}"
    )

    print(
        df.groupby("host")["is_anomaly"]
        .sum().to_string()
    )

    if "label" in df.columns:
        tp = int(
            ((df.label == 1) &
             (df.is_anomaly == 1)).sum()
        )

        prec = tp / max(
            int(df.is_anomaly.sum()), 1
        )

        rec = tp / max(
            int(df.label.sum()), 1
        )

        print(
            f"labels present: "
            f"precision={prec:.3f} "
            f"recall={rec:.3f}"
        )

    return 0
