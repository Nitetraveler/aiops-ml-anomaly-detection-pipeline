"""Drift-aware anomaly detection and retraining gate."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

from metricsad.data import (
    METRICS,
    generate,
    load_csv,
    time_split,
)


PSI_THRESHOLD = 0.2


def population_stability_index(
    reference,
    recent,
    bins=10,
    epsilon=1e-6,
):
    reference = np.asarray(reference, dtype=float)
    recent = np.asarray(recent, dtype=float)

    if not len(reference) or not len(recent):
        raise ValueError("PSI inputs must not be empty")

    if not (
        np.isfinite(reference).all()
        and np.isfinite(recent).all()
    ):
        raise ValueError("PSI inputs must be finite")

    if bins < 2 or epsilon <= 0:
        raise ValueError("Invalid PSI configuration")

    quantiles = np.quantile(
        reference,
        np.linspace(0, 1, bins + 1),
    )

    edges = np.unique(quantiles)

    if len(edges) < 2:
        value = edges[0]
        edges = np.array([
            -np.inf,
            value,
            np.nextafter(value, np.inf),
            np.inf,
        ])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    expected, _ = np.histogram(
        reference, bins=edges
    )

    actual, _ = np.histogram(
        recent, bins=edges
    )

    assert expected.sum() == len(reference)
    assert actual.sum() == len(recent)

    expected = expected.astype(float)
    actual = actual.astype(float)

    expected /= expected.sum()
    actual /= actual.sum()

    expected = np.maximum(expected, epsilon)
    actual = np.maximum(actual, epsilon)

    expected /= expected.sum()
    actual /= actual.sum()

    psi = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    return float(psi)


def calculate_drift(reference, recent):
    results = {}

    for metric in METRICS:
        ref = reference[metric].to_numpy()
        cur = recent[metric].to_numpy()

        ks = ks_2samp(ref, cur)

        psi = population_stability_index(
            ref, cur, bins=10
        )

        results[metric] = {
            "ks_statistic": float(ks.statistic),
            "ks_pvalue": float(ks.pvalue),
            "psi": psi,
            "reference_mean": float(ref.mean()),
            "recent_mean": float(cur.mean()),
            "drift_detected": bool(
                psi > PSI_THRESHOLD
            ),
        }

    return results


def gate_failed(results):
    return any(
        m["psi"] > PSI_THRESHOLD
        for m in results.values()
    )


def make_drifted_week():
    df = generate(
        days=7,
        seed=99,
        start="2024-03-01",
    )

    df["net"] *= 1.6
    df["cpu"] += 10

    return df


def score_week(model, df, threshold):
    X = df.drop(
        columns=["label"], errors="ignore"
    )

    scores = model.predict_proba(X)[:, 1]

    predicted = (scores >= threshold).astype(int)

    result = {
        "rows": len(df),
        "alerts": int(predicted.sum()),
        "alert_rate": float(predicted.mean()),
    }

    if "label" in df.columns:
        y = df.label.to_numpy()

        result.update({
            "actual_anomalies": int(y.sum()),
            "true_positives": int(
                ((y == 1) & (predicted == 1)).sum()
            ),
            "false_positives": int(
                ((y == 0) & (predicted == 1)).sum()
            ),
            "false_negatives": int(
                ((y == 1) & (predicted == 0)).sum()
            ),
            "true_negatives": int(
                ((y == 0) & (predicted == 0)).sum()
            ),
        })

    return result



def retrain_candidate(champion, recent, meta):
    from metricsad.model import (
        build_rf_pipeline,
        split_xy,
        best_f1_threshold,
        evaluate,
    )

    if "label" not in recent.columns:
        raise ValueError("Retraining requires labelled data")

    recent = recent.sort_values(
        ["timestamp", "host"]
    ).reset_index(drop=True)

    dates = pd.to_datetime(recent.timestamp).dt.normalize()
    days = pd.DatetimeIndex(dates.unique()).sort_values()

    if len(days) < 3:
        raise ValueError("At least three days required")

    i = max(1, int(len(days) * 0.6))
    j = max(i + 1, int(len(days) * 0.8))

    train = recent.loc[dates < days[i]].copy()
    val = recent.loc[
        (dates >= days[i]) & (dates < days[j])
    ].copy()
    test = recent.loc[dates >= days[j]].copy()

    assert train.timestamp.max() < val.timestamp.min()
    assert val.timestamp.max() < test.timestamp.min()

    for partition in (train, val, test):
        assert set(partition.label.unique()) == {0, 1}

    X_tr, y_tr = split_xy(train)
    X_val, y_val = split_xy(val)
    X_te, y_te = split_xy(test)

    candidate = build_rf_pipeline().set_params(
        **meta["best_params"]
    )

    print("Fitting candidate on recent training data...")

    candidate.fit(X_tr, y_tr)

    candidate[-1].set_params(n_jobs=1)

    val_scores = candidate.predict_proba(X_val)[:, 1]

    threshold, val_f1 = best_f1_threshold(
        y_val, val_scores
    )

    candidate_scores = candidate.predict_proba(X_te)[:, 1]
    champion_scores = champion.predict_proba(X_te)[:, 1]

    champion_metrics = evaluate(
        y_te, champion_scores, float(meta["threshold"])
    )

    candidate_metrics = evaluate(
        y_te, candidate_scores, threshold
    )

    summary = {
        "author": "Tariq Hussain",
        "candidate_version": "0.1.0-drift-candidate",
        "best_params": meta["best_params"],
        "training_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "training_end": str(train.timestamp.max()),
        "validation_start": str(val.timestamp.min()),
        "validation_end": str(val.timestamp.max()),
        "test_start": str(test.timestamp.min()),
        "candidate_threshold": threshold,
        "candidate_validation_f1": val_f1,
        "champion": champion_metrics,
        "candidate": candidate_metrics,
        "automatic_promotion": False,
        "champion_replaced": False,
    }

    joblib.dump(
        candidate,
        "models/drift_candidate.joblib",
        compress=3,
    )

    candidate_meta = {
        "author": "Tariq Hussain",
        "threshold": threshold,
        "versions": meta["versions"],
        "best_params": meta["best_params"],
        "feature_names": meta["feature_names"],
        "status": "candidate_not_promoted",
        "validation": evaluate(
            y_val, val_scores, threshold
        ),
        "test": candidate_metrics,
    }

    Path("models/drift_candidate_meta.json").write_text(
        json.dumps(candidate_meta, indent=2) + "\n"
    )

    Path("reports/retraining-comparison.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    output = test[["timestamp", "host", "label"]].copy()

    output["champion_score"] = champion_scores
    output["candidate_score"] = candidate_scores

    output["champion_prediction"] = (
        champion_scores >= float(meta["threshold"])
    ).astype(int)

    output["candidate_prediction"] = (
        candidate_scores >= threshold
    ).astype(int)

    output.to_csv(
        "reports/retraining-predictions.csv",
        index=False,
    )

    print("Recent training rows:", len(train))
    print("Recent validation rows:", len(val))
    print("Recent test rows:", len(test))

    print("Candidate threshold:", threshold)

    print(pd.DataFrame({
        "champion": champion_metrics,
        "candidate": candidate_metrics,
    }).T.to_string())

    print("RETRAINING CANDIDATE CREATED")
    print("CHAMPION NOT REPLACED")

    return summary


def main(argv=None):
    p = argparse.ArgumentParser(
        description="PSI and KS drift detection"
    )

    p.add_argument("--input", default=None)
    p.add_argument("--retrain", action="store_true")
    p.add_argument(
        "--output", default="reports/drift.json"
    )

    args = p.parse_args(argv)

    original = load_csv("data/metrics.csv")
    reference, _, _ = time_split(original)

    undrifted = load_csv("data/new_week.csv")

    if args.input:
        recent = load_csv(args.input)
    else:
        recent = make_drifted_week()

        recent.to_csv(
            "data/drifted_week.csv",
            index=False,
        )

    assert len(reference) == 13824
    assert len(recent) > 0

    clean_results = calculate_drift(
        reference, undrifted
    )

    recent_results = calculate_drift(
        reference, recent
    )

    model = joblib.load("models/model.joblib")

    # Use verified deterministic inference.
    model[-1].set_params(n_jobs=1)

    meta = json.loads(
        Path("models/model_meta.json").read_text()
    )

    threshold = float(meta["threshold"])

    clean_score = score_week(
        model, undrifted, threshold
    )

    recent_score = score_week(
        model, recent, threshold
    )

    failed = gate_failed(recent_results)

    report = {
        "author": "Tariq Hussain",
        "reference_rows": len(reference),
        "psi_threshold": PSI_THRESHOLD,
        "requested_quantile_bins": 10,
        "model_threshold": threshold,
        "input": args.input or "generated_drifted_week",
        "undrifted": {
            "metrics": clean_results,
            "scoring": clean_score,
            "retraining_required": gate_failed(
                clean_results
            ),
        },
        "recent": {
            "metrics": recent_results,
            "scoring": recent_score,
        },
        "drifted_metrics": [
            name
            for name, m in recent_results.items()
            if m["drift_detected"]
        ],
        "alert_rate_difference": (
            recent_score["alert_rate"]
            - clean_score["alert_rate"]
        ),
        "retraining_required": failed,
        "gate_exit_code": int(failed),
    }

    if args.retrain:
        report["retraining"] = retrain_candidate(
            model, recent, meta
        )

    Path(args.output).write_text(
        json.dumps(report, indent=2) + "\n"
    )

    print("========== DRIFT METRICS ==========")

    for metric in METRICS:
        clean = clean_results[metric]
        cur = recent_results[metric]

        print(
            f"{metric}: "
            f"undrifted_PSI={clean['psi']:.6f}, "
            f"recent_PSI={cur['psi']:.6f}, "
            f"KS={cur['ks_statistic']:.6f}, "
            f"p={cur['ks_pvalue']:.6g}"
        )

    print("\n========== ALERT RATE COMPARISON ==========")

    for name, scoring in (
        ("undrifted", clean_score),
        ("recent", recent_score),
    ):
        print(
            name,
            json.dumps(scoring, sort_keys=True),
        )

    print(
        "Undrifted gate:",
        "FAIL" if gate_failed(clean_results) else "PASS",
    )

    print("Drifted metrics:", report["drifted_metrics"])

    print(
        "Retraining required:",
        failed,
    )

    print("DRIFT REPORT WRITTEN:", args.output)
    print("Gate exit code:", int(failed))

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
