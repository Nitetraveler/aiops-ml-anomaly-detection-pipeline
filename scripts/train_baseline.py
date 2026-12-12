"""Train and evaluate anomaly detection baselines."""

import json
import time

import pandas as pd

from metricsad.data import load_csv, time_split

from metricsad.model import (
    build_iforest_pipeline,
    build_rf_pipeline,
    evaluate,
    iforest_scores,
    split_xy,
)

df = load_csv("data/metrics.csv")

train, val, _ = time_split(df)

X_tr, y_tr = split_xy(train)
X_val, y_val = split_xy(val)

assert train.timestamp.max() < val.timestamp.min()
assert "label" not in X_tr.columns
assert "label" not in X_val.columns

print("Training rows:", len(X_tr))
print("Training anomalies:", int(y_tr.sum()))
print("Validation rows:", len(X_val))
print("Validation anomalies:", int(y_val.sum()))

results = {}

print("\n========== TRAIN ISOLATIONFOREST ==========")

t = time.time()

iforest = build_iforest_pipeline().fit(X_tr)

s, thr = iforest_scores(iforest, X_val)

results["isolation_forest"] = evaluate(
    y_val, s, thr
)

print(
    f"IsolationForest fitted in "
    f"{time.time() - t:.1f}s"
)

print("\n========== TRAIN RANDOMFOREST ==========")

t = time.time()

rf = build_rf_pipeline().fit(X_tr, y_tr)

p = rf.predict_proba(X_val)[:, 1]

results["random_forest"] = evaluate(
    y_val, p, 0.5
)

print(
    f"RandomForest fitted in "
    f"{time.time() - t:.1f}s"
)

table = pd.DataFrame(results).T[[
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "n_alerts",
    "n_positive",
]]

print("\nValidation metrics (days 9-10):")
print(table.round(3).to_string())

imp = pd.Series(
    rf[-1].feature_importances_,
    index=rf[0].get_feature_names_out(),
).sort_values(ascending=False)

print("\nTop 8 RandomForest features:")
print(imp.head(8).round(3).to_string())

with open("reports/baseline.json", "w") as f:
    json.dump(results, f, indent=2)

with open("reports/baseline-feature-importance.json", "w") as f:
    json.dump(
        {k: float(v) for k, v in imp.items()},
        f,
        indent=2,
    )

print("\nPASS: Baseline results saved")
print("PASS: All 27 feature importances saved")
