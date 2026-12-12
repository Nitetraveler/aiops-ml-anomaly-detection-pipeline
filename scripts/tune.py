"""Tune RandomForest, select threshold and evaluate on test."""

import json
import platform
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import (
    RandomizedSearchCV,
    TimeSeriesSplit,
)

from metricsad.data import load_csv, time_split
from metricsad.model import (
    best_f1_threshold,
    build_rf_pipeline,
    evaluate,
    split_xy,
)

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

df = load_csv("data/metrics.csv")

train, val, test = time_split(df)

X_tr, y_tr = split_xy(train)
X_val, y_val = split_xy(val)
X_te, y_te = split_xy(test)

param_dist = {
    "features__window": [6, 12, 24],
    "clf__n_estimators": [100, 200, 300],
    "clf__max_depth": [None, 8, 16],
    "clf__min_samples_leaf": [1, 3, 5],
    "clf__class_weight": [
        None,
        "balanced",
        "balanced_subsample",
    ],
}

# PART 1: randomized search with chronological folds
search = RandomizedSearchCV(
    build_rf_pipeline(),
    param_distributions=param_dist,
    n_iter=8,
    scoring="average_precision",
    cv=TimeSeriesSplit(n_splits=3),
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=True,
    error_score="raise",
)

print("========== HYPERPARAMETER SEARCH ==========")

search.fit(X_tr, y_tr)

print("Best parameters:", search.best_params_)
print(
    f"Best CV average precision: "
    f"{search.best_score_:.6f}"
)

best = search.best_estimator_

cv_results = pd.DataFrame(search.cv_results_)

cv_results.to_csv(
    "reports/cv_results.csv",
    index=False,
)

cv_summary = []

for _, row in cv_results.iterrows():
    cv_summary.append({
        "params": row["params"],
        "mean_test_score": float(row["mean_test_score"]),
        "std_test_score": float(row["std_test_score"]),
        "rank": int(row["rank_test_score"]),
        "mean_fit_time": float(row["mean_fit_time"]),
        "fold_scores": [
            float(row[f"split{i}_test_score"])
            for i in range(3)
        ],
    })

with open("reports/cv_summary.json", "w") as f:
    json.dump(cv_summary, f, indent=2)

print("PASS: All eight candidate results recorded")

# PART 2: select threshold exclusively on validation
val_scores = best.predict_proba(X_val)[:, 1]

thr, val_f1 = best_f1_threshold(
    y_val, val_scores
)

print(
    f"Chosen threshold: {thr:.6f} "
    f"(validation F1 {val_f1:.6f})"
)

test_scores = best.predict_proba(X_te)[:, 1]

val_m = evaluate(y_val, val_scores, thr)
test_m = evaluate(y_te, test_scores, thr)
default_m = evaluate(y_te, test_scores, 0.5)

print("\n========== ACTUAL MODEL PERFORMANCE ==========")

table = pd.DataFrame({
    "val@thr": val_m,
    "test@thr": test_m,
    "test@0.5": default_m,
}).T

print(table.round(6).to_string())

print("\n========== GENERATE PRECISION-RECALL PLOT ==========")

p, r, _ = precision_recall_curve(
    y_te, test_scores
)

fig, ax = plt.subplots(figsize=(6, 5))

ax.plot(
    r,
    p,
    label=f"RF (AP={test_m['average_precision']:.3f})",
)

ax.scatter(
    [test_m["recall"]],
    [test_m["precision"]],
    color="red",
    zorder=3,
    label=f"threshold={thr:.2f}",
)

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Test PR curve")
ax.legend()

fig.tight_layout()
fig.savefig("reports/pr_curve.png", dpi=100)
plt.close(fig)

print("PASS: Test precision-recall plot generated")

print("\n========== GENERATE HOST TIMELINE ==========")

mask = (test["host"] == "web-01").to_numpy()
h = test[mask]

fig, axes = plt.subplots(
    3, 1,
    figsize=(12, 7),
    sharex=True,
)

axes[0].plot(
    h["timestamp"],
    h["cpu"],
    lw=0.7,
)

axes[0].set_ylabel("cpu %")

axes[1].plot(
    h["timestamp"],
    h["latency"],
    lw=0.7,
)

axes[1].set_ylabel("latency ms")

axes[2].plot(
    h["timestamp"],
    test_scores[mask],
    lw=0.7,
    label="score",
)

axes[2].axhline(
    thr,
    color="red",
    ls="--",
    label="threshold",
)

axes[2].fill_between(
    h["timestamp"],
    0,
    h["label"],
    color="orange",
    alpha=0.3,
    step="mid",
    label="true anomaly",
)

axes[2].set_ylabel("anomaly score")
axes[2].legend(loc="upper right")

fig.suptitle("web-01 test period")
fig.tight_layout()

fig.savefig(
    "reports/timeline_web-01.png",
    dpi=100,
)

plt.close(fig)

print("PASS: Host timeline generated")

# PART 3: persist the tuned pipeline
joblib.dump(
    best,
    "models/model.joblib",
    compress=3,
)

meta = {
    "author": "Tariq Hussain",
    "model": "RandomForest pipeline",
    "threshold": thr,
    "best_params": {
        k: (
            v if v is None or isinstance(
                v, (int, float, str)
            ) else str(v)
        )
        for k, v in search.best_params_.items()
    },
    "cv_average_precision": float(search.best_score_),
    "validation": val_m,
    "test": test_m,
    "train_period": [
        str(train.timestamp.min()),
        str(train.timestamp.max()),
    ],
    "feature_names": list(
        best[0].get_feature_names_out()
    ),
    "versions": {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    },
}

with open("models/model_meta.json", "w") as f:
    json.dump(meta, f, indent=2)

with open("reports/metrics.json", "w") as f:
    json.dump({
        "validation": val_m,
        "test": test_m,
        "test_default_0.5": default_m,
        "best_params": meta["best_params"],
        "threshold": thr,
        "cv_average_precision": meta["cv_average_precision"],
    }, f, indent=2)

predictions = test.copy()

predictions["anomaly_score"] = test_scores
predictions["is_anomaly"] = (
    test_scores >= thr
).astype(int)

predictions.to_csv(
    "reports/test_predictions.csv",
    index=False,
)

print("PASS: Full test predictions saved")
print("saved models/model.joblib and models/model_meta.json")
print("TUNING EXECUTION: PASS")
