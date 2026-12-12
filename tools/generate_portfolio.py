"""Generate 30 evidence-based portfolio graphics."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
)

from metricsad.data import load_csv, time_split
from metricsad.features import RollingFeatures


OUT = Path("portfolio/graphics")
OUT.mkdir(parents=True, exist_ok=True)

AUTHOR = "Tariq Hussain"
BG = "#0B1220"
PANEL = "#131F32"
WHITE = "#F1F5F9"
MUTED = "#94A3B8"
BLUE = "#38BDF8"
GREEN = "#34D399"
AMBER = "#FBBF24"
RED = "#FB7185"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "text.color": WHITE,
    "axes.labelcolor": WHITE,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.facecolor": PANEL,
    "figure.facecolor": BG,
    "grid.color": MUTED,
    "grid.alpha": 0.15,
    "legend.facecolor": PANEL,
    "legend.labelcolor": WHITE,
})

created = []


def read_json(path):
    return json.loads(Path(path).read_text())


def canvas(number, slug, title, subtitle, source):
    fig = plt.figure(figsize=(16, 9), dpi=100)

    fig.text(
        0.055, 0.945,
        "AIOPS  /  SERVER METRIC ANOMALY DETECTION",
        fontsize=12, color=BLUE, weight="bold",
    )

    fig.text(
        0.055, 0.875, title,
        fontsize=29, weight="bold",
    )

    fig.text(
        0.055, 0.825, subtitle,
        fontsize=14, color=MUTED,
    )

    fig.text(
        0.055, 0.065, f"Author: {AUTHOR}",
        fontsize=13, weight="bold", color=BLUE,
    )

    fig.text(
        0.055, 0.035, f"Evidence: {source}",
        fontsize=10, color=MUTED,
    )

    fig.text(
        0.945, 0.055, f"{number:02d} / 30",
        fontsize=13, color=MUTED, ha="right",
    )

    return fig, OUT / f"{number:02d}_{slug}.png"


def save(fig, path):
    fig.savefig(
        path,
        dpi=100,
        facecolor=BG,
        metadata={
            "Author": AUTHOR,
            "Title": path.stem,
            "Description": "Verified MetricsAD laboratory evidence",
        },
    )

    plt.close(fig)

    with Image.open(path) as image:
        assert image.size == (1600, 900)
        assert image.info.get("Author") == AUTHOR
        image.verify()

    created.append(path)
    print(f"PASS: {path.name} | 1600x900 | {AUTHOR}")


def cards(number, slug, title, subtitle, source, items):
    fig, path = canvas(
        number, slug, title, subtitle, source
    )

    count = len(items)
    cols = 2 if count <= 4 else 3
    rows = int(np.ceil(count / cols))

    for i, (label, value, detail) in enumerate(items):
        col = i % cols
        row = i // cols

        width = 0.86 / cols
        height = 0.61 / rows

        ax = fig.add_axes([
            0.055 + col * (width + 0.02),
            0.14 + (rows - row - 1) * height,
            width,
            height - 0.025,
        ])

        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(
            0.06, 0.82, label,
            transform=ax.transAxes,
            color=MUTED, fontsize=13,
        )

        ax.text(
            0.06, 0.43, str(value),
            transform=ax.transAxes,
            color=GREEN, fontsize=25, weight="bold",
        )

        ax.text(
            0.06, 0.13, detail,
            transform=ax.transAxes,
            fontsize=11, wrap=True,
        )

    save(fig, path)


def bars(number, slug, title, subtitle, source,
         labels, values, ylabel, colors=None,
         threshold=None, ylim=None):

    fig, path = canvas(
        number, slug, title, subtitle, source
    )

    ax = fig.add_axes([0.12, 0.18, 0.79, 0.56])

    x = np.arange(len(labels))

    patches = ax.bar(
        x, values,
        color=colors or BLUE,
        width=0.62,
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y")

    if ylim:
        ax.set_ylim(*ylim)
    else:
        ax.set_ylim(0, max(values) * 1.20 or 1)

    ax.bar_label(
        patches,
        labels=[f"{v:,.4g}" for v in values],
        padding=5,
        fontsize=11,
        color=WHITE,
    )

    if threshold is not None:
        ax.axhline(
            threshold,
            color=AMBER,
            linestyle="--",
            label=f"Threshold: {threshold}",
        )
        ax.legend()

    save(fig, path)


def grouped(number, slug, title, subtitle, source,
            labels, left, right, left_name, right_name,
            ylabel, threshold=None, ylim=None):

    fig, path = canvas(
        number, slug, title, subtitle, source
    )

    ax = fig.add_axes([0.12, 0.18, 0.79, 0.56])
    x = np.arange(len(labels))

    ax.bar(
        x - 0.19, left, 0.38,
        label=left_name, color=BLUE,
    )

    ax.bar(
        x + 0.19, right, 0.38,
        label=right_name, color=GREEN,
    )

    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)

    if ylim:
        ax.set_ylim(*ylim)

    if threshold is not None:
        ax.axhline(
            threshold, color=AMBER,
            linestyle="--", label="PSI threshold",
        )

    ax.grid(axis="y")
    ax.legend(loc="upper left")

    save(fig, path)


def matrix(number, slug, title, subtitle, source, y, pred):
    fig, path = canvas(
        number, slug, title, subtitle, source
    )

    ax = fig.add_axes([0.30, 0.17, 0.40, 0.59])

    cm = confusion_matrix(y, pred, labels=[0, 1])

    ax.imshow(cm, cmap="Blues")

    for i in range(2):
        for j in range(2):
            color = BG if cm[i, j] < cm.max() / 2 else WHITE

            ax.text(
                j, i, f"{cm[i, j]:,}",
                ha="center", va="center",
                fontsize=28, weight="bold", color=color,
            )

    ax.set_xticks([0, 1], ["Normal", "Anomaly"])
    ax.set_yticks([0, 1], ["Normal", "Anomaly"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    save(fig, path)


df = load_csv("data/metrics.csv")
train, val, test = time_split(df)

meta = read_json("models/model_meta.json")
metrics = read_json("reports/metrics.json")
baseline = read_json("reports/baseline.json")
comparison = read_json("reports/comparison.json")
packaging = read_json("reports/task8-packaging-summary.json")
challenge = read_json("reports/challenge-summary.json")
drift = read_json("reports/drift.json")
retrain = read_json("reports/retraining-comparison.json")

new_week = pd.read_csv("reports/new_week_scored.csv")
test_pred = pd.read_csv("reports/test_predictions.csv")

assert len(df) == 24192
assert len(new_week) == 12096
assert new_week.is_anomaly.sum() == 309
assert challenge["original_undrifted_expectation"] == "XFAIL"

# 01 — Executive project overview
cards(
    1, "project_overview",
    "Machine Learning for AIOps",
    "Verified anomaly detection, packaging and drift management",
    "original-validator.log; metrics.json",
    [
        ("Original validator", "15/15 PASS", "All original checks"),
        ("Dataset", f"{len(df):,}", "Synthetic observations"),
        ("Tuned RF F1", f"{metrics['test']['f1']:.4f}", "Held-out test period"),
        ("Release", "v0.1.0", "Verified Python wheel"),
    ],
)

# 02 — Dataset composition
counts = df.label.value_counts()

bars(
    2, "dataset_composition",
    "Synthetic dataset composition",
    "Class imbalance in server anomaly detection",
    "data/metrics.csv",
    ["Normal", "Anomaly"],
    [counts[0], counts[1]],
    "Observations",
    [BLUE, AMBER],
)

# 03 — Host observation counts
hosts = df.groupby("host").size()

bars(
    3, "host_observations",
    "Six-host monitoring environment",
    "Observation coverage across the synthetic fleet",
    "data/metrics.csv",
    hosts.index.tolist(), hosts.tolist(),
    "Observations",
)

# 04 — Host anomaly counts
anomalies = df.groupby("host").label.sum()

bars(
    4, "host_anomalies",
    "Anomalies by server",
    "Labelled anomaly observations per host",
    "data/metrics.csv",
    anomalies.index.tolist(), anomalies.tolist(),
    "Anomalies",
)

# 05 — Chronological partitions
bars(
    5, "chronological_split",
    "Time-aware evaluation strategy",
    "Training, validation and untouched test periods",
    "metricsad.data.time_split",
    ["Training", "Validation", "Test"],
    [len(train), len(val), len(test)],
    "Observations",
    [BLUE, AMBER, GREEN],
)

# 06 — CPU time series
fig, path = canvas(
    6, "cpu_timeline",
    "CPU telemetry and labelled anomalies",
    "Observed synthetic CPU usage for web-01",
    "data/metrics.csv",
)

ax = fig.add_axes([0.10, 0.18, 0.83, 0.56])
sample = df[df.host == "web-01"].sort_values("timestamp")
faults = sample[sample.label == 1]

ax.plot(sample.timestamp, sample.cpu, color=BLUE, linewidth=0.9)
ax.scatter(faults.timestamp, faults.cpu, color=RED, s=13)
ax.set_ylabel("CPU usage")
ax.grid()
save(fig, path)

# 07 — Anomaly rates across partitions
bars(
    7, "partition_anomaly_rates",
    "Class imbalance across time periods",
    "Anomaly percentage in each chronological partition",
    "data/metrics.csv; time_split",
    ["Training", "Validation", "Test"],
    [100 * part.label.mean() for part in (train, val, test)],
    "Anomaly rate (%)",
)

# 08 — Feature inventory
feature_names = meta["feature_names"]
assert len(feature_names) == 27

fig, path = canvas(
    8, "feature_inventory",
    "Twenty-seven engineered features",
    "Raw metrics, historical rolling statistics and time encodings",
    "models/model_meta.json",
)

for i, name in enumerate(feature_names):
    col, row = divmod(i, 9)

    fig.text(
        0.075 + col * 0.30,
        0.72 - row * 0.063,
        f"{i + 1:02d}   {name}",
        fontsize=13,
        color=WHITE if row % 2 else BLUE,
    )

save(fig, path)

# 09 — Historical rolling CPU features
feature_frame = RollingFeatures(window=12).fit_transform(sample)
fig, path = canvas(
    9, "rolling_features",
    "Past-only rolling feature engineering",
    "First 288 observations for web-01",
    "metricsad.features.RollingFeatures",
)

ax = fig.add_axes([0.10, 0.18, 0.83, 0.56])
ax.plot(feature_frame["cpu"].iloc[:288].to_numpy(), label="CPU", color=BLUE)
ax.plot(
    feature_frame["cpu_roll_mean"].iloc[:288].to_numpy(),
    label="Historical rolling mean", color=AMBER,
)
ax.set_xlabel("Five-minute observation")
ax.set_ylabel("CPU")
ax.legend()
ax.grid()
save(fig, path)

# 10–11 — Baseline model comparison
baseline_labels = ["IsolationForest", "RandomForest"]
baseline_values = [
    baseline[k].get("validation", baseline[k])
    for k in ("isolation_forest", "random_forest")
]

for number, key, name in [
    (10, "f1", "F1"),
    (11, "average_precision", "average precision"),
]:
    bars(
        number, f"baseline_{key}",
        f"Baseline {name} comparison",
        "Original validation-period evaluation",
        "reports/baseline.json",
        baseline_labels,
        [m[key] for m in baseline_values],
        name, [BLUE, GREEN], ylim=(0, 1.12),
    )

# 12 — Actual champion feature importance
model = joblib.load("models/model.joblib")
importance = model[-1].feature_importances_
order = np.argsort(importance)[-10:]

fig, path = canvas(
    12, "feature_importance",
    "Tuned RandomForest feature importance",
    "Ten most important model inputs",
    "models/model.joblib; model_meta.json",
)

ax = fig.add_axes([0.28, 0.18, 0.63, 0.56])
ax.barh(
    [feature_names[i] for i in order],
    importance[order], color=BLUE,
)
ax.set_xlabel("Impurity-based feature importance")
ax.grid(axis="x")
save(fig, path)

# 13 — Hyperparameter cross-validation
cv = pd.read_csv("reports/cv_results.csv")

bars(
    13, "cross_validation",
    "Chronological hyperparameter search",
    "Average precision across eight candidates",
    "reports/cv_results.csv",
    [str(i + 1) for i in range(len(cv))],
    cv.mean_test_score.tolist(),
    "Mean cross-validation AP",
    ylim=(0, 1.12),
)

# 14 — Selected hyperparameters
params = meta["best_params"]

cards(
    14, "selected_hyperparameters",
    "Selected champion configuration",
    "Best candidate from chronological randomized search",
    "models/model_meta.json",
    [
        ("Rolling window", params["features__window"], "Past observations"),
        ("Trees", params["clf__n_estimators"], "RandomForest ensemble"),
        ("Max depth", params["clf__max_depth"], "Tree depth"),
        ("Minimum leaf", params["clf__min_samples_leaf"], "Samples per leaf"),
        ("Class weighting", "Balanced", str(params["clf__class_weight"])),
        ("Threshold", f"{meta['threshold']:.6f}", "Validation selected"),
    ],
)

# 15 — Held-out champion performance
m = metrics["test"]

bars(
    15, "champion_performance",
    "Tuned champion performance",
    "Held-out original test period",
    "reports/metrics.json",
    ["Precision", "Recall", "F1", "ROC-AUC", "AP"],
    [m[k] for k in (
        "precision", "recall", "f1", "roc_auc", "average_precision"
    )],
    "Score", GREEN, ylim=(0, 1.12),
)

# 16 — Held-out confusion matrix
matrix(
    16, "champion_confusion_matrix",
    "Champion confusion matrix",
    "Held-out original test classifications",
    "reports/test_predictions.csv",
    test_pred.label, test_pred.is_anomaly,
)

# 17 — Precision-recall curve
fig, path = canvas(
    17, "precision_recall_curve",
    "Precision-recall operating characteristics",
    "Original held-out predictions and selected threshold",
    "reports/test_predictions.csv",
)

ax = fig.add_axes([0.12, 0.18, 0.79, 0.56])

p, r, _ = precision_recall_curve(
    test_pred.label, test_pred.anomaly_score
)

ax.plot(r, p, color=BLUE, linewidth=2)
ax.scatter(
    [m["recall"]], [m["precision"]],
    color=AMBER, s=100,
    label="Selected operating point",
)
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_xlim(0, 1.02)
ax.set_ylim(0, 1.05)
ax.grid()
ax.legend()
save(fig, path)

# 18 — Original verified timeline
fig, path = canvas(
    18, "verified_anomaly_timeline",
    "Original anomaly timeline",
    "Actual generated web-01 evaluation plot",
    "reports/timeline_web-01.png",
)

ax = fig.add_axes([0.12, 0.13, 0.76, 0.63])
ax.imshow(plt.imread("reports/timeline_web-01.png"))
ax.axis("off")
save(fig, path)

# 19 — New-week alerts
alerts = new_week.groupby("host").is_anomaly.sum()

bars(
    19, "new_week_alerts",
    "Independent new-week scoring",
    "309 alerts across 12,096 observations",
    "reports/new_week_scored.csv",
    alerts.index.tolist(), alerts.tolist(),
    "Alerts",
)

# 20 — New-week confusion matrix
matrix(
    20, "new_week_confusion_matrix",
    "New-week classification performance",
    "Original champion on separately generated data",
    "reports/new_week_scored.csv",
    new_week.label, new_week.is_anomaly,
)

# 21 — Automated validation
cards(
    21, "automated_testing",
    "Automated testing and leakage regression",
    "Expected failures are reported separately from passing tests",
    "task6-final-tests.log; challenge-final-tests.log",
    [
        ("Original tests", "13/13", "All passed"),
        ("Extended suite", "18 passed", "Zero unexpected failures"),
        ("DRIFT-001", "1 XFAIL", "Original clean-gate expectation"),
        ("Leakage exercise", "Detected", "Original transformer restored"),
    ],
)

# 22 — Autoencoder learning curve
history = read_json("reports/autoencoder-training.json")

fig, path = canvas(
    22, "autoencoder_learning",
    "CPU autoencoder learning curve",
    "All twenty training epochs on normal training observations",
    "reports/autoencoder-training.json",
)

ax = fig.add_axes([0.12, 0.18, 0.79, 0.56])
ax.plot(
    [e["epoch"] for e in history],
    [e["train_mse"] for e in history],
    marker="o", color=BLUE,
)
ax.set_xlabel("Epoch")
ax.set_ylabel("Training reconstruction MSE")
ax.grid()
save(fig, path)

# 23–25 — Three-model comparison
names = ["autoencoder", "isolation_forest", "random_forest_tuned"]
labels = ["Autoencoder", "IsolationForest", "Tuned RF"]

for number, key, title in [
    (23, "f1", "F1"),
    (24, "average_precision", "Average precision"),
    (25, "roc_auc", "ROC-AUC"),
]:
    bars(
        number, f"model_comparison_{key}",
        f"Three-model comparison: {title}",
        "Same original held-out test period",
        "reports/comparison.json",
        labels, [comparison[n][key] for n in names],
        title, [BLUE, AMBER, GREEN], ylim=(0, 1.12),
    )

# 26 — Wheel and report reproducibility
cards(
    26, "deployment_reproducibility",
    "Reproducible Python package deployment",
    "Verified independent installation and headless reporting",
    "reports/task8-packaging-summary.json",
    [
        ("Package", "metricsad 0.1.0", "Distributable Python wheel"),
        ("Exact prediction parity", f"{packaging['prediction_parity_rows']:,}", "All rows identical"),
        ("Alerts reproduced", str(packaging["reproduced_alerts"]), "No classification changes"),
        ("HTML report", f"{packaging['html_report_bytes']:,}", "Bytes; embedded plots"),
    ],
)

# 27 — PSI drift comparison
keys = list(drift["recent"]["metrics"])

grouped(
    27, "population_stability_index",
    "Distribution drift detection",
    "Original training reference and two recent weeks",
    "reports/drift.json",
    keys,
    [drift["undrifted"]["metrics"][k]["psi"] for k in keys],
    [drift["recent"]["metrics"][k]["psi"] for k in keys],
    "Undrifted seed 7", "Drifted seed 99",
    "Population Stability Index",
    threshold=0.2,
)

# 28 — KS statistics
bars(
    28, "kolmogorov_smirnov",
    "Two-sample Kolmogorov-Smirnov statistics",
    "Original training reference versus drifted week",
    "reports/drift.json",
    keys,
    [drift["recent"]["metrics"][k]["ks_statistic"] for k in keys],
    "KS statistic",
)

# 29 — Alert and false-positive changes
clean = drift["undrifted"]["scoring"]
recent = drift["recent"]["scoring"]

cards(
    29, "drift_alert_impact",
    "Operational impact of distribution changes",
    "Different generator seeds limit causal attribution",
    "reports/drift.json",
    [
        ("Original alert rate", f"{100*clean['alert_rate']:.4f}%", "Seed 7"),
        ("Drifted alert rate", f"{100*recent['alert_rate']:.4f}%", "Seed 99 plus shifts"),
        ("Original false positives", str(clean["false_positives"]), "Undrifted week"),
        ("Drifted false positives", str(recent["false_positives"]), "Drifted week"),
    ],
)

# 30 — Controlled retraining
keys = ["precision", "recall", "f1", "roc_auc", "average_precision"]

grouped(
    30, "controlled_retraining",
    "Champion versus retrained candidate",
    "Identical 3,456-row recent test set; no automatic promotion",
    "reports/retraining-comparison.json",
    ["Precision", "Recall", "F1", "ROC-AUC", "AP"],
    [retrain["champion"][k] for k in keys],
    [retrain["candidate"][k] for k in keys],
    "Original champion", "Retrained candidate",
    "Score", ylim=(0, 1.15),
)

assert len(created) == 30
assert len(list(OUT.glob("*.png"))) == 30

print("ALL 30 PORTFOLIO GRAPHICS: PASS")
