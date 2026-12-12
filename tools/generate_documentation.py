import json
from pathlib import Path

def read(name):
    return json.loads(Path(name).read_text())

m = read("reports/metrics.json")["test"]
c = read("reports/comparison.json")
d = read("reports/drift.json")
r = read("reports/retraining-comparison.json")
s = read("reports/challenge-summary.json")

lines = [
    "# MetricsAD - Machine Learning for AIOps",
    "",
    "**Author: Tariq Hussain**",
    "",
    "End-to-end anomaly detection for synthetic server metrics.",
    "",
    "![Validation](https://img.shields.io/badge/Validator-15%2F15-brightgreen)",
    "![Python](https://img.shields.io/badge/Python-3.12-blue)",
    "![Release](https://img.shields.io/badge/Release-v0.1.0-blue)",
    "![Tests](https://img.shields.io/badge/Tests-18_passed_1_xfail-yellow)",
    "![Portfolio](https://img.shields.io/badge/Portfolio-30_graphics-blue)",
    "",
    "![Project overview](portfolio/graphics/01_project_overview.png)",
    "",
    "## Technical achievements",
    "",
    "| Measurement | Verified result |",
    "|---|---:|",
    "| Original laboratory tasks | 8/8 |",
    "| Original laboratory validator | 15/15 |",
    "| Dataset observations | 24,192 |",
    "| Monitored hosts | 6 |",
    "| Engineered features | 27 |",
    "| Hyperparameter candidates | 8 |",
    "| Chronological CV folds | 3 |",
    "| Autoencoder training epochs | 20 |",
    f"| Champion precision | {m['precision']:.6f} |",
    f"| Champion recall | {m['recall']:.6f} |",
    f"| Champion F1 | {m['f1']:.6f} |",
    f"| Champion ROC-AUC | {m['roc_auc']:.6f} |",
    f"| Champion average precision | {m['average_precision']:.6f} |",
    "| Independent wheel prediction parity | 12,096/12,096 |",
    "| Automated tests | 18 passed, 1 XFAIL |",
    "| Unexpected final test failures | 0 |",
    "",
    "## Architecture",
    "",
    "Synthetic telemetry -> Chronological split -> Rolling features",
    "-> Model training and tuning -> Validation threshold selection",
    "-> Persisted model -> Deterministic CLI -> Wheel deployment",
    "-> Drift monitoring -> Controlled candidate retraining.",
    "",
    "## Three-model comparison",
    "",
    "| Model | Precision | Recall | F1 | ROC-AUC | AP |",
    "|---|---:|---:|---:|---:|---:|",
]

for name, v in c.items():
    lines.append(
        f"| {name} | {v['precision']:.6f} | "
        f"{v['recall']:.6f} | {v['f1']:.6f} | "
        f"{v['roc_auc']:.6f} | "
        f"{v['average_precision']:.6f} |"
    )

lines += [
    "",
    "![Model comparison](portfolio/graphics/24_model_comparison_average_precision.png)",
    "",
    "## Drift detection",
    "",
    "The original PSI threshold of 0.2 is preserved.",
    "",
    "| Metric | Undrifted PSI | Drifted PSI |",
    "|---|---:|---:|",
]

for name, v in d["recent"]["metrics"].items():
    clean = d["undrifted"]["metrics"][name]["psi"]

    lines.append(
        f"| {name} | {clean:.6f} | {v['psi']:.6f} |"
    )

lines += [
    "",
    "![Drift comparison](portfolio/graphics/27_population_stability_index.png)",
    "",
    "## DRIFT-001: Documented limitation",
    "",
    "The original seed-7 undrifted dataset exceeds PSI 0.2",
    "for memory, disk I/O and network throughput.",
    "The original clean-gate assertion remains a strict XFAIL.",
    "Neither the threshold nor the dataset was altered.",
    "",
    f"Verified stable control: `{s['stable_control_type']}`.",
    "",
    "Both operational gate exit codes 0 and 1 were verified.",
    "",
    "## Controlled retraining",
    "",
    "| Metric | Champion | Candidate |",
    "|---|---:|---:|",
]

for key in (
    "precision", "recall", "f1",
    "roc_auc", "average_precision",
):
    lines.append(
        f"| {key} | {r['champion'][key]:.6f} | "
        f"{r['candidate'][key]:.6f} |"
    )

lines += [
    "",
    "The original champion remains unchanged.",
    "Automatic promotion is disabled.",
    "",
    "![Retraining](portfolio/graphics/30_controlled_retraining.png)",
    "",
    "## Repository structure",
    "",
    "- `src/metricsad/`: Installable Python package.",
    "- `scripts/`: Training, reporting and drift detection.",
    "- `tests/`: Automated regression tests.",
    "- `notebooks/`: Generated notebook source.",
    "- `reports/`: Actual experimental summaries.",
    "- `evidence/`: Verification logs and checksums.",
    "- `docs/`: Technical and troubleshooting documentation.",
    "- `tools/`: Portfolio and documentation generators.",
    "- `portfolio/graphics/`: Thirty technical graphics.",
    "- `validate_lab.sh`: Original laboratory validator.",
    "",
    "## Reproduction",
    "",
    "Verified environment: Ubuntu 24.04, Python 3.12.",
    "",
    "1. Create a Python virtual environment.",
    "2. Install requirements.txt using the CPU PyTorch index.",
    "3. Install the package with pip install --no-build-isolation -e .",
    "4. Generate six hosts, fourteen days and seed 42.",
    "5. Run scripts/train_baseline.py and scripts/tune.py.",
    "6. Generate and score the seed-7 new week.",
    "7. Run scripts/autoencoder.py.",
    "8. Generate and execute notebooks/report.ipynb.",
    "9. Build the wheel using python -m build --wheel.",
    "10. Run scripts/drift_check.py and the retraining option.",
    "",
    "The original validator assumes the original laboratory",
    "directory and requires generated local artifacts.",
    "",
    "Historical checksum manifests reference some private",
    "artifacts excluded from this public source repository.",
    "",
    "## Troubleshooting",
    "",
    "See [the troubleshooting register](docs/TROUBLESHOOTING.md)",
    "for actual failures, responsible code, fixes and verification.",
    "",
    "## Security and experimental scope",
    "",
    "All telemetry is synthetic. Results do not establish",
    "production performance or production readiness.",
    "Legacy dependency pins are laboratory constraints.",
    "Only load trusted serialized model artifacts.",
    "",
    "## Technical portfolio",
    "",
    "[View all 30 professional graphics](portfolio/README.md).",
    "",
    "## Author",
    "",
    "Tariq Hussain",
]

Path("README.md").write_text("\n".join(lines) + "\n")

graphics = sorted(Path("portfolio/graphics").glob("*.png"))

assert len(graphics) == 30

catalogue = [
    "# MetricsAD Technical Portfolio",
    "",
    "**Author: Tariq Hussain**",
    "",
    "30 evidence-based graphics at 1600 x 900 resolution.",
    "",
]

for path in graphics:
    title = path.stem.replace("_", " ").title()

    catalogue.extend([
        f"## {title}",
        "",
        f"![{title}](graphics/{path.name})",
        "",
    ])

Path("portfolio/README.md").write_text(
    "\n".join(catalogue).rstrip() + "\n"
)

print("PASS: Professional README generated")
print("PASS: Complete portfolio catalogue generated")
