# MetricsAD - Machine Learning for AIOps

**Author: Tariq Hussain**

End-to-end anomaly detection for synthetic server metrics.

![Validation](https://img.shields.io/badge/Validator-15%2F15-brightgreen)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Release](https://img.shields.io/badge/Release-v0.1.0-blue)
![Tests](https://img.shields.io/badge/Tests-18_passed_1_xfail-yellow)
![Portfolio](https://img.shields.io/badge/Portfolio-30_graphics-blue)

![Project overview](portfolio/graphics/01_project_overview.png)

## Technical achievements

| Measurement | Verified result |
|---|---:|
| Original laboratory tasks | 8/8 |
| Original laboratory validator | 15/15 |
| Dataset observations | 24,192 |
| Monitored hosts | 6 |
| Engineered features | 27 |
| Hyperparameter candidates | 8 |
| Chronological CV folds | 3 |
| Autoencoder training epochs | 20 |
| Champion precision | 1.000000 |
| Champion recall | 0.936508 |
| Champion F1 | 0.967213 |
| Champion ROC-AUC | 0.999584 |
| Champion average precision | 0.993752 |
| Independent wheel prediction parity | 12,096/12,096 |
| Automated tests | 18 passed, 1 XFAIL |
| Unexpected final test failures | 0 |

## Architecture

Synthetic telemetry -> Chronological split -> Rolling features
-> Model training and tuning -> Validation threshold selection
-> Persisted model -> Deterministic CLI -> Wheel deployment
-> Drift monitoring -> Controlled candidate retraining.

## Three-model comparison

| Model | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|
| autoencoder | 0.566176 | 0.407407 | 0.473846 | 0.974011 | 0.487558 |
| isolation_forest | 0.495495 | 0.582011 | 0.535280 | 0.952706 | 0.539449 |
| random_forest_tuned | 1.000000 | 0.936508 | 0.967213 | 0.999584 | 0.993752 |

![Model comparison](portfolio/graphics/24_model_comparison_average_precision.png)

## Drift detection

The original PSI threshold of 0.2 is preserved.

| Metric | Undrifted PSI | Drifted PSI |
|---|---:|---:|
| cpu | 0.128493 | 0.820555 |
| mem | 0.326758 | 0.021311 |
| disk_io | 0.353119 | 0.369726 |
| net | 0.284418 | 0.897185 |
| latency | 0.061572 | 0.008804 |

![Drift comparison](portfolio/graphics/27_population_stability_index.png)

## DRIFT-001: Documented limitation

The original seed-7 undrifted dataset exceeds PSI 0.2
for memory, disk I/O and network throughput.
The original clean-gate assertion remains a strict XFAIL.
Neither the threshold nor the dataset was altered.

Verified stable control: `original_withheld_test_period`.

Both operational gate exit codes 0 and 1 were verified.

## Controlled retraining

| Metric | Champion | Candidate |
|---|---:|---:|
| precision | 0.990000 | 1.000000 |
| recall | 0.933962 | 0.924528 |
| f1 | 0.961165 | 0.960784 |
| roc_auc | 0.999831 | 0.999901 |
| average_precision | 0.995482 | 0.997115 |

The original champion remains unchanged.
Automatic promotion is disabled.

![Retraining](portfolio/graphics/30_controlled_retraining.png)

## Repository structure

- `src/metricsad/`: Installable Python package.
- `scripts/`: Training, reporting and drift detection.
- `tests/`: Automated regression tests.
- `notebooks/`: Generated notebook source.
- `reports/`: Actual experimental summaries.
- `evidence/`: Verification logs and checksums.
- `docs/`: Technical and troubleshooting documentation.
- `tools/`: Portfolio and documentation generators.
- `portfolio/graphics/`: Thirty technical graphics.
- `validate_lab.sh`: Original laboratory validator.

## Reproduction

Verified environment: Ubuntu 24.04, Python 3.12.

1. Create a Python virtual environment.
2. Install requirements.txt using the CPU PyTorch index.
3. Install the package with pip install --no-build-isolation -e .
4. Generate six hosts, fourteen days and seed 42.
5. Run scripts/train_baseline.py and scripts/tune.py.
6. Generate and score the seed-7 new week.
7. Run scripts/autoencoder.py.
8. Generate and execute notebooks/report.ipynb.
9. Build the wheel using python -m build --wheel.
10. Run scripts/drift_check.py and the retraining option.

The original validator assumes the original laboratory
directory and requires generated local artifacts.

Historical checksum manifests reference some private
artifacts excluded from this public source repository.

## Troubleshooting

See [the troubleshooting register](docs/TROUBLESHOOTING.md)
for actual failures, responsible code, fixes and verification.

## Security and experimental scope

All telemetry is synthetic. Results do not establish
production performance or production readiness.
Legacy dependency pins are laboratory constraints.
Only load trusted serialized model artifacts.

## Technical portfolio

[View all 30 professional graphics](portfolio/README.md).

## Author

Tariq Hussain
