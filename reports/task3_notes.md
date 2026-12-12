# Task 3: Baseline Model Analysis

Author: Tariq Hussain

## Evaluation methodology

- Training period: days 1-8, 13824 rows.
- Validation period: days 9-10, 3456 rows.
- Validation anomalies: 156.
- Test period was not used for baseline evaluation.
- IsolationForest was fitted without labels.
- RandomForest was fitted with training labels.

## Actual validation results

| Metric | IsolationForest | RandomForest |
|---|---:|---:|
| precision | 0.596859 | 0.993056 |
| recall | 0.730769 | 0.916667 |
| f1 | 0.657061 | 0.953333 |
| roc_auc | 0.967154 | 0.999718 |
| average_precision | 0.698848 | 0.994303 |
| threshold | 0.504566 | 0.500000 |
| n_alerts | 191.000000 | 144.000000 |
| n_positive | 156.000000 | 156.000000 |

## Interpretation

Highest validation average precision: random_forest.

The supervised model uses labelled incident history.
IsolationForest does not use labels during fitting.
Precision controls alert fatigue while recall measures
the fraction of labelled anomalies detected.
Lower thresholds generally increase recall at the
potential expense of precision.

An always-normal classifier would achieve about
95.49% validation accuracy
while detecting no anomalies. Accuracy alone is
therefore unsuitable as the primary metric.

## Observed top eight RandomForest features

| Feature | Importance |
|---|---:|
| latency | 0.247612 |
| disk_io | 0.111469 |
| mem | 0.106857 |
| cpu | 0.097924 |
| latency_roll_mean | 0.061251 |
| mem_roll_std | 0.060667 |
| latency_roll_std | 0.047628 |
| latency_zscore | 0.032585 |

## Acceptance

- RandomForest average precision > 0.5: PASS.
- IsolationForest ROC-AUC > 0.65: PASS.
- All 27 feature importances verified.

These results describe synthetic laboratory data
and do not establish production performance.

Task 3 acceptance: PASS.
