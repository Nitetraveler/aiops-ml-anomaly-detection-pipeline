# Troubleshooting and Engineering Decisions

Author: Tariq Hussain

## Purpose

Record unexpected errors, intentional fault-injection
exercises, observed symptoms, root causes, corrective
actions and verification evidence throughout the lab.

## ENV-001: Missing System Packages

Classification: Initial environment prerequisite.

The fresh Ubuntu 24.04.5 instance did not contain
python3-pip, python3-venv, tree or GitHub CLI.

Resolution:
Install the required packages using Ubuntu APT.

Verification:
All 15 pinned Python package versions and all
computational environment smoke tests passed.

Status: Resolved.

## ENV-002: Limited Memory and No Initial Swap

Classification: Proactive resource management.

The instance has two vCPUs and 3.7 GiB of RAM.
No swap was initially configured.

Resolution:
Create a temporary 4 GiB swap file at
/swapfile-metricsad without modifying /etc/fstab.

Limit numerical library thread counts to two.

Verification:
Temporary swap active and computational tests passed.

Cleanup:
Remove the temporary swap after all tasks complete.

Status: Verified.

## ENV-003: Provider Environment Preservation

Classification: Engineering decision.

Ubuntu 24.04.5 and Python 3.12.3 retained.
Provider services and the additional NVMe disk
were not modified.

Project-specific environment settings were placed
in env.sh rather than the global shell profile.

Verification:
Provider DCV service remained active.

Status: Verified.

## ENV-004: Reproducible Dependency Installation

Classification: Engineering decision.

All 15 required package versions were verified.
CPU-only PyTorch was used without CUDA libraries.

The environment dependency consistency check passed.
A complete installed dependency lock was recorded.

Verification:
evidence/environment-verification.log

Status: Verified.

## PKG-001: Controlled Editable Installation

Classification: Engineering decision.

Editable package installation uses the existing
verified setuptools version without build isolation.

Git author attribution is Tariq Hussain.
Git email is a local placeholder pending publication
identity configuration.

The metricsad-score entry point is defined in
pyproject.toml but is implemented later in Task 5.

Status: Expected staged implementation.

## DOC-001: Trailing Whitespace in Pandas Evidence

Classification: Unexpected documentation quality error.

Affected stage:
Task 1.6 - Git commit preparation.

Observed exit codes:
- Task 1.4: 0
- Task 1.5: 0
- Task 1.6: 2

Affected file:
    evidence/task1-verification.log

Observed errors:
    Line 42: trailing whitespace after host
    Line 53: trailing whitespace after label

Original laboratory source:
Task 1, Step 5 - Explore the data with pandas.

Responsible output operations:
Pandas groupby aggregation and formatted DataFrame printing.

Failing verification command:
    git diff --cached --check

Root cause:
Pandas formatted table output contains trailing spaces
on some index heading lines.

The tee command preserved these spaces in the evidence
file. The additional Git whitespace quality check
detected them and returned exit code 2.

Strict Bash error handling stopped execution before
the Git commit.

Impact:
Git commit preparation was blocked.
No application, dataset or dependency failure occurred.

Resolution:
- Preserve the original raw evidence privately.
- Remove trailing whitespace from public evidence.
- Restage the corrected verification log.
- Repeat Git whitespace validation.

Verification:
Dataset SHA256 checksum unchanged.
All 24192 records preserved.
All 743 anomaly labels preserved.
Task 1 acceptance remained successful.
Git whitespace verification passed.

Prevention:
Normalize formatted evidence logs before Git staging
without changing their meaningful contents.

Original laboratory algorithms were not modified.

Status: Resolved and verified.

## ML-001: Leakage Prevention in Rolling Features

Classification: Feature engineering control.

Original laboratory source:
Task 2, Step 1, RollingFeatures transformer.

Responsible operation:
    v.shift(1).rolling(w, min_periods=1).mean()

Historical rolling statistics exclude the current
observation. The groupby operation isolates hosts.

The three original programming exercises implement
z-scores, previous-point differences and cyclic hours.

Verification:
- Original laboratory shape and row-order assertions.
- Manual rolling mean and standard deviation comparison.
- Future observation modification test.
- Current observation exclusion test.
- Cross-host isolation test.
- First-observation default verification.

Limitation:
The transformer is stateless. Each independent batch
starts a new rolling history. Production streaming
requires explicit historical context management.

Status: Verified for the tested scenarios.

## DOC-002: Preventive Evidence Normalization

Classification: Preventive quality improvement.

Task 1 identified trailing whitespace in formatted
pandas output, which caused Git exit code 2.

Task 2 preserves the original raw output privately and
normalizes trailing whitespace in the public evidence.

This does not change feature values or meaningful
verification results.

Status: Applied.

## ML-002: Time-Aware Baseline Model Evaluation

Classification: Model evaluation engineering control.

Original laboratory source:
Task 3, Steps 1-3.

Responsible operations:
    iforest = build_iforest_pipeline().fit(X_tr)
    rf = build_rf_pipeline().fit(X_tr, y_tr)

IsolationForest is fitted without labels.
RandomForest is fitted using training labels.

Both models use 200 trees and two CPU jobs.
Both use the leakage-controlled rolling transformer.

The chronological validation set contains 3456 rows
and 156 labelled anomalies.

The test set remains unused during baseline evaluation.

Original acceptance criteria:
- RandomForest average precision greater than 0.5.
- IsolationForest ROC-AUC greater than 0.65.

Verification:
Both original acceptance criteria passed.
Actual metrics and feature importances were preserved.

Evidence:
    reports/baseline.json
    reports/baseline-feature-importance.json
    reports/task3_notes.md
    evidence/task3-verification.log

Additional engineering controls:
- Verify all reported metrics are finite and bounded.
- Preserve original raw training output privately.
- Normalize whitespace in public evidence.
- Record process resource utilization.
- Record artifact checksums.

Status: Verified.

## ML-003: Chronological Hyperparameter Search

Classification: Model selection engineering control.

Original laboratory source:
Task 4, Steps 1-5.

Responsible operations:
    RandomizedSearchCV
    TimeSeriesSplit(n_splits=3)
    search.fit(X_tr, y_tr)

Eight candidates and three folds were retained.
The original search performed 24 cross-validation fits
followed by a final refit of the selected estimator.

Additional engineering controls:
- Explicit timestamp separation checks.
- Both classes verified in every CV partition.
- error_score="raise" for failed candidate fits.
- Complete candidate score preservation.
- Independent persisted model verification.

Best CV average precision: 0.977946

Status: Verified.

## ML-004: Validation-Only Decision Threshold

Classification: Evaluation leakage prevention control.

Original laboratory source:
Task 4, PART 2.

Responsible operation:
    best_f1_threshold(y_val, val_scores)

Selected threshold: 0.484922

Validation F1: 0.963455
Test F1: 0.967213
Test average precision: 0.993752

The operating threshold was selected using validation
labels only. The separate test set was used for final
evaluation, not for threshold selection.

The default threshold of 0.5 was retained as a
comparison operating point.

A validation-optimal threshold is not guaranteed to
outperform the default threshold on unseen data.

Status: Verified.

## ML-005: Model Persistence and Reproducibility

Classification: Model lifecycle engineering control.

Original laboratory source:
Task 4, PART 3.

Responsible operation:
    joblib.dump(best, "models/model.joblib", compress=3)

The trained pipeline and metadata were preserved locally.
All 6912 test predictions were reproduced after reload.

The model is tied to scikit-learn 1.5.1 and the
metricsad custom transformer implementation.

Only trusted joblib artifacts should be loaded because
pickle-based formats can execute code during loading.

Status: Verified.

## ML-006: Tuned and Default Threshold Comparison

Classification: Experimental observation.

Task 4 selected the validation-optimal threshold
0.4849221645343265.

The tuned threshold and default threshold of 0.5
produced identical reported test metrics and alert counts.

Threshold optimization was successful, but no improvement
in measured test performance occurred in this experiment.

Status: Verified experimental observation.

## CLI-001: Missing Required Metric Column

Classification: Intentional original laboratory failure.

Original laboratory source:
Task 5, Step 3.

Responsible command:
    cut -d, -f1-6 data/new_week.csv

This deliberately removes the latency column.

Responsible application operation:
    if missing:
        return 2

Observed error:
    ERROR: input is missing required columns: ['latency']

Expected and observed application exit code: 2.

Root cause:
Required model input schema is incomplete.

Resolution:
Supply the original complete metrics CSV.

Verification:
The malformed input was rejected.
No invalid scored output was created.

Evidence:
    evidence/task5-invalid-input.log

Status: Intentional failure successfully verified.

## PKG-002: Model Unpickling Requires Installed Package

Classification: Intentional original laboratory failure.

Original laboratory source:
Task 5, Step 4.

Responsible commands:
    pip uninstall -y metricsad
    joblib.load('models/model.joblib')

Observed error:
    ModuleNotFoundError: No module named 'metricsad'

Expected and observed Python exit code: 1.

Root cause:
The persisted pipeline references the custom Python
class metricsad.features.RollingFeatures.

Joblib does not embed the complete class implementation.

Resolution:
Reinstall the metricsad package in editable mode using
the verified dependency environment.

Verification:
- Package version 0.1.0 restored.
- Original model loaded successfully.
- Model checksum unchanged.
- Dependency consistency passed.

Evidence:
    evidence/task5-unpickling-verification.log

Status: Resolved and verified.

## CLI-002: Enhanced Scoring Input Validation

Classification: Additional engineering improvement.

Original laboratory source:
Task 5, Step 1.

Additional controls:
- Missing and invalid timestamps.
- Empty input rejection.
- Missing host rejection.
- Nonnumeric and nonfinite metric rejection.
- Duplicate host/timestamp rejection.
- Threshold range validation.

All nine additional negative-input tests passed.

The original laboratory rounded probabilities to four
decimal places before classification. This implementation
retains full-precision probabilities so that rounding
cannot alter borderline threshold decisions.

All 12096 scores and binary classifications were
independently reproduced from the persisted model.

Actual new-week results:
- Precision: 1.000000
- Recall: 0.887931
- F1: 0.940639
- Average precision: 0.996364

These results apply to unseen synthetic data and do
not establish production performance.

Status: Verified.

## TEST-001: Intentional Look-Ahead Leakage Regression

Classification: Intentional original laboratory failure.

Original laboratory source:
Task 6, Step 5 - Prove the leakage test works.

Affected source:
    src/metricsad/features.py

Correct operation:
    v.shift(1).rolling(w, min_periods=1).mean()

Intentionally defective operation:
    v.rolling(w, center=True, min_periods=1).mean()

Responsible test:
    test_no_lookahead_leakage

Responsible assertion:
    pd.testing.assert_frame_equal(
        base.loc[earlier],
        after.loc[earlier],
    )

Observed error:
    AssertionError

Expected and observed pytest failure exit code: 1.

Root cause:
A centered rolling window includes future observations.
Changing a future measurement therefore changes earlier
feature values, violating chronological causality.

Impact:
Such leakage can inflate offline evaluation performance
and produce unrealistic real-time anomaly detection.

Implementation adjustment:
The original laboratory uses a single-line sed command.
The project source uses multiline Python formatting,
so a checked Python replacement was used instead.

The intended fault was identical to the original exercise.

Resolution:
Restore the original transformer from a private backup.
An exit trap protected source restoration during execution.

Verification:
- Intentional leakage test failed with exit code 1.
- Restored leakage test passed with exit code 0.
- Original transformer restored byte-for-byte.
- Original Task 2 artifact checksums unchanged.
- Complete restored test suite: 13/13 passed.
- All previous task artifact checksums verified.

Evidence:
    evidence/task6-leakage-regression.log
    evidence/task6-final-tests.log
    reports/task6-test-summary.json

Status: Intentional failure detected, resolved and verified.

## TEST-002: Isolated Automated Testing

Classification: Engineering quality control.

Original laboratory source:
Task 6, Steps 1-4.

Test coverage categories:
- Four data generation and chronological splitting tests.
- Four feature engineering tests.
- Five model evaluation and CLI tests.

The shared trained_model fixture uses an independent
20-tree RandomForest and temporary model files.

The tuned 300-tree model was not overwritten.

Raw pytest and JUnit evidence is preserved privately.
Public evidence is normalized before Git staging.

Final result:
13 passed, zero failed, zero skipped, zero errors.

Status: Verified.

## ML-007: CPU Autoencoder Reconstruction Model

Classification: Deep-learning engineering control.

Original laboratory source:
Task 7, Step 1.

Architecture:
27 -> 16 -> 6 -> 16 -> 27.

Responsible training operations:
    normal = train["label"].to_numpy() == 0
    loss = loss_fn(model(xb), xb)
    loss.backward()
    opt.step()

The original 20 epochs, Adam optimizer, learning rate
0.001 and batch size 256 were retained.

Only 13426 normal training rows were used to fit the
scaler and neural network. The 398 labelled anomalous
training rows were excluded from reconstruction training.

Autoencoder test ROC-AUC: 0.974011
Autoencoder test F1: 0.473846
Autoencoder test AP: 0.487558

Additional engineering controls:
- All 20 training losses recorded.
- Preprocessing transformer and scaler persisted.
- Eight checkpoint tensors verified.
- Validation threshold independently reproduced.
- All 6912 comparison predictions reproduced.
- Original tuned RandomForest model preserved.

Status: Verified.

## DOC-003: Controlled Extension of Task 3 Notes

Classification: Planned documentation change.

Original laboratory source:
Task 7, Step 2 - Reflect.

The laboratory requires appending Task 7 reflections
to reports/task3_notes.md.

The original file was already protected by the Task 3
SHA256 manifest.

Resolution:
Preserve the original notes byte-for-byte as
reports/task3_notes.initial.md and retain the original
digest with the updated manifest path.

The original manifest is preserved privately.
The extended notes are protected by the Task 7 manifest.

Verification:
The original notes match the preceding Git revision.
All Task 3 and Task 7 checksums pass.

Status: Verified planned change.

## PKG-005: Parallel Floating-Point Prediction Differences

Classification: Unexpected reproducibility failure.

Original laboratory source:
Task 3 model configuration, Task 5 scoring,
Task 8 Step 4 exact-score comparison.

Responsible operations:
    RandomForestClassifier(..., n_jobs=2)
    pipe.predict_proba(X)[:, 1]
    cmp <(cut -d, -f9- original.csv) <(cut -d, -f9- wheel.csv)

Observed error:
    /dev/fd/63 /dev/fd/62 differ: byte 313, line 14

Observed exit code: 1.

Diagnostic results:
- Original versus wheel run 1: 182 score differences.
- Original versus wheel run 2: 358 score differences.
- Wheel run 1 versus run 2: 248 score differences.
- Maximum absolute difference: 3.3306690738754696e-16.
- Binary classification differences: zero.
- Four-decimal score differences: zero.
- All runs generated 309 alerts.

Root cause:
Parallel floating-point accumulation order introduced
tiny probability differences exposed by the enhanced
full-precision scoring implementation.

Correction:
    pipe[-1].set_params(n_jobs=1)

Only the loaded inference configuration was changed.
Parallel training and the persisted model were unchanged.

Original Task 5 source and scores were retained privately
with their original SHA256 digests.

The corrected wheel was rebuilt and independently installed.

Verification:
- Repeated single-threaded predictions exactly identical.
- Original laboratory cmp verification passed.
- All 12096 classifications unchanged.
- All 309 alerts preserved.
- All 13 original regression tests passed.

Status: Resolved and verified.

## PKG-006: Mistune and nbconvert Compatibility Failure

Classification: Unexpected transitive dependency failure.

Original laboratory source:
Task 8, Step 2.

Responsible operation:
    jupyter nbconvert --to html --execute notebooks/report.ipynb

Observed downstream errors:
- Missing reports/report.html.
- Missing notebook acceptance evidence.
- FileNotFoundError during HTML verification.
- grep exit code 2.
- Notebook recovery exit code 1.

Underlying exception:
    AttributeError: MathBlockParser object has no
    attribute parse_axt_heading.

Affected library files:
    nbconvert/filters/markdown_mistune.py
    mistune/block_parser.py

Confirmed incompatible environment:
    nbconvert 7.16.4
    mistune 3.4.0

Root cause:
Markdown parser API incompatibility between the
original pinned nbconvert version and the newer
transitive Mistune dependency.

Correction:
    python -m pip install --no-deps mistune==3.0.2

The original nbconvert version was preserved.
The compatibility dependency was pinned in requirements.txt
and recorded in requirements-lock.txt.

Verification:
- MathBlockParser initialized successfully.
- Markdown headings and bold text rendered.
- Original laboratory HTML export succeeded.
- All four Python cells executed.
- Both PNG plots embedded.
- All three model results present.
- Author attribution verified.
- HTML report size: 507811 bytes.
- Dependency consistency passed.
- All 13 regression tests passed.

The legacy compatibility pin is specific to this
laboratory and is not a general production recommendation.

Status: Resolved and verified.

## PKG-007: Wheel Dependency Metadata Verification

Classification: Unexpected additional verification failure.

Affected stage:
Task 8 corrected wheel verification.

Observed error:
    AssertionError

Observed verification exit code: 1.

The wheel itself was successfully constructed.

Responsible verification:
Direct string comparison of dependency metadata.

Correction:
Parse the wheel Requires-Dist entries using
packaging.requirements.Requirement and compare
normalized dependency names and version constraints.

This avoids rejecting equivalent metadata formatting.

All four original runtime dependency pins were retained.

Verification:
- Wheel source matches project source.
- All four dependency constraints verified.
- Both console entry points verified.
- Independent installation passed.
- Exact prediction parity passed.

Status: Resolved and verified.

## DOC-005: Headless Notebook Accessibility Warning

Classification: Nonfatal report accessibility limitation.

Observed warning:
    Alternative text is missing on 2 image(s).

The original notebook embeds both plots using
IPython.display.Image without descriptive alternative text.

Both images were successfully rendered and independently
verified. HTML generation completed successfully.

This warning does not affect numerical results or the
original laboratory acceptance requirements.

Future improvement:
Provide descriptive alternative text for embedded plots.

Status: Documented nonfatal limitation.

## PKG-008: Independent Wheel Deployment

Classification: Packaging and deployment verification.

The corrected metricsad 0.1.0 wheel was independently
installed outside the development source directory.

Runtime constraints matched the development environment.

Verification:
- Package imported from the temporary site-packages.
- Dependency consistency passed.
- All 12096 probability values exactly identical.
- Complete CSV output byte-for-byte identical.
- All 309 anomaly alerts reproduced.
- Temporary virtual environment removed.

Status: Verified.

## DRIFT-001: Original Undrifted Gate Expectation Not Met

Classification: Synthetic dataset expectation discrepancy.

Original laboratory source:
Challenge Extension, requirement 5.

Responsible operations:
    generate(days=7, seed=7, start="2024-02-01")
    population_stability_index(reference, recent)
    any(metric["psi"] > 0.2 for metric in results.values())

Expected original undrifted exit code: 0.
Actual original undrifted exit code: 1.

Actual undrifted PSI:
- CPU: 0.128493
- Memory: 0.326758
- Disk I/O: 0.353119
- Network: 0.284418
- Latency: 0.061572

Memory, disk I/O and network exceed the threshold even
without the deliberate CPU and network modifications.

The independently seeded synthetic weeks have different
empirical distributions. Different generator seeds and
host baselines are possible contributors.

Resolution:
Retain the original datasets and PSI threshold of 0.2.
Preserve the original laboratory assertion as a strict
pytest expected failure rather than conceal the result.

Additional stable control:
    original_withheld_test_period

Verified stable-control gate exit code: 0.
Verified deliberately drifted gate exit code: 1.

Final automated regression result:
18 passed, 1 expected failure, zero unexpected failures.

Status: Documented limitation; original clean-week
expectation remains unmet.

## DRIFT-002: Deliberate Distribution Shift Detection

Classification: Verified challenge functionality.

The prescribed seed-99 week was generated, CPU was
increased by 10 and network throughput multiplied by 1.6.

Actual drifted PSI:
- CPU: 0.820555
- Memory: 0.021311
- Disk I/O: 0.369726
- Network: 0.897185
- Latency: 0.008804

The drift gate returned the prescribed exit code 1.
Alerts increased from 309 to 326.
False positives increased from zero to five.

Different generator seeds limit causal attribution
of the alert-rate change to the deliberate shifts alone.

Status: Verified.

## ML-008: Controlled Retraining Stretch Challenge

Classification: Verified additional engineering functionality.

Responsible operation:
    python scripts/drift_check.py --retrain

The original tuned hyperparameters were retained.

Chronological partitions:
- Training: 6912 observations.
- Validation: 1728 observations.
- Test: 3456 observations.

Both models were evaluated on identical held-out data.

Champion F1: 0.961165.
Candidate F1: 0.960784.

Champion average precision: 0.995482.
Candidate average precision: 0.997115.

The candidate improved precision and average precision
but slightly reduced recall and F1.

Decision:
Retain the original champion. No automatic promotion.

Both sets of held-out predictions were independently
reproduced. Original champion checksums remained unchanged.

Status: Verified.
