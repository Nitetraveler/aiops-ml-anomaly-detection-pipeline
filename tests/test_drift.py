"""Drift gate regression tests and original lab discrepancy."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from metricsad.data import load_csv, time_split

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location(
    "drift_check",
    ROOT / "scripts/drift_check.py",
)

drift = importlib.util.module_from_spec(spec)
spec.loader.exec_module(drift)


@pytest.fixture(scope="module")
def reference():
    train, _, _ = time_split(
        load_csv(ROOT / "data/metrics.csv")
    )
    return train


def test_identical_distribution_psi():
    values = np.linspace(0, 100, 1000)

    assert drift.population_stability_index(
        values, values
    ) == pytest.approx(0.0)


def test_independent_stable_distribution():
    reference = np.linspace(0, 100, 1000)
    recent = reference + 0.01

    psi = drift.population_stability_index(
        reference, recent
    )

    assert psi < 0.2


def test_gate_exact_boundary():
    assert not drift.gate_failed({
        "cpu": {"psi": 0.2}
    })

    assert drift.gate_failed({
        "cpu": {"psi": 0.200001}
    })


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "DRIFT-001: original seed-7 new_week.csv exceeds "
        "PSI 0.2 for memory, disk_io and net"
    ),
)
def test_original_undrifted_week_passes_gate(reference):
    recent = load_csv(ROOT / "data/new_week.csv")
    results = drift.calculate_drift(reference, recent)

    # Preserve the original laboratory expectation.
    assert not drift.gate_failed(results)


def test_actual_undrifted_distribution(reference):
    recent = load_csv(ROOT / "data/new_week.csv")
    results = drift.calculate_drift(reference, recent)

    flagged = {
        name for name, values in results.items()
        if values["psi"] > 0.2
    }

    assert flagged == {"mem", "disk_io", "net"}
    assert drift.gate_failed(results)


def test_drifted_week_fails_gate(reference):
    recent = drift.make_drifted_week()

    results = drift.calculate_drift(reference, recent)

    assert results["cpu"]["psi"] > 0.2
    assert results["net"]["psi"] > 0.2
    assert drift.gate_failed(results)
