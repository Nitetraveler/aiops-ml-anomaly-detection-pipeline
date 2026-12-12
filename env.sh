#!/usr/bin/env bash

cd "$HOME/aiops-lab/metricsad-project"

source .venv/bin/activate

export MPLBACKEND=Agg
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
