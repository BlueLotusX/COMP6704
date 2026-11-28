#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=${COMP6704_PYTHON:-python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1
export MPLCONFIGDIR="$PWD/artifacts/matplotlib"
"$python_bin" -u scripts/prepare_data.py --stage train
"$python_bin" -m pytest -q tests/test_verification.py | tee artifacts/pytest.txt
if [[ ! -f artifacts/device_benchmark.json ]]; then
    "$python_bin" -u scripts/benchmark.py
fi
"$python_bin" -u scripts/run_experiments.py --phase fit
"$python_bin" -u scripts/prepare_data.py --stage test
"$python_bin" -u scripts/run_experiments.py --phase evaluate
"$python_bin" -u scripts/make_figures_tables.py
"$python_bin" -u scripts/verify_outputs.py
