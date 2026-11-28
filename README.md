# Minimax optimization for text guardrails

COMP 6704, Advanced Topics in Optimization. This repository compares projected minimax solvers on synthetic saddle problems, sample-reweighted logistic classification, and bounded perturbations of frozen text embeddings.

## Reproduce

Use Python 3.13 with the dependencies in [environment.yml](environment.yml). Data preparation needs Hugging Face access and a CUDA-visible NVIDIA GPU. The output audit uses the Poppler commands `pdfinfo`, `pdffonts`, `pdfimages`, and `pdftotext`.

```bash
conda env create -f environment.yml
conda activate comp6704-minimax
bash scripts/reproduce.sh
```

The script accepts `COMP6704_PYTHON` to select an existing interpreter. It prepares embeddings, runs the numerical tests, benchmarks float64 compute, tunes and fits all models, then evaluates the frozen fits on held-out data. Completed outputs are reused. Start with an empty `artifacts/` directory for a fresh run.

```bash
python scripts/prepare_data.py --stage train
python -m pytest -q tests/test_verification.py
python scripts/verify_outputs.py
```

## Data and protocol

| Source | Pinned revision |
|---|---|
| BeaverTails 30K | `8401fe609d288129cc684a9b3be6a93e41cfe678` |
| Safe-Guard Prompt Injection | `a3a877d608f37b7d20d9945671902df895ecdb46` |
| all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |

BeaverTails combines both 30K release files, deduplicates pairs, and groups normalized prompts before a seed-0 70/15/15 group split. The official split overlap audit is retained in metadata. Safe-Guard uses a grouped validation split and excludes official test prompts shared with training. Mean pooling and normalization produce 384-dimensional embeddings, which are centered using training data only.

[configs/suite.json](configs/suite.json) records paired seeds, budgets, radii, and calibration candidates. Step choices use seed-0 validation. The strongly concave regime additionally screens training trajectories with full-ball Hessian bounds. Test thresholds are frozen on validation F1. Robust AUC ranks per-sample PGD-20 malicious scores against clean benign scores.

## Source and outputs

- `src/` contains data preparation, objectives, solvers, metrics, and plotting styles.
- `scripts/` contains the preparation, experiment, plotting, and audit entry points.
- `tests/` checks gradients, projections, duality gap bounds, curvature, group isolation, and oracle counts.
- `artifacts/` holds ignored embeddings, fit and evaluation logs, and `summary.json`. Reproduction creates figures and table snippets locally under the ignored `report/` directory.

Optimizer oracle calls and timings are separate from diagnostic and attack calls. The code retains the empirical distributional gap bounds, the Hessian certificates, and the raw values used in the figures.
