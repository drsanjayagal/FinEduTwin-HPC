
---

## 5. `README.md` (final)

```markdown
# FinEduTwin-HPC

**A Scalable Synthetic Academic–Financial Data Generation and Research Benchmark Framework**

[![Tests](https://img.shields.io/badge/tests-41%20passing-brightgreen)](tests/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Version](https://img.shields.io/badge/version-0.1.0-blue)](CHANGELOG.md)

## What this is

FinEduTwin-HPC is a locally executable, research-grade Python system for
generating **100M+ synthetic student-term records** with realistic temporal
dynamics, cross-variable correlations, and joint academic–financial outcome
targets. It supports research on:

- **Joint prediction** of student success and institutional financial risk
- **Digital twin experimentation** (counterfactual institutional scenarios)
- **Explainable ML** on tabular data with clean feature/label separation
- **Reproducible large-scale benchmarking** on academic–financial datasets

The repository contains the complete generation engine, seven-validator
validation suite, five analytics modules, twelve runnable scripts,
thirteen documentation files, and forty-one passing tests.

> **Synthetic data, not formally private.** Records are synthetic and no
> real student or institution data is used. This is **not** a differential
> privacy release. See [`docs/PRIVACY_AND_ETHICS.md`](docs/PRIVACY_AND_ETHICS.md).

## Status

| Milestone | Config | Requested | Actual rows |
|---|---|---|---|
| Development | `configs/development.yaml` | 10,000 | 12,793 |
| Validation | `configs/validation.yaml` | 1,000,000 | 1,284,465 |
| Medium | `configs/medium_10m.yaml` | 10,000,000 | 12,816,742 |
| **Full scale** | `configs/full_scale_100m.yaml` | 100,000,000 | **128,163,629** |

All 41 tests pass. Full validation suite (7 validators) passes at 10M and
100M scale — see `<dataset_root>/validation/validation_summary.json`.

## Quick start

### Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install --upgrade pip

# Binary wheels only (avoids a C compiler on Windows)
pip install numpy polars pyarrow scipy scikit-learn --only-binary=:all:
pip install psutil pydantic PyYAML tqdm click pytest pytest-cov

# Install the package itself
pip install -e . --no-deps