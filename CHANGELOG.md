# Changelog

All notable changes to FinEduTwin-HPC are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/); versioning follows
[Semantic Versioning](https://semver.org/).

## [0.1.0] — 2025-01-01

First release. 100M+ student-term synthetic dataset generated and validated.

### Added — generation

- Modular generation pipeline (`fin_edutwin.pipelines.generation_pipeline`)
  with memory-bounded streaming (never loads the full dataset into RAM).
- Streaming student-term temporal simulator (`temporal_generator.simulate_cohort_terms`)
  — vectorized NumPy, causal across terms, no future leakage.
- Dimension generators (`institution`, `programme`, `student`).
- Institutional financial generator with transparent accounting identities
  (revenue = Σ tuition + research + government grant; margin derived
  from operating surplus; risk score a monotone logistic of margin,
  liquidity, and volatility).
- Institutional scenario generator (counterfactual digital-twin baselines).
- Deterministic RNG derivation via `np.random.SeedSequence([master_seed, batch_id])`.
  Reserved high batch ids for dimension and institutional tables prevent
  stream reuse.
- Configurable batch size; batch size affects runtime and RAM, not the
  generated data.
- Staging → partition-pass output architecture; atomic manifest writes.
- Checkpoint-per-batch with `resume` support and staging pruning so a
  crash between "write" and "checkpoint" cannot leave a stale file.
- Manifest records reconciled row counts by reading Parquet metadata.
  Requested counts are never reported as completed.

### Added — validation

- Seven-validator suite: structural, statistical, temporal, referential,
  fairness, privacy, leakage.
- `python -m fin_edutwin.cli validate --full --strict` runs all seven and
  writes machine-readable JSON plus a Markdown mirror.
- Leakage validator enforces label determinism from stored features
  (targets: `student_success_label`, `institutional_financial_risk_label`).
  Boundary tolerance handles the case where a label was computed on an
  unrounded value but the value was stored rounded. Current generators
  compute labels on the stored rounded value, so boundary skips are zero
  in datasets generated after the fix.

### Added — analytics

- `python -m fin_edutwin.cli analyze` writes five reports:
  `dataset_summary.json`, `dataset_profile.json`,
  `distribution_analysis.json`, `correlation_analysis.json`,
  `temporal_analysis.json`.
- Memory-bounded file-sampling helper (`analytics.sampling.sample_from_files`)
  so analyses run against 100M-row datasets within the same RAM budget as
  the generator.

### Added — tooling

- CLI (`fin-edutwin`) with `generate`, `resume`, `validate`, `analyze`,
  `report`, `system-info`.
- `--dry-run`, `--overwrite` (with explicit cleanup of pipeline-owned
  subdirectories), `--strict` (non-zero exit on validation failure).
- Twelve runnable scripts under `scripts/` (environment check, generation
  at each scale, resume, validate, data dictionary, quality report,
  visualization, finalization).
- 41 tests passing: config layering, generators, schemas, temporal
  consistency, storage, validation, referential integrity, outcomes,
  checkpoint/resume, reproducibility, correlations.

### Added — documentation

Thirteen documents under `docs/`: architecture, data dictionary, generation
methodology, dataset card, privacy and ethics, validation protocol,
reproducibility, performance benchmarking, execution guides (Windows /
Linux), HPC deployment, research mapping, release checklist.

### Fixed

- Config loading layers profile-on-default correctly (development.yaml /
  validation.yaml / etc. now overlay `configs/default.yaml` instead of
  requiring a full config).
- Partition-pass writes to `facts/<table>/`, not the output root.
- `--overwrite` clears `_staging`, `facts`, `dimensions`, `scenarios`,
  `metadata`, `validation`, `reports` before regeneration.
- Institutional financial aggregation no longer double-counts freshly
  generated batches (merge logic distinguishes fresh vs resumed batches).
- Reserved RNG batch ids replace negative ones (SeedSequence requires
  non-negative integers).
- `student_success_label` and `institutional_financial_risk_label` are
  computed from the stored rounded value, making them deterministic from
  stored features.
- Analytics sampling no longer tries `LazyFrame.sample()` (not present in
  Polars 2.x); uses bounded per-partition reads instead.
- `configs/schema.yaml` uses block-style YAML throughout (avoids the
  `key:{...}` ambiguity that PyYAML rejects).

### Known limitations

- No formal differential privacy. Records are synthetic, not a DP release.
- Single-node generation only; `parallel_workers` is reserved for future
  work.
- No cross-batch student migration (transfers are not modelled).
- Absolute feature levels (attendance, exam score) are conservative
  relative to typical real-world data; relationships between variables
  are realistic. See `docs/DATA_GENERATION_METHODOLOGY.md`.

## Scale milestones reached

| Config | Requested | Actual student-term rows |
|---|---|---|
| `development.yaml` | 10,000 | 12,793 |
| `validation.yaml` | 1,000,000 | 1,284,465 |
| `medium_10m.yaml` | 10,000,000 | 12,816,742 |
| `full_scale_100m.yaml` | 100,000,000 | **128,163,629** |

Full 100M validation result: see `<dataset_root>/validation/validation_summary.json`.

### Dataset provenance

- Generator version: 0.1.0
- Random seed: 20240101
- Config snapshot: embedded in `<dataset_root>/metadata/generation_manifest.json`

[Unreleased]: https://github.com/<your-org>/FinEduTwin-HPC/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/<your-org>/FinEduTwin-HPC/releases/tag/v0.1.0