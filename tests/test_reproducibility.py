"""Reproducibility tests — the single most important property of a synthetic
data pipeline.

* Same seed → same output (bit-identical on numeric columns).
* Different seed → different output (verified without assuming matching shapes,
  since stochastic dropout makes per-partition row counts seed-dependent).
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fin_edutwin.config import load_config
from fin_edutwin.pipelines.generation_pipeline import GenerationPipeline


def _small_config(tmp_path: Path, seed: int = 12345):
    """Build a small, self-contained config for a reproducibility test.

    Using small batch sizes keeps the test under ~2 seconds per generation.
    Each call gets its own checkpoint dir so tests are independent.
    """
    return load_config(
        "configs/development.yaml",
        overrides={
            "target_student_term_records": 2000,
            "batch_student_size": 500,
            "number_of_institutions": 3,
            "number_of_programmes": 10,
            "random_seed": seed,
            "checkpoint_dir": str(tmp_path / "ckpt"),
        },
    )


def test_same_seed_same_output(tmp_path: Path) -> None:
    """Two runs with the same seed must produce bit-identical data.

    We compare numeric columns with a strict tolerance rather than requiring
    byte-identical Parquet files — different Polars versions can order
    row groups differently, but the *values* must be identical.
    """
    cfg1 = _small_config(tmp_path / "run1", seed=12345)
    out1 = tmp_path / "run1" / "data"
    GenerationPipeline(cfg1, out1).run(resume=False)

    cfg2 = _small_config(tmp_path / "run2", seed=12345)
    out2 = tmp_path / "run2" / "data"
    GenerationPipeline(cfg2, out2).run(resume=False)

    files1 = sorted((out1 / "facts/student_academic").rglob("*.parquet"))
    files2 = sorted((out2 / "facts/student_academic").rglob("*.parquet"))
    assert len(files1) == len(files2), "partition count diverged across identical seeds"
    assert len(files1) > 0, "no partition files produced"

    for f1, f2 in zip(files1, files2):
        d1 = pl.read_parquet(f1).sort(["student_id", "academic_year", "academic_term"])
        d2 = pl.read_parquet(f2).sort(["student_id", "academic_year", "academic_term"])
        assert d1.shape == d2.shape, (
            f"shape mismatch for same seed: {d1.shape} vs {d2.shape}"
        )
        for col in ("current_semester_cgpa", "attendance_percentage",
                    "examination_score", "dropout_risk_score"):
            max_diff = float((d1[col] - d2[col]).abs().max())
            assert max_diff < 1e-6, f"seed did not reproduce {col} (max_diff={max_diff})"


def test_different_seed_different_output(tmp_path: Path) -> None:
    """Different seeds must produce different data.

    We cannot compare per-file because stochastic dropout makes partition
    sizes seed-dependent (e.g. 18 vs 22 rows in the first partition). Two
    datasets are different if either (a) their total shape differs, or
    (b) they have the same shape but differ in at least one value. Only
    when both shape AND values match is the RNG failing to be seed-driven.
    """
    cfg1 = _small_config(tmp_path / "run1", seed=12345)
    out1 = tmp_path / "run1" / "data"
    GenerationPipeline(cfg1, out1).run(resume=False)

    cfg2 = _small_config(tmp_path / "run2", seed=99999)
    out2 = tmp_path / "run2" / "data"
    GenerationPipeline(cfg2, out2).run(resume=False)

    files1 = sorted((out1 / "facts/student_academic").rglob("*.parquet"))
    files2 = sorted((out2 / "facts/student_academic").rglob("*.parquet"))
    all1 = pl.concat([pl.read_parquet(f) for f in files1])
    all2 = pl.concat([pl.read_parquet(f) for f in files2])

    if all1.shape != all2.shape:
        # Shape difference is direct evidence the seeds behaved differently.
        return

    # Same shape → must differ in values to prove seed-dependence.
    s1 = all1.sort(["student_id", "academic_year", "academic_term"])
    s2 = all2.sort(["student_id", "academic_year", "academic_term"])
    assert not s1.equals(s2), (
        "Different seeds produced identical datasets — RNG is not seed-dependent"
    )