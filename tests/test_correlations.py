"""Verify the *causal* relationships the generators claim to enforce."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from fin_edutwin.config import load_config
from fin_edutwin.pipelines.generation_pipeline import GenerationPipeline


def _generate(tmp_path: Path):
    cfg = load_config("configs/development.yaml", overrides={
        "target_student_term_records": 20000,
        "batch_student_size": 5000,
        "random_seed": 777,
        "checkpoint_dir": str(tmp_path / "ckpt"),
    })
    out = tmp_path / "data"
    GenerationPipeline(cfg, out).run(resume=False)
    return out


def test_attendance_correlates_with_performance(tmp_path: Path):
    out = _generate(tmp_path)
    dfs = [pl.read_parquet(f) for f in (out / "facts/student_academic").rglob("*.parquet")]
    df = pl.concat(dfs)
    corr = np.corrcoef(df["attendance_percentage"], df["examination_score"])[0, 1]
    assert corr > 0.25, f"attendance→exam corr too weak: {corr}"


def test_financial_stress_correlates_with_dropout_risk(tmp_path: Path):
    out = _generate(tmp_path)
    acad = pl.concat([pl.read_parquet(f) for f in (out / "facts/student_academic").rglob("*.parquet")])
    fin = pl.concat([pl.read_parquet(f) for f in (out / "facts/student_financial").rglob("*.parquet")])
    merged = acad.join(fin.select(["student_id", "academic_year", "academic_term",
                                   "financial_stress_index"]),
                       on=["student_id", "academic_year", "academic_term"], how="inner")
    corr = np.corrcoef(merged["financial_stress_index"], merged["dropout_risk_score"])[0, 1]
    assert corr > 0.15, f"financial_stress→dropout_risk corr too weak: {corr}"


def test_cgpa_autocorrelates_over_time(tmp_path: Path):
    out = _generate(tmp_path)
    acad = pl.concat([pl.read_parquet(f) for f in (out / "facts/student_academic").rglob("*.parquet")])
    # sort by student and term, compute lag correlation
    acad = acad.sort(["student_id", "academic_year", "academic_term"])
    # only consecutive records per student
    nxt = acad.with_columns(pl.col("current_semester_cgpa").shift(-1).over("student_id").alias("next_cgpa"))
    nxt = nxt.drop_nulls("next_cgpa")
    corr = np.corrcoef(nxt["current_semester_cgpa"], nxt["next_cgpa"])[0, 1]
    assert corr > 0.5, f"CGPA autocorrelation too weak: {corr}"