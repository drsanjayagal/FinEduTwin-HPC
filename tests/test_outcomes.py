"""Outcome labels must be deterministic from stored features."""

from __future__ import annotations

import polars as pl

from fin_edutwin.config import load_config


def test_student_success_label_deterministic(generated_dataset):
    """student_success_label == (current_semester_cgpa >= threshold) & (backlog == 0)."""
    cfg = load_config("configs/default.yaml")
    threshold = cfg.outcome_thresholds.student_success_cgpa

    files = list(
        (generated_dataset / "facts/student_academic").rglob("*.parquet")
    )
    df = pl.concat([pl.read_parquet(f) for f in files])

    expected = (
        (pl.col("current_semester_cgpa") >= threshold)
        & (pl.col("backlog_count") == 0)
    ).cast(pl.Int8)
    inconsistent = df.filter(pl.col("student_success_label") != expected)
    assert inconsistent.height == 0, (
        f"{inconsistent.height} rows have inconsistent student_success_label"
    )


def test_institutional_risk_label_deterministic(generated_dataset):
    """institutional_financial_risk_label == (risk_score >= threshold)."""
    cfg = load_config("configs/default.yaml")
    threshold = cfg.outcome_thresholds.institutional_risk_high

    files = list(
        (generated_dataset / "facts/institutional_financial").rglob("*.parquet")
    )
    df = pl.concat([pl.read_parquet(f) for f in files])

    expected = (
        pl.when(pl.col("institutional_financial_risk_score") >= threshold)
        .then(pl.lit("high_risk"))
        .otherwise(pl.lit("low_risk"))
    )
    inconsistent = df.filter(
        pl.col("institutional_financial_risk_label") != expected
    )
    assert inconsistent.height == 0, (
        f"{inconsistent.height} rows have inconsistent institutional_financial_risk_label"
    )


def test_success_rate_plausible(generated_dataset):
    """At least some students should succeed and some should not."""
    files = list(
        (generated_dataset / "facts/student_academic").rglob("*.parquet")
    )
    df = pl.concat([pl.read_parquet(f) for f in files])
    rate = df["student_success_label"].mean()
    assert 0.05 < rate < 0.95, f"implausible success rate: {rate}"