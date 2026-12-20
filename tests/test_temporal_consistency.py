"""Verify temporal invariants in the generated data."""

from __future__ import annotations

import polars as pl


def _load_academic(root):
    files = list((root / "facts" / "student_academic").rglob("*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files]).sort(
        ["student_id", "academic_year", "academic_term"]
    )


def test_semester_number_increments(generated_dataset):
    df = _load_academic(generated_dataset)
    with_lag = df.with_columns(
        pl.col("semester_number").shift(1).over("student_id").alias("_prev")
    )
    bad = with_lag.filter(
        pl.col("_prev").is_not_null()
        & (pl.col("semester_number") != pl.col("_prev") + 1)
    )
    assert bad.height == 0, f"{bad.height} rows have non-incrementing semester_number"


def test_no_rows_after_dropout(generated_dataset):
    df = _load_academic(generated_dataset)
    dropped = (
        df.filter(pl.col("retention_status") == "Dropped")
        .select(["student_id", "semester_number"])
        .rename({"semester_number": "_drop_sem"})
    )
    joined = df.join(dropped, on="student_id", how="inner")
    after = joined.filter(pl.col("semester_number") > pl.col("_drop_sem"))
    assert after.height == 0, f"{after.height} rows exist after a dropout term"


def test_previous_cgpa_matches_lag(generated_dataset):
    df = _load_academic(generated_dataset)
    with_lag = df.with_columns(
        pl.col("current_semester_cgpa").shift(1).over("student_id").alias("_prev")
    )
    bad = with_lag.filter(
        pl.col("_prev").is_not_null()
        & pl.col("previous_semester_cgpa").is_not_null()
        & ((pl.col("previous_semester_cgpa") - pl.col("_prev")).abs() > 1e-4)
    )
    assert bad.height == 0, f"{bad.height} rows have inconsistent previous_semester_cgpa"