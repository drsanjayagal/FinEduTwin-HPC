"""Temporal validation — chronology, transitions, causal consistency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


def validate_temporal(root: Path, n_students: int = 5_000) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root), "students_sampled": 0,
        "checks": [], "findings": [], "passed": True,
    }

    acad_dir = root / "facts" / "student_academic"
    if not acad_dir.exists():
        report["findings"].append({"issue": "student_academic missing"})
        report["passed"] = False
        return _write(root, report)

    files = sorted(acad_dir.rglob("*.parquet"))
    if not files:
        report["findings"].append({"issue": "no partition files"})
        report["passed"] = False
        return _write(root, report)

    # Sample students *first*, then filter — cheap even on 128M rows
    all_ids = (
        pl.scan_parquet([str(f) for f in files])
        .select("student_id").unique().collect()
    )
    sampled = all_ids["student_id"].to_list()[:n_students]
    report["students_sampled"] = len(sampled)

    sub = (
        pl.scan_parquet([str(f) for f in files])
        .filter(pl.col("student_id").is_in(sampled))
        .collect()
        .sort(["student_id", "academic_year", "academic_term"])
    )

    # Check 1 — semester_number increments by 1 per term
    with_lag = sub.with_columns([
        pl.col("semester_number").shift(1).over("student_id").alias("_prev_sem"),
        pl.col("current_semester_cgpa").shift(1).over("student_id").alias("_prev_cgpa"),
    ])
    bad_sem = with_lag.filter(
        pl.col("_prev_sem").is_not_null() &
        (pl.col("semester_number") != pl.col("_prev_sem") + 1)
    )
    report["checks"].append({
        "check": "semester_number increments by +1",
        "violations": bad_sem.height,
    })
    if bad_sem.height > 0:
        report["passed"] = False
        report["findings"].append({
            "issue": f"{bad_sem.height} rows violate semester_number increment"
        })

    # Check 2 — CGPA change between adjacent terms <= 2.0
    with_delta = with_lag.with_columns(
        (pl.col("current_semester_cgpa") - pl.col("_prev_cgpa")).abs().alias("_delta")
    )
    max_delta = with_delta["_delta"].max()
    report["checks"].append({
        "check": "adjacent |CGPA delta| <= 2.0",
        "max_observed": round(float(max_delta), 4) if max_delta is not None else None,
    })
    if max_delta is not None and max_delta > 2.0:
        report["passed"] = False
        report["findings"].append({
            "issue": f"CGPA delta {max_delta:.2f} exceeds 2.0"
        })

    # Check 3 — no records after a "Dropped" term for the same student
    dropped = (
        sub.filter(pl.col("retention_status") == "Dropped")
        .select(["student_id", "semester_number"])
        .rename({"semester_number": "_drop_sem"})
    )
    if dropped.height > 0:
        joined = sub.join(dropped, on="student_id", how="inner")
        after_drop = joined.filter(pl.col("semester_number") > pl.col("_drop_sem"))
        report["checks"].append({
            "check": "no records after Dropped",
            "violations": after_drop.height,
        })
        if after_drop.height > 0:
            report["passed"] = False
            report["findings"].append({
                "issue": f"{after_drop.height} rows exist after a student's dropout term"
            })

    # Check 4 — previous_semester_cgpa matches lag(current_semester_cgpa)
    mismatch = with_lag.filter(
        pl.col("_prev_cgpa").is_not_null() &
        pl.col("previous_semester_cgpa").is_not_null() &
        ((pl.col("previous_semester_cgpa") - pl.col("_prev_cgpa")).abs() > 1e-4)
    )
    report["checks"].append({
        "check": "previous_semester_cgpa equals prior current_semester_cgpa",
        "violations": mismatch.height,
    })
    if mismatch.height > 0:
        report["passed"] = False
        report["findings"].append({
            "issue": f"{mismatch.height} rows have inconsistent previous_semester_cgpa"
        })

    return _write(root, report)


def _write(root: Path, report: dict) -> dict:
    out_dir = root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "temporal_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report