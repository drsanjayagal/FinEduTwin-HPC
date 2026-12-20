"""Pairwise correlations among academic + financial features.

Sampling is done by *student_id*, not by row: we pick a few thousand
students and load all their term rows from both fact tables. This keeps
the academic↔financial join valid (every academic row has a matching
financial row) and bounds memory to one student's worth of terms per
sampled student.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from .sampling import sample_entity_ids

_ACADEMIC_FEATURES = [
    "attendance_percentage", "internal_assessment_score",
    "examination_score", "assignment_completion_rate",
    "learning_engagement_index", "previous_semester_cgpa",
    "current_semester_cgpa", "course_load", "backlog_count",
    "academic_stress_proxy", "dropout_risk_score",
]

_FINANCIAL_FEATURES = [
    "tuition_fee", "scholarship_amount", "outstanding_fee",
    "payment_delay_days", "fee_payment_ratio", "financial_stress_index",
]

_N_STUDENTS_TO_SAMPLE = 5_000


def analyze_correlations(root: Path, sample_size: int = 50_000) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root),
        "sample_size": sample_size,
        "matrices": {},
    }

    acad_dir = root / "facts/student_academic"
    fin_dir = root / "facts/student_financial"
    acad_files = sorted(acad_dir.rglob("*.parquet")) if acad_dir.exists() else []
    fin_files = sorted(fin_dir.rglob("*.parquet")) if fin_dir.exists() else []

    if not acad_files or not fin_files:
        report["status"] = "missing fact tables"
        _write(root, "correlation_analysis.json", report)
        return report

    avail_a = set(pl.scan_parquet(str(acad_files[0])).collect_schema().names())
    avail_f = set(pl.scan_parquet(str(fin_files[0])).collect_schema().names())
    keep_a = [c for c in _ACADEMIC_FEATURES if c in avail_a]
    keep_f = [c for c in _FINANCIAL_FEATURES if c in avail_f]

    key = ["student_id", "academic_year", "academic_term"]

    sampled_ids = sample_entity_ids(
        acad_files, "student_id", n_ids=_N_STUDENTS_TO_SAMPLE, seed=42
    )
    if not sampled_ids:
        report["status"] = "no students sampled"
        _write(root, "correlation_analysis.json", report)
        return report

    acad = (
        pl.scan_parquet([str(f) for f in acad_files])
        .filter(pl.col("student_id").is_in(sampled_ids))
        .select(key + keep_a)
        .collect()
    )
    fin = (
        pl.scan_parquet([str(f) for f in fin_files])
        .filter(pl.col("student_id").is_in(sampled_ids))
        .select(key + keep_f)
        .collect()
    )
    merged = acad.join(fin, on=key, how="inner")

    if merged.height > sample_size:
        merged = merged.sample(n=sample_size, seed=42)

    if merged.height < 100:
        report["status"] = f"insufficient joined rows: {merged.height}"
        _write(root, "correlation_analysis.json", report)
        return report

    report["n_students_sampled"] = len(sampled_ids)
    report["n_joined"] = merged.height

    report["matrices"]["academic"] = _matrix(merged, keep_a)
    report["matrices"]["financial"] = _matrix(merged, keep_f)
    report["matrices"]["cross_domain"] = _cross_matrix(merged, keep_a, keep_f)

    _write(root, "correlation_analysis.json", report)
    return report


def _matrix(df: pl.DataFrame, cols: list[str]) -> dict[str, dict[str, float]]:
    sub = df.select(cols).drop_nulls()
    if sub.height < 4:
        return {}
    arr = sub.to_numpy()
    corr = np.corrcoef(arr, rowvar=False)
    return {
        a: {b: round(float(corr[i, j]), 4) for j, b in enumerate(cols)}
        for i, a in enumerate(cols)
    }


def _cross_matrix(
    df: pl.DataFrame, a_cols: list[str], b_cols: list[str]
) -> dict[str, dict[str, float]]:
    sub = df.select(a_cols + b_cols).drop_nulls()
    if sub.height < 4:
        return {}
    out: dict[str, dict[str, float]] = {}
    for a in a_cols:
        out[a] = {}
        x = sub[a].to_numpy()
        if np.std(x) == 0:
            continue
        for b in b_cols:
            y = sub[b].to_numpy()
            if np.std(y) > 0:
                out[a][b] = round(float(np.corrcoef(x, y)[0, 1]), 4)
    return out


def _write(root: Path, name: str, report: dict) -> None:
    out = root / "reports" / "analytics"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")