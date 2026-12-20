"""Fairness audit — outcome distributions across demographic groups.

CRITICAL DISCLAIMER: These are synthetic-group metrics only. They do NOT
establish real-world validity, and formal differential privacy has NOT been
implemented. Reported separately from any formal fairness guarantee.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


def validate_fairness(root: Path, sample_size: int = 50_000) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root),
        "sample_size": sample_size,
        "disclaimer": (
            "Synthetic-group fairness metrics only. Not evidence of real-world "
            "validity. Formal differential privacy not implemented."
        ),
        "groups": {}, "findings": [], "passed": True,
    }

    students_path = root / "dimensions" / "students" / "students.parquet"
    acad_dir = root / "facts" / "student_academic"
    if not students_path.exists() or not acad_dir.exists():
        report["findings"].append({"issue": "required tables missing"})
        report["passed"] = False
        return _write(root, report)

    students = pl.read_parquet(students_path)
    if students.height > sample_size:
        students = students.sample(n=sample_size, seed=42)

    acad_files = sorted(acad_dir.rglob("*.parquet"))
    if not acad_files:
        report["findings"].append({"issue": "no academic files"})
        report["passed"] = False
        return _write(root, report)

    sids = students["student_id"].to_list()
    acad = (
        pl.scan_parquet([str(f) for f in acad_files])
        .filter(pl.col("student_id").is_in(sids))
        .select(["student_id", "current_semester_cgpa", "student_success_label"])
        .group_by("student_id")
        .agg([
            pl.col("student_success_label").mean().alias("_success_rate"),
            pl.col("current_semester_cgpa").mean().alias("_avg_cgpa"),
            pl.len().alias("_n_terms"),
        ])
        .collect()
    )

    merged = students.join(acad, on="student_id", how="inner")
    if merged.height == 0:
        report["findings"].append({"issue": "no matching academic records"})
        report["passed"] = False
        return _write(root, report)

    for group_col in ("gender_category", "socioeconomic_category",
                      "first_generation_student"):
        if group_col not in merged.columns:
            continue
        per_group = {}
        for gval in merged[group_col].drop_nulls().unique().to_list():
            sub = merged.filter(pl.col(group_col) == gval)
            if sub.height == 0:
                continue
            per_group[str(gval)] = {
                "n_students": sub.height,
                "avg_cgpa": round(float(sub["_avg_cgpa"].mean()), 3),
                "selection_rate": round(float(sub["_success_rate"].mean()), 4),
            }

        rates = [g["selection_rate"] for g in per_group.values()
                 if g["n_students"] >= 30]  # suppress tiny groups
        dp_diff = round(max(rates) - min(rates), 4) if len(rates) >= 2 else 0.0

        report["groups"][group_col] = {
            "per_group": per_group,
            "demographic_parity_difference": dp_diff,
        }

    # Fairness audit is descriptive — no automatic pass/fail on DP.
    report["passed"] = True
    return _write(root, report)


def _write(root: Path, report: dict) -> dict:
    out_dir = root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fairness_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report