"""Temporal trends — how outcomes evolve over academic years and terms."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


def analyze_temporal(root: Path) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {"root": str(root), "trends": {}}

    acad_dir = root / "facts/student_academic"
    if not acad_dir.exists():
        report["status"] = "missing student_academic"
        _write(root, "temporal_analysis.json", report)
        return report

    files = sorted(acad_dir.rglob("*.parquet"))
    if not files:
        report["status"] = "no partition files"
        _write(root, "temporal_analysis.json", report)
        return report

    lf = pl.scan_parquet([str(f) for f in files])

    # Group by year+term — small output regardless of dataset size
    trends = (
        lf.group_by(["academic_year", "academic_term"])
        .agg([
            pl.len().alias("n_records"),
            pl.col("current_semester_cgpa").mean().round(3).alias("avg_cgpa"),
            pl.col("attendance_percentage").mean().round(2).alias("avg_attendance"),
            pl.col("dropout_risk_score").mean().round(4).alias("avg_dropout_risk"),
            pl.col("student_success_label").mean().round(4).alias("success_rate"),
            pl.col("examination_score").mean().round(2).alias("avg_exam_score"),
        ])
        .sort(["academic_year", "academic_term"])
        .collect()
    )

    report["trends"]["student_academic"] = trends.to_dicts()

    # Institutional financial trends
    inst_dir = root / "facts/institutional_financial"
    if inst_dir.exists():
        inst_files = sorted(inst_dir.rglob("*.parquet"))
        if inst_files:
            inst = (
                pl.scan_parquet([str(f) for f in inst_files])
                .group_by(["academic_year", "academic_term"])
                .agg([
                    pl.len().alias("n_institutions"),
                    pl.col("operating_margin").mean().round(4).alias("avg_margin"),
                    pl.col("liquidity_ratio").mean().round(3).alias("avg_liquidity"),
                    pl.col("institutional_financial_risk_score").mean().round(4)
                        .alias("avg_risk_score"),
                    pl.col("total_enrolment").sum().alias("total_enrolment"),
                ])
                .sort(["academic_year", "academic_term"])
                .collect()
            )
            report["trends"]["institutional_financial"] = inst.to_dicts()

    _write(root, "temporal_analysis.json", report)
    return report


def _write(root: Path, name: str, report: dict) -> None:
    out = root / "reports" / "analytics"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")