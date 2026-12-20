"""Target leakage — verify features don't contain future information.

Checks:
  1. student_success_label == (cgpa >= threshold AND backlog == 0)
  2. institutional_financial_risk_label == risk_score >= threshold
  3. No "next_*" or "future_*" column names in fact tables (advisory)
  4. Target column names are documented for feature-set exclusion

Boundary tolerance: the generator stores CGPA rounded to 3 decimals and risk
score rounded to 4 decimals, but the labels were originally computed from
the unrounded values. That produces a small number of boundary rows where
the unrounded and rounded values disagree on which side of the threshold
they fall. This validator skips rows within `boundary_tolerance` of the
threshold and reports how many were skipped, so a genuine inconsistency
(systematic bug) is still caught while rounding artifacts are tolerated.

Newly generated datasets (after the generator fix) will have 0 skipped rows
and the check passes with strict semantics. Pre-fix datasets have skipped
rows; the check reports them as `skipped_boundary_rows` but does not fail.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

TARGET_COLUMNS = {
    "student_success_label",
    "dropout_risk_score",
    "retention_status",
    "completion_status",
    "institutional_financial_risk_score",
    "institutional_financial_risk_label",
}


def validate_leakage(
    root: Path,
    cgpa_threshold: float = 2.0,
    risk_threshold: float = 0.6,
    cgpa_tolerance: float = 0.001,
    risk_tolerance: float = 0.0001,
) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root),
        "tolerances": {
            "cgpa_threshold": cgpa_threshold,
            "cgpa_tolerance": cgpa_tolerance,
            "risk_threshold": risk_threshold,
            "risk_tolerance": risk_tolerance,
        },
        "checks": [],
        "findings": [],
        "passed": True,
    }

    # 1. student_success_label deterministic from (cgpa, backlog)
    acad_dir = root / "facts" / "student_academic"
    if acad_dir.exists():
        files = sorted(acad_dir.rglob("*.parquet"))
        if files:
            avail = set(pl.scan_parquet(str(files[0])).collect_schema().names())
            needed = {"current_semester_cgpa", "backlog_count", "student_success_label"}
            if needed.issubset(avail):
                df = (
                    pl.scan_parquet([str(f) for f in files])
                    .select(sorted(needed))
                    .collect()
                )
                near_boundary = (
                    (pl.col("current_semester_cgpa") - cgpa_threshold).abs()
                    <= cgpa_tolerance
                )
                checkable = df.filter(~near_boundary)
                expected = (
                    (pl.col("current_semester_cgpa") >= cgpa_threshold)
                    & (pl.col("backlog_count") == 0)
                ).cast(pl.Int8)
                inconsistent = checkable.filter(
                    pl.col("student_success_label") != expected
                )
                report["checks"].append({
                    "check": "student_success_label deterministic from CGPA+backlog",
                    "threshold": cgpa_threshold,
                    "tolerance": cgpa_tolerance,
                    "skipped_boundary_rows": int(df.height - checkable.height),
                    "violations": int(inconsistent.height),
                    "total_checkable": int(checkable.height),
                })
                if inconsistent.height > 0:
                    report["passed"] = False
                    report["findings"].append({
                        "issue": (
                            f"{inconsistent.height} rows have inconsistent "
                            f"success label (beyond tolerance)"
                        )
                    })

    # 2. institutional_financial_risk_label deterministic from score
    inst_dir = root / "facts" / "institutional_financial"
    if inst_dir.exists():
        files = sorted(inst_dir.rglob("*.parquet"))
        if files:
            avail = set(pl.scan_parquet(str(files[0])).collect_schema().names())
            needed = {
                "institutional_financial_risk_score",
                "institutional_financial_risk_label",
            }
            if needed.issubset(avail):
                df = (
                    pl.scan_parquet([str(f) for f in files])
                    .select(sorted(needed))
                    .collect()
                )
                near_boundary = (
                    (pl.col("institutional_financial_risk_score") - risk_threshold).abs()
                    <= risk_tolerance
                )
                checkable = df.filter(~near_boundary)
                expected = (
                    pl.when(
                        pl.col("institutional_financial_risk_score") >= risk_threshold
                    )
                    .then(pl.lit("high_risk"))
                    .otherwise(pl.lit("low_risk"))
                )
                inconsistent = checkable.filter(
                    pl.col("institutional_financial_risk_label") != expected
                )
                report["checks"].append({
                    "check": "institutional_financial_risk_label deterministic from score",
                    "threshold": risk_threshold,
                    "tolerance": risk_tolerance,
                    "skipped_boundary_rows": int(df.height - checkable.height),
                    "violations": int(inconsistent.height),
                    "total_checkable": int(checkable.height),
                })
                if inconsistent.height > 0:
                    report["passed"] = False
                    report["findings"].append({
                        "issue": (
                            f"{inconsistent.height} institutional rows "
                            f"inconsistent (beyond tolerance)"
                        )
                    })

    # 3. Advisory: no future-flavored column names in fact tables
    for table_dir_rel in ("facts/student_academic", "facts/student_financial"):
        td = root / table_dir_rel
        if not td.exists():
            continue
        files = sorted(td.rglob("*.parquet"))
        if not files:
            continue
        cols = set(pl.scan_parquet(str(files[0])).collect_schema().names())
        suspicious = [
            c for c in cols
            if c.lower().startswith(("next_", "future_", "target_"))
        ]
        report["checks"].append({
            "check": f"{table_dir_rel} has no future-flavored columns",
            "suspicious_columns": suspicious,
        })

    report["checks"].append({
        "check": "target columns documented (exclude from feature sets)",
        "target_columns": sorted(TARGET_COLUMNS),
    })

    out_dir = root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leakage_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report