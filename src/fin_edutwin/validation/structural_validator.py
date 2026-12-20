"""Structural validation: schema, types, nulls, uniqueness, referential integrity."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

REQUIRED_TABLES = {
    "dimensions/students/students.parquet": ["student_id", "admission_year"],
    "dimensions/institutions/institutions.parquet": ["institution_id"],
    "dimensions/programmes/programmes.parquet": ["programme_id", "institution_id"],
    "facts/student_academic": ["student_id", "academic_year", "academic_term",
                               "current_semester_cgpa", "student_success_label"],
    "facts/student_financial": ["student_id", "academic_year", "academic_term",
                                "tuition_fee", "financial_stress_index"],
    "facts/institutional_financial": ["institution_id", "academic_year", "academic_term",
                                      "operating_margin",
                                      "institutional_financial_risk_score"],
}


def validate_dataset(root: Path) -> dict:
    root = Path(root)
    findings: list[dict] = []
    summary: dict = {"root": str(root), "checks": [], "passed": True}

    # 1. Required tables
    for tbl_path, cols in REQUIRED_TABLES.items():
        p = root / tbl_path
        if not p.exists() and not any(p.parent.glob("*.parquet")) if p.suffix != ".parquet" else not p.exists():
            findings.append({"table": tbl_path, "issue": "missing", "severity": "error"})
            summary["passed"] = False
            continue
        # Load a sample to check columns
        try:
            if p.suffix == ".parquet":
                sample = pl.read_parquet(p).head(1000)
            else:
                sample = next(p.rglob("*.parquet"))
                sample = pl.read_parquet(sample).head(1000)
        except StopIteration:
            findings.append({"table": tbl_path, "issue": "no_parquet_files", "severity": "error"})
            summary["passed"] = False
            continue

        missing_cols = [c for c in cols if c not in sample.columns]
        if missing_cols:
            findings.append({"table": tbl_path, "issue": f"missing_columns:{missing_cols}",
                             "severity": "error"})
            summary["passed"] = False
        else:
            summary["checks"].append({"table": tbl_path, "columns_ok": True})

    # 2. Null rates in key columns (sampled)
    for tbl_path in ["facts/student_academic", "facts/student_financial"]:
        p = root / tbl_path
        if not p.exists():
            continue
        first = next(p.rglob("*.parquet"), None)
        if not first:
            continue
        df = pl.read_parquet(first)
        null_counts = {c: int(df[c].null_count()) for c in df.columns}
        high_null = {k: v for k, v in null_counts.items() if v > 0.5 * df.height}
        if high_null:
            findings.append({"table": tbl_path, "issue": f"high_nulls:{high_null}",
                             "severity": "warning"})

    # 3. Student uniqueness in dimension
    sp = root / "dimensions/students/students.parquet"
    if sp.exists():
        sdf = pl.read_parquet(sp)
        n_unique = sdf["student_id"].n_unique()
        if n_unique != sdf.height:
            findings.append({"table": "students", "issue": "duplicate student_id",
                             "severity": "error"})
            summary["passed"] = False

    # 4. Referential integrity: sample student_academic student_ids ∈ students
    if sp.exists() and (root / "facts/student_academic").exists():
        first_acad = next((root / "facts/student_academic").rglob("*.parquet"), None)
        if first_acad:
            sdf = pl.read_parquet(sp)
            adf = pl.read_parquet(first_acad)
            missing_refs = set(adf["student_id"].to_list()) - set(sdf["student_id"].to_list())
            if missing_refs:
                findings.append({"issue": f"unresolved_student_refs:{len(missing_refs)}",
                                 "severity": "error"})
                summary["passed"] = False

    summary["findings"] = findings

    # Write report
    report_dir = root / "validation"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "structural_validation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary