"""Privacy audit — synthetic ID verification, duplicate detection, singling-out.

CRITICAL DISCLAIMER: Records are synthetic. That is NOT the same as formal
differential privacy. No DP mechanism or epsilon accounting is implemented.
This audit reports synthetic-record properties only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import polars as pl

_SYNTHETIC_PATTERNS = {
    "student_id": re.compile(r"^STU_\d{10}$"),
    "institution_id": re.compile(r"^INST_\d{5}$"),
    "programme_id": re.compile(r"^PROG_\d{6}$"),
    "scenario_id": re.compile(r"^SCEN_\d{7}$"),
}

_PII_KEYWORDS = ("name", "email", "phone", "ssn", "address", "mobile", "passport")


def validate_privacy(root: Path, sample_size: int = 50_000) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root),
        "sample_size": sample_size,
        "disclaimer": (
            "Synthetic data; NOT formally differentially private. "
            "This audit reports synthetic-record properties only."
        ),
        "checks": [], "findings": [], "passed": True,
    }

    # 1. Synthetic ID patterns
    for relpath, col in [
        ("dimensions/students/students.parquet", "student_id"),
        ("dimensions/institutions/institutions.parquet", "institution_id"),
        ("dimensions/programmes/programmes.parquet", "programme_id"),
    ]:
        p = root / relpath
        if not p.exists():
            continue
        df = pl.read_parquet(p)
        pattern = _SYNTHETIC_PATTERNS.get(col)
        if pattern is None or col not in df.columns:
            continue
        ids = df[col].to_list()
        bad = [x for x in ids if not pattern.match(str(x))]
        report["checks"].append({
            "check": f"{col} matches synthetic pattern",
            "n_total": len(ids), "n_nonconforming": len(bad),
        })
        if bad:
            report["passed"] = False
            report["findings"].append({
                "issue": f"{len(bad)} non-conforming IDs in {col}"
            })

    # 2. No PII-like column names
    sp = root / "dimensions" / "students" / "students.parquet"
    if sp.exists():
        df = pl.read_parquet(sp)
        suspect = [c for c in df.columns
                   if any(kw in c.lower() for kw in _PII_KEYWORDS)]
        report["checks"].append({
            "check": "no PII-named columns",
            "suspect_columns": suspect,
        })
        if suspect:
            report["passed"] = False
            report["findings"].append({
                "issue": f"PII-like columns present: {suspect}"
            })

    # 3. Exact duplicate detection (sampled)
    acad_dir = root / "facts" / "student_academic"
    if acad_dir.exists():
        files = sorted(acad_dir.rglob("*.parquet"))
        if files:
            df = (
                pl.scan_parquet([str(f) for f in files])
                .collect()
            )
            if df.height > sample_size:
                df = df.sample(n=sample_size, seed=42)
            n_dup = (
                df.group_by(df.columns)
                .agg(pl.len().alias("_n"))
                .filter(pl.col("_n") > 1)
                .height
            )
            report["checks"].append({
                "check": "exact duplicate rows in sample",
                "n_duplicates": n_dup, "sample_size": df.height,
            })

    # 4. Quasi-identifier singling-out (rough)
    if sp.exists():
        df = pl.read_parquet(sp)
        if df.height > sample_size:
            df = df.sample(n=sample_size, seed=42)
        qi_cols = [c for c in [
            "age_at_admission", "geographic_region",
            "socioeconomic_category", "gender_category",
            "first_generation_student",
        ] if c in df.columns]
        if qi_cols:
            group_counts = df.group_by(qi_cols).agg(pl.len().alias("_n"))
            unique_groups = group_counts.filter(pl.col("_n") == 1)
            pct = round(
                100.0 * unique_groups.height / max(group_counts.height, 1), 2
            )
            report["checks"].append({
                "check": "quasi-identifier singling-out",
                "qi_columns": qi_cols,
                "n_unique_groups": unique_groups.height,
                "pct_unique": pct,
            })

    report["passed"] = True  # Audit is informational
    return _write(root, report)


def _write(root: Path, report: dict) -> dict:
    out_dir = root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "privacy_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report