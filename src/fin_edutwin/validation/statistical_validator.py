"""Statistical validation — distributions, correlations, sanity checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

_FACT_SPEC = {
    "facts/student_academic": [
        "attendance_percentage", "internal_assessment_score",
        "examination_score", "current_semester_cgpa",
        "academic_stress_proxy", "dropout_risk_score",
        "course_load", "backlog_count",
    ],
    "facts/student_financial": [
        "tuition_fee", "scholarship_amount", "outstanding_fee",
        "payment_delay_days", "fee_payment_ratio", "financial_stress_index",
    ],
    "facts/institutional_financial": [
        "operating_margin", "liquidity_ratio", "revenue_volatility",
        "institutional_financial_risk_score", "total_enrolment",
    ],
}


def validate_statistics(root: Path, sample_size: int = 50_000) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root), "sample_size": sample_size,
        "tables": {}, "correlations": {},
        "findings": [], "passed": True,
    }

    for table_path, cols in _FACT_SPEC.items():
        p = root / table_path
        files = sorted(p.rglob("*.parquet")) if p.exists() else []
        if not files:
            report["findings"].append({"table": table_path, "issue": "missing or empty"})
            report["passed"] = False
            continue

        avail = set(pl.scan_parquet(str(files[0])).collect_schema().names())
        keep = [c for c in cols if c in avail]
        df = _load_sample(files, sample_size, keep)
        report["tables"][table_path] = {
            c: _describe(df[c]) for c in keep if c in df.columns
        }
        _sanity_check(table_path, report, report["tables"][table_path])

    report["correlations"] = _correlations(root, sample_size)
    _write(root, "statistical_validation.json", report)
    return report


def _describe(col: pl.Series) -> dict[str, float]:
    arr = col.drop_nulls().to_numpy()
    if len(arr) == 0:
        return {"n": 0}
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "median": round(float(np.median(arr)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "max": round(float(np.max(arr)), 4),
        "skew": round(float(stats.skew(arr)), 4) if len(arr) > 3 else 0.0,
        "kurtosis": round(float(stats.kurtosis(arr)), 4) if len(arr) > 3 else 0.0,
    }


def _sanity_check(table: str, report: dict, stats_dict: dict) -> None:
    checks = {
        "attendance_percentage": (40, 95, "mean"),
        "current_semester_cgpa": (0.5, 3.5, "mean"),
        "financial_stress_index": (0.2, 0.8, "mean"),
        "operating_margin": (-0.5, 0.5, "mean"),
    }
    for col, (lo, hi, field) in checks.items():
        if col in stats_dict and "mean" in stats_dict[col]:
            v = stats_dict[col]["mean"]
            if not (lo <= v <= hi):
                report["findings"].append({
                    "table": table,
                    "issue": f"{col}.{field}={v} outside [{lo},{hi}]",
                })


def _load_sample(files: list[Path], sample_size: int, cols: list[str]) -> pl.DataFrame:
    if not cols:
        return pl.DataFrame()
    df = pl.scan_parquet([str(f) for f in files]).select(cols).collect()
    if df.height > sample_size:
        df = df.sample(n=sample_size, seed=42)
    return df


def _correlations(root: Path, sample_size: int) -> dict[str, float]:
    result: dict[str, float] = {}
    acad_dir = root / "facts" / "student_academic"
    if not acad_dir.exists():
        return result
    files = sorted(acad_dir.rglob("*.parquet"))
    if not files:
        return result
    pairs = [
        ("attendance_percentage", "examination_score"),
        ("internal_assessment_score", "examination_score"),
        ("attendance_percentage", "current_semester_cgpa"),
        ("academic_stress_proxy", "dropout_risk_score"),
    ]
    needed = sorted({c for pair in pairs for c in pair})
    avail = set(pl.scan_parquet(str(files[0])).collect_schema().names())
    keep = [c for c in needed if c in avail]
    if not keep:
        return result

    df = pl.scan_parquet([str(f) for f in files]).select(keep).collect()
    if df.height > sample_size:
        df = df.sample(n=sample_size, seed=42)

    for a, b in pairs:
        if a in df.columns and b in df.columns:
            x, y = df[a].to_numpy(), df[b].to_numpy()
            if len(x) > 3 and np.std(x) > 0 and np.std(y) > 0:
                result[f"{a}__{b}"] = round(float(np.corrcoef(x, y)[0, 1]), 4)
    return result


def _write(root: Path, name: str, report: dict) -> None:
    out_dir = root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / name).write_text(json.dumps(report, indent=2), encoding="utf-8")