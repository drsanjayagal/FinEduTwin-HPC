"""Quantile profiles for key numeric columns."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from .sampling import sample_from_files

_FACT_COLS = {
    "facts/student_academic": [
        "attendance_percentage", "internal_assessment_score",
        "examination_score", "current_semester_cgpa",
        "academic_stress_proxy", "dropout_risk_score",
    ],
    "facts/student_financial": [
        "tuition_fee", "scholarship_amount", "outstanding_fee",
        "financial_stress_index", "fee_payment_ratio",
    ],
    "facts/institutional_financial": [
        "operating_margin", "liquidity_ratio", "revenue_volatility",
        "institutional_financial_risk_score",
    ],
}


def analyze_distributions(root: Path, sample_size: int = 100_000) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root),
        "sample_size": sample_size,
        "tables": {},
    }
    for rel, cols in _FACT_COLS.items():
        p = root / rel
        files = sorted(p.rglob("*.parquet")) if p.exists() else []
        if not files:
            report["tables"][rel] = {"status": "missing"}
            continue

        avail = set(pl.scan_parquet(str(files[0])).collect_schema().names())
        keep = [c for c in cols if c in avail]
        if not keep:
            report["tables"][rel] = {"status": "no matching columns"}
            continue

        df = sample_from_files(files, sample_size=sample_size, cols=keep)

        report["tables"][rel] = {
            "sample_used": df.height,
            "columns": {
                c: _quantiles(df[c]) for c in keep if c in df.columns
            },
        }
    _write(root, "distribution_analysis.json", report)
    return report


def _quantiles(col: pl.Series) -> dict[str, float]:
    arr = col.drop_nulls().to_numpy()
    if len(arr) < 4:
        return {"n": int(len(arr))}
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 4),
        "std": round(float(np.std(arr)), 4),
        "p01": round(float(np.percentile(arr, 1)), 4),
        "p05": round(float(np.percentile(arr, 5)), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "p25": round(float(np.percentile(arr, 25)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p75": round(float(np.percentile(arr, 75)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "skew": round(float(stats.skew(arr)), 4),
        "kurtosis": round(float(stats.kurtosis(arr)), 4),
    }


def _write(root: Path, name: str, report: dict) -> None:
    out = root / "reports" / "analytics"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")