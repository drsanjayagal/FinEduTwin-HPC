"""Per-table profiling — schema, null counts, distinct counts, numeric ranges."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from .sampling import sample_from_files

_TABLE_MAP = {
    "dimensions/students/students.parquet": "students",
    "dimensions/institutions/institutions.parquet": "institutions",
    "dimensions/programmes/programmes.parquet": "programmes",
    "facts/student_academic": "student_academic",
    "facts/student_financial": "student_financial",
    "facts/institutional_financial": "institutional_financial",
    "facts/institutional_resources": "institutional_resources",
    "scenarios/institutional_scenarios": "institutional_scenarios",
}


def profile_dataset(root: Path, sample_size: int = 100_000) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root),
        "sample_size": sample_size,
        "tables": {},
    }
    for rel, name in _TABLE_MAP.items():
        files = _resolve_files(root / rel)
        if not files:
            report["tables"][name] = {"status": "missing"}
            continue
        report["tables"][name] = _profile_table(files, sample_size)
    _write(root, "dataset_profile.json", report)
    return report


def _resolve_files(p: Path) -> list[Path]:
    if p.is_file() and p.suffix == ".parquet":
        return [p]
    if p.is_dir():
        return sorted(p.rglob("*.parquet"))
    return []


def _profile_table(files: list[Path], sample_size: int) -> dict[str, Any]:
    # Row count is cheap to compute lazily, so it's exact.
    row_count = int(
        pl.scan_parquet([str(f) for f in files])
        .select(pl.len())
        .collect()
        .item()
    )

    df = sample_from_files(files, sample_size=sample_size)

    cols: dict[str, Any] = {}
    for name in df.columns:
        s = df[name]
        info: dict[str, Any] = {
            "dtype": str(s.dtype),
            "n_null": int(s.null_count()),
            "null_pct": round(100.0 * s.null_count() / max(df.height, 1), 2),
            "n_distinct": int(s.n_unique()),
        }
        if s.dtype.is_numeric():
            nonnull = s.drop_nulls()
            if nonnull.len() > 0:
                info["min"] = round(float(nonnull.min()), 4)
                info["max"] = round(float(nonnull.max()), 4)
                info["mean"] = round(float(nonnull.mean()), 4)
        cols[name] = info
    return {
        "row_count": row_count,
        "n_files": len(files),
        "sample_used": df.height,
        "columns": cols,
    }


def _write(root: Path, name: str, report: dict) -> None:
    out = root / "reports" / "analytics"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")