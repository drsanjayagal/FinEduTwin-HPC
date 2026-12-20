"""Referential integrity — foreign keys resolve to dimension tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

_FK_SPEC = {
    "facts/student_academic": ["student_id", "institution_id", "programme_id"],
    "facts/student_financial": ["student_id", "institution_id"],
    "facts/institutional_financial": ["institution_id"],
    "facts/institutional_resources": ["institution_id"],
    "scenarios/institutional_scenarios": ["institution_id"],
}

_DIM_KEYS = {
    "student_id": "dimensions/students/students.parquet",
    "institution_id": "dimensions/institutions/institutions.parquet",
    "programme_id": "dimensions/programmes/programmes.parquet",
}


def validate_referential(root: Path) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {
        "root": str(root), "checks": [], "findings": [], "passed": True,
    }

    # Load dimension key sets once
    dim_ids: dict[str, set] = {}
    for key, relpath in _DIM_KEYS.items():
        p = root / relpath
        if not p.exists():
            report["findings"].append({"issue": f"{relpath} missing"})
            report["passed"] = False
            continue
        dim_ids[key] = set(pl.read_parquet(p)[key].to_list())

    report["checks"].append({
        "check": "dimension ids loaded",
        "counts": {k: len(v) for k, v in dim_ids.items()},
    })

    # For each fact/scenario table, verify FKs
    for table_path, fks in _FK_SPEC.items():
        p = root / table_path
        files = sorted(p.rglob("*.parquet")) if p.exists() else []
        if not files:
            report["findings"].append({"issue": f"{table_path} missing or empty"})
            report["passed"] = False
            continue

        for fk in fks:
            ref_set = dim_ids.get(fk)
            if not ref_set:
                continue
            # Scan only the FK column — O(distinct) memory, not O(rows)
            seen = (
                pl.scan_parquet([str(f) for f in files])
                .select(fk).unique().collect()[fk].to_list()
            )
            orphans = set(seen) - ref_set
            report["checks"].append({
                "table": table_path, "fk": fk,
                "distinct_values": len(seen),
                "orphans": len(orphans),
            })
            if orphans:
                report["passed"] = False
                report["findings"].append({
                    "issue": f"{table_path}.{fk}: {len(orphans)} orphan values"
                })

    out_dir = root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "referential_validation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report