"""High-level dataset summary — totals, ranges, unique entities.

Reads the manifest (authoritative row counts) and augments with analytical
context (year range, unique student/institution counts).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl


def summarize_dataset(root: Path) -> dict[str, Any]:
    root = Path(root)
    report: dict[str, Any] = {"root": str(root), "tables": {}, "entities": {}}

    # Manifest is authoritative for row counts
    manifest_path = root / "metadata" / "generation_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report["total_rows"] = manifest.get("total_rows", 0)
        report["generator_version"] = manifest.get("generator_version")
        report["random_seed"] = manifest.get("random_seed")
        report["tables"] = {t["table"]: t["row_count"] for t in manifest.get("tables", [])}

    # Unique entity counts from dimensions
    for entity, rel in [
        ("students", "dimensions/students/students.parquet"),
        ("institutions", "dimensions/institutions/institutions.parquet"),
        ("programmes", "dimensions/programmes/programmes.parquet"),
    ]:
        p = root / rel
        if p.exists():
            df = pl.read_parquet(p)
            report["entities"][entity] = df.height
            # Year range for students
            if entity == "students" and "admission_year" in df.columns:
                report["entities"]["admission_year_range"] = [
                    int(df["admission_year"].min()),
                    int(df["admission_year"].max()),
                ]

    # Academic year range from facts
    acad_dir = root / "facts/student_academic"
    if acad_dir.exists():
        files = sorted(acad_dir.rglob("*.parquet"))
        if files:
            yrange = (
                pl.scan_parquet([str(f) for f in files])
                .select(["academic_year"])
                .unique()
                .sort("academic_year")
                .collect()
            )
            years = yrange["academic_year"].to_list()
            report["entities"]["academic_year_range"] = [int(min(years)), int(max(years))]

    _write(root, "dataset_summary.json", report)
    return report


def _write(root: Path, name: str, report: dict) -> None:
    out = root / "reports" / "analytics"
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(json.dumps(report, indent=2), encoding="utf-8")