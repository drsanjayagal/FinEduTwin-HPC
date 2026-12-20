"""Writes generation_manifest.json — includes *reconciled* row counts (read from Parquet)."""

from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from .. import __version__


def _parquet_row_count(path: Path) -> int:
    path = Path(path)
    if path.is_file() and path.suffix == ".parquet":
        files = [path]
    elif path.is_dir():
        files = sorted(path.rglob("*.parquet"))
    else:
        return 0
    if not files:
        return 0
    total = 0
    for f in files:
        total += int(pl.scan_parquet(str(f)).select(pl.len()).collect().item())
    return total


def write_manifest(output_root: Path, config_dict: dict, tables: list[str],
                   checkpoint_info: dict) -> Path:
    output_root = Path(output_root)
    meta_dir = output_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    table_info = []
    for t in tables:
        p = output_root / t
        rows = 0
        size = 0
        if p.exists():
            files = list(p.rglob("*.parquet"))
            size = sum(f.stat().st_size for f in files)
            if files:
                rows = sum(_parquet_row_count(f) for f in files)
        table_info.append({
            "table": t,
            "row_count": rows,
            "byte_size": size,
            "n_files": len(list(p.rglob("*.parquet"))) if p.exists() else 0,
        })

    manifest = {
        "generator_version": __version__,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "random_seed": config_dict.get("random_seed"),
        "config_snapshot": config_dict,
        "tables": table_info,
        "total_rows": sum(t["row_count"] for t in table_info),
        "checkpoint": checkpoint_info,
    }
    out = meta_dir / "generation_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out