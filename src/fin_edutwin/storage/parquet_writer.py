"""Streaming Parquet writer with staging + partition pass.

Stage:      data/generated/_staging/{table}/batch_{id}.parquet
Finalize:   data/generated/{category}/{table}/academic_year=Y/academic_term=T/*.parquet
"""

from __future__ import annotations

from pathlib import Path

import polars as pl


class StagingWriter:
    """Accumulates per-batch Parquet files. Skips already-written batches (resume)."""

    def __init__(self, staging_root: Path, compression: str = "zstd", compression_level: int = 3):
        self.staging_root = Path(staging_root)
        self.compression = compression
        self.compression_level = compression_level

    def write_batch(self, table: str, batch_id: int, df: pl.DataFrame) -> Path:
        out = self.staging_root / table / f"batch_{batch_id:06d}.parquet"
        if out.exists():
            # Deterministic generation should reproduce the same bytes-ish; skip for resume.
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(
            out,
            compression=self.compression,
            compression_level=self.compression_level,
            statistics=True,
        )
        return out


def partition_pass(staging_root: Path, final_root: Path, staging_table: str,
                   final_subpath: str, partition_columns: list[str],
                   compression: str = "zstd", compression_level: int = 3) -> int:
    """Read all staged batches for `staging_table`, write partitioned dataset to
    `final_root / final_subpath`, return row count."""
    src = Path(staging_root) / staging_table
    if not src.exists():
        return 0
    files = sorted(src.glob("batch_*.parquet"))
    if not files:
        return 0

    lf = pl.scan_parquet([str(f) for f in files])
    total = int(lf.select(pl.len()).collect().item())

    out = Path(final_root) / final_subpath
    out.mkdir(parents=True, exist_ok=True)
    lf.collect().write_parquet(
        out, partition_by=partition_columns,
        compression=compression, compression_level=compression_level,
    )
    return total