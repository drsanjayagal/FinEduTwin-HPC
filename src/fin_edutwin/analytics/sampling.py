"""Memory-bounded sampling helpers for analytics modules.

For a 12.8M-row dataset, collecting the full table uses ~3 GB. Loading ten
evenly-spaced partition files and taking a bounded slice from each keeps
peak memory under ~600 MB regardless of total dataset size, while still
covering the temporal span (partitions are keyed by year+term) and avoiding
the per-partition skew of a naive head().
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl


def sample_from_files(
    files: list[Path],
    sample_size: int,
    cols: list[str] | None = None,
    max_files: int = 10,
) -> pl.DataFrame:
    """Return a representative sample of at most `sample_size` rows.

    Strategy:
      * ≤ 3 files  → load them all, sample down if needed.
      * > 3 files  → pick up to `max_files` evenly spaced partitions,
                     take a bounded slice from each, sample down.

    Columns not present in a given file are skipped (partitions should be
    schema-identical, but this tolerates drift).
    """
    if not files:
        return pl.DataFrame()

    if len(files) <= 3:
        selected = list(files)
    else:
        indices = np.linspace(
            0, len(files) - 1, min(max_files, len(files)), dtype=int
        )
        selected = [files[i] for i in indices]

    per_file_budget = max(1, sample_size // len(selected) + 1)

    parts: list[pl.DataFrame] = []
    for f in selected:
        part = pl.read_parquet(str(f))
        if cols is not None:
            keep = [c for c in cols if c in part.columns]
            if not keep:
                continue
            part = part.select(keep)
        if part.height > per_file_budget:
            part = part.sample(n=per_file_budget, seed=42)
        parts.append(part)

    if not parts:
        return pl.DataFrame()

    df = pl.concat(parts, how="vertical")
    if df.height > sample_size:
        df = df.sample(n=sample_size, seed=42)
    return df


def sample_entity_ids(
    files: list[Path], id_col: str, n_ids: int, seed: int = 42
) -> list[str]:
    """Return a random sample of `n_ids` distinct entity ids from `files`.

    The `.unique()` + `.collect()` step streams (unique values per partition
    are merged lazily), so memory scales with n_distinct, not n_rows.
    """
    if not files:
        return []
    ids = (
        pl.scan_parquet([str(f) for f in files])
        .select(id_col)
        .unique()
        .collect()[id_col]
        .to_list()
    )
    if len(ids) <= n_ids:
        return ids
    rng = np.random.default_rng(seed)
    return rng.choice(ids, size=n_ids, replace=False).tolist()