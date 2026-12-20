"""Parquet staging writer and partition pass."""

from __future__ import annotations

import polars as pl

from fin_edutwin.storage.parquet_writer import StagingWriter, partition_pass


def _tiny_df():
    return pl.DataFrame({
        "student_id": ["STU_0000000001", "STU_0000000002"],
        "academic_year": [2024, 2024],
        "academic_term": ["Fall", "Spring"],
        "value": [0.1, 0.2],
    })


def test_staging_writer_creates_file(tmp_path):
    w = StagingWriter(tmp_path / "staging")
    path = w.write_batch("student_academic", 0, _tiny_df())
    assert path.exists()
    assert path.name == "batch_000000.parquet"


def test_staging_writer_skips_existing(tmp_path):
    w = StagingWriter(tmp_path / "staging")
    df1 = _tiny_df()
    df2 = _tiny_df().with_columns(pl.lit(999.0).alias("value"))
    path1 = w.write_batch("student_academic", 0, df1)
    path2 = w.write_batch("student_academic", 0, df2)
    assert path1 == path2
    # Second write was skipped; original file remains
    loaded = pl.read_parquet(path1)
    assert loaded["value"].to_list() == [0.1, 0.2]


def test_partition_pass_produces_partitioned_output(tmp_path):
    staging = tmp_path / "staging"
    final = tmp_path / "final"
    w = StagingWriter(staging)
    w.write_batch("student_academic", 0, _tiny_df())

    rows = partition_pass(
        staging, final,
        staging_table="student_academic",
        final_subpath="facts/student_academic",
        partition_columns=["academic_year", "academic_term"],
    )
    assert rows == 2
    out_dir = final / "facts" / "student_academic"
    assert out_dir.exists()
    # Partitioned output creates year= / term= subdirs
    assert any(out_dir.rglob("*.parquet"))


def test_partition_pass_handles_empty(tmp_path):
    staging = tmp_path / "staging"
    final = tmp_path / "final"
    (staging / "student_academic").mkdir(parents=True, exist_ok=True)
    rows = partition_pass(
        staging, final,
        staging_table="student_academic",
        final_subpath="facts/student_academic",
        partition_columns=["academic_year"],
    )
    assert rows == 0