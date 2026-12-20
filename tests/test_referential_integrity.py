"""Referential integrity — every FK resolves to a dimension."""

from __future__ import annotations

import polars as pl

from fin_edutwin.validation.referential_validator import validate_referential


def test_referential_integrity_passes(generated_dataset):
    report = validate_referential(generated_dataset)
    assert report["passed"] is True, f"findings: {report['findings']}"


def test_programmes_reference_valid_institutions(generated_dataset):
    inst = pl.read_parquet(
        generated_dataset / "dimensions/institutions/institutions.parquet"
    )
    prog = pl.read_parquet(
        generated_dataset / "dimensions/programmes/programmes.parquet"
    )
    orphans = set(prog["institution_id"].unique().to_list()) - set(
        inst["institution_id"].unique().to_list()
    )
    assert not orphans, f"orphan institution references: {orphans}"


def test_student_academic_references_valid_students(generated_dataset):
    students = pl.read_parquet(
        generated_dataset / "dimensions/students/students.parquet"
    )
    academic_files = list(
        (generated_dataset / "facts/student_academic").rglob("*.parquet")
    )
    academic = pl.concat([pl.read_parquet(f) for f in academic_files])
    orphans = set(academic["student_id"].unique().to_list()) - set(
        students["student_id"].unique().to_list()
    )
    assert not orphans, f"orphan student references: {len(orphans)}"