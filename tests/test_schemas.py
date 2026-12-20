"""Verify configs/schema.yaml matches generated output."""

from __future__ import annotations

import yaml
import polars as pl


def test_schema_yaml_parses():
    with open("configs/schema.yaml", encoding="utf-8") as f:
        schema = yaml.safe_load(f)
    assert "tables" in schema
    assert "students" in schema["tables"]
    assert "student_academic" in schema["tables"]


def test_generated_dataset_matches_documented_columns(generated_dataset):
    """Every column documented in schema.yaml is present in the generated output."""
    with open("configs/schema.yaml", encoding="utf-8") as f:
        schema = yaml.safe_load(f)

    table_to_path = {
        "students": generated_dataset / "dimensions/students/students.parquet",
        "institutions": generated_dataset / "dimensions/institutions/institutions.parquet",
        "programmes": generated_dataset / "dimensions/programmes/programmes.parquet",
    }

    for table, path in table_to_path.items():
        assert path.exists(), f"missing {path}"
        df = pl.read_parquet(path)
        documented = set(schema["tables"][table]["columns"].keys())
        actual = set(df.columns)
        missing = documented - actual
        assert not missing, f"{table}: missing columns {missing}"

    # For partitioned fact tables, check the union across partition files
    for table, rel in [
        ("student_academic", "facts/student_academic"),
        ("student_financial", "facts/student_financial"),
        ("institutional_financial", "facts/institutional_financial"),
        ("institutional_resources", "facts/institutional_resources"),
    ]:
        files = list((generated_dataset / rel).rglob("*.parquet"))
        assert files, f"no files for {table}"
        df = pl.read_parquet(files[0])
        documented = set(schema["tables"][table]["columns"].keys())
        actual = set(df.columns)
        missing = documented - actual
        assert not missing, f"{table}: missing columns {missing}"