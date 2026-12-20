"""Validators run and report sensibly on valid and invalid datasets."""

from __future__ import annotations

from fin_edutwin.validation.structural_validator import validate_dataset


def test_structural_validator_passes_on_generated(generated_dataset):
    report = validate_dataset(generated_dataset)
    assert report["passed"] is True
    assert report["findings"] == []
    assert len(report["checks"]) >= 4


def test_structural_validator_fails_on_missing_table(tmp_path):
    """An empty directory with no data must fail structural validation."""
    report = validate_dataset(tmp_path)
    assert report["passed"] is False
    assert any(f["issue"] == "missing" for f in report["findings"])