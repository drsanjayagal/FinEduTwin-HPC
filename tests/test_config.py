"""Config loading, validation, and layering."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from fin_edutwin.config import GenerationConfig, load_config


def test_default_yaml_loads():
    cfg = load_config("configs/default.yaml")
    assert cfg.target_student_term_records > 0
    assert cfg.batch_student_size > 0
    assert cfg.random_seed >= 0


def test_profile_layers_on_default():
    """development.yaml only overrides 5 keys; the rest comes from default.yaml."""
    cfg = load_config("configs/development.yaml")
    assert cfg.target_student_term_records == 10000  # from development.yaml
    assert cfg.terms_per_year == 2                    # from default.yaml
    assert cfg.max_terms_per_student == 12            # from default.yaml


def test_overrides_win():
    cfg = load_config("configs/development.yaml", overrides={
        "random_seed": 999,
        "batch_student_size": 100,
    })
    assert cfg.random_seed == 999
    assert cfg.batch_student_size == 100


def test_invalid_year_range_rejected():
    with pytest.raises(ValidationError):
        load_config("configs/default.yaml", overrides={"academic_year_range": [2024, 2020]})


def test_negative_seed_rejected():
    with pytest.raises(ValidationError):
        load_config("configs/default.yaml", overrides={"random_seed": -1})


def test_extra_keys_rejected():
    with pytest.raises(ValidationError):
        load_config("configs/default.yaml", overrides={"unknown_field": 1})


def test_missing_required_field_rejected(tmp_path: Path):
    """If a profile is missing a required field and default.yaml isn't beside it, validation fails."""
    profile = tmp_path / "isolated.yaml"
    profile.write_text("target_student_term_records: 100\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(profile)


def test_deep_merge_nested_dicts():
    """Overrides into nested dicts (institutional_financial_parameters) merge, not replace."""
    cfg = load_config("configs/default.yaml", overrides={
        "institutional_financial_parameters": {
            "research_revenue_intensity": 0.99,
        }
    })
    assert cfg.institutional_financial_parameters.research_revenue_intensity == 0.99
    # Other nested values remain from default.yaml
    assert cfg.institutional_financial_parameters.tuition_operational_cost_ratio == 0.72