"""Pydantic v2 configuration model. Loaded from YAML; validated before any generation runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class InstitutionFinancialParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tuition_operational_cost_ratio: float = Field(ge=0.0, le=1.5, default=0.72)
    scholarship_cost_ratio: float = Field(ge=0.0, le=1.0, default=0.55)
    research_revenue_intensity: float = Field(ge=0.0, le=1.0, default=0.18)
    government_grant_per_student: float = Field(ge=0.0, default=900.0)
    debt_to_revenue_ratio_default: float = Field(ge=0.0, default=0.45)
    liquidity_ratio_default: float = Field(ge=0.0, default=1.25)


class TemporalCorrelationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    cgpa_autoregressive: float = Field(ge=0.0, le=1.0, default=0.75)
    attendance_autoregressive: float = Field(ge=0.0, le=1.0, default=0.60)
    financial_stress_autoregressive: float = Field(ge=0.0, le=1.0, default=0.65)
    enrolment_volatility_window: int = Field(ge=2, default=4)


class OutcomeThresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    student_success_cgpa: float = Field(ge=0.0, le=4.0, default=2.0)
    dropout_risk_high: float = Field(ge=0.0, le=1.0, default=0.55)
    institutional_risk_high: float = Field(ge=0.0, le=1.0, default=0.60)


class GenerationConfig(BaseModel):
    """All generation parameters. Extra keys are rejected to catch typos."""

    model_config = ConfigDict(extra="forbid")

    target_student_term_records: int = Field(gt=0)
    batch_student_size: int = Field(gt=0)
    random_seed: int = Field(ge=0)

    academic_year_range: list[int] = Field(min_length=2, max_length=2)
    terms_per_year: int = Field(ge=1, le=4)
    max_terms_per_student: int = Field(ge=1, le=20)

    number_of_institutions: int = Field(ge=1)
    number_of_programmes: int = Field(ge=1)

    student_dropout_probability: float = Field(ge=0.0, le=1.0)

    tuition_distribution: dict[str, Any]
    scholarship_distribution: dict[str, Any]
    attendance_distribution: dict[str, Any]
    prior_academic_distribution: dict[str, Any]

    institutional_financial_parameters: InstitutionFinancialParams
    temporal_correlation_parameters: TemporalCorrelationParams

    output_format: str = "parquet"
    compression: str = "zstd"
    compression_level: int = Field(ge=1, le=22, default=3)
    partition_columns: list[str] = Field(default_factory=lambda: ["academic_year", "academic_term"])
    checkpoint_frequency: int = Field(ge=1, default=1)
    checkpoint_dir: str = "outputs/checkpoints"
    parallel_workers: int = Field(ge=1, default=1)
    validation_sample_size: int = Field(ge=100, default=50000)

    outcome_thresholds: OutcomeThresholds = Field(default_factory=OutcomeThresholds)

    @field_validator("academic_year_range")
    @classmethod
    def _check_year_range(cls, v: list[int]) -> list[int]:
        if v[0] >= v[1]:
            raise ValueError("academic_year_range must be [start, end] with start < end")
        return v

    @model_validator(mode="after")
    def _check_consistency(self) -> "GenerationConfig":
        if self.batch_student_size > self.target_student_term_records:
            # Not an error — just means we'll have a single batch.
            pass
        if self.compression not in ("zstd", "snappy", "gzip", "lz4", "uncompressed"):
            raise ValueError(f"Unsupported compression: {self.compression}")
        return self


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> GenerationConfig:
    """Load YAML config with layered resolution:

    default.yaml (source of truth)  →  <profile>.yaml  →  explicit overrides
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    # Layer the requested profile on top of sibling default.yaml
    default_path = path.parent / "default.yaml"
    if default_path.exists() and default_path.resolve() != path.resolve():
        with default_path.open("r", encoding="utf-8") as f:
            base = yaml.safe_load(f) or {}
        raw = _deep_merge(base, raw)

    if overrides:
        raw = _deep_merge(raw, overrides)

    return GenerationConfig.model_validate(raw)


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out