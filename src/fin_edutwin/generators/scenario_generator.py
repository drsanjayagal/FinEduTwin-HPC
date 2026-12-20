"""Institutional scenario dataset for Digital Twin experiments."""

from __future__ import annotations

import numpy as np
import polars as pl

from ..config import GenerationConfig


def generate_scenarios(
    inst_fin: pl.DataFrame, cfg: GenerationConfig, rng: np.random.Generator, n_scenarios: int = 2000
) -> pl.DataFrame:
    """Create counterfactual institutional scenarios anchored on existing baselines."""
    if inst_fin.height == 0:
        return pl.DataFrame()

    # Anchor scenarios on randomly selected institution-term baselines
    idx = rng.integers(0, inst_fin.height, n_scenarios)
    base = inst_fin[idx]

    enrolment_change = rng.normal(0.0, 0.15, n_scenarios).clip(-0.5, 0.6)
    scholarship_change = rng.normal(0.0, 0.10, n_scenarios).clip(-0.5, 0.5)
    tuition_change = rng.normal(0.0, 0.08, n_scenarios).clip(-0.3, 0.3)
    retention_intervention = rng.uniform(0.0, 1.0, n_scenarios)
    op_cost_change = rng.normal(0.0, 0.10, n_scenarios).clip(-0.3, 0.5)
    faculty_change = rng.normal(0.0, 0.10, n_scenarios).clip(-0.3, 0.4)
    infra_invest = rng.uniform(0.0, 0.20, n_scenarios)

    base_rev = (base["tuition_revenue"] + base["research_revenue"] + base["government_grant_revenue"]).to_numpy()
    base_exp = (base["operational_expenditure"] + base["faculty_expenditure"]
                + base["infrastructure_expenditure"] + base["scholarship_expenditure"]).to_numpy()
    base_retention = base["student_retention_count"].to_numpy()

    sim_rev = (
        base_rev * (1 + enrolment_change) * (1 + tuition_change * 0.7)
        * (1 - scholarship_change * 0.4)
    )
    sim_retention = base_retention * (1 + retention_intervention * 0.08 + enrolment_change * 0.3)
    sim_exp = (
        base_exp * (1 + op_cost_change) * (1 + faculty_change * 0.4)
        * (1 + infra_invest * 0.5)
    )
    sim_margin = (sim_rev - sim_exp) / np.maximum(sim_rev, 1.0)
    sim_risk = 1.0 / (1.0 + np.exp(-3.0 * (0.5 - sim_margin)))

    return pl.DataFrame({
        "scenario_id": np.array([f"SCEN_{i:07d}" for i in range(1, n_scenarios + 1)], dtype=object),
        "institution_id": base["institution_id"],
        "baseline_academic_year": base["academic_year"],
        "baseline_academic_term": base["academic_term"],
        "enrolment_change_percentage": (enrolment_change * 100).round(2),
        "scholarship_change_percentage": (scholarship_change * 100).round(2),
        "tuition_change_percentage": (tuition_change * 100).round(2),
        "retention_intervention_intensity": retention_intervention.round(3),
        "operational_cost_change_percentage": (op_cost_change * 100).round(2),
        "faculty_resource_change_percentage": (faculty_change * 100).round(2),
        "infrastructure_investment_percentage": (infra_invest * 100).round(2),
        "simulated_revenue": sim_rev.round(2),
        "simulated_retention": sim_retention.round(0),
        "simulated_operating_margin": sim_margin.round(4),
        "simulated_financial_risk": sim_risk.round(4),
    })