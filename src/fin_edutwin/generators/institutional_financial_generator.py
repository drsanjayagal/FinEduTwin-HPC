"""Institutional financial facts — derived from aggregated student terms + institution traits.

Because these must be computed *after* all student batches finish, this generator operates in
two phases:
  - `partial_aggregate(academic, financial, programmes)` → per-(institution, year, term) sums
  - `finalize(partials, institutions)` → full institution-term financials + risk labels
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ..config import GenerationConfig
from ..models.financial_equations import (
    financial_risk_score,
    liquidity_ratio,
    operating_margin,
)


def partial_aggregate(student_fin: pl.DataFrame, student_acad: pl.DataFrame,
                      programmes: pl.DataFrame) -> pl.DataFrame:
    """Per-(institution, year, term) sums. Streamed-safe: small output."""
    # Attach discipline & employability for future revenue calc
    prog_lookup = programmes.select(["programme_id", "employability_index", "discipline_category"])
    joined = student_acad.join(prog_lookup, on="programme_id", how="left")

    # Student-level revenue proxies
    rev_per_row = joined.select([
        "institution_id", "academic_year", "academic_term",
        "employability_index",
    ])
    # Combine: join financial's tuition + scholarship onto academic for aggregation
    both = (
        joined.join(
            student_fin.select([
                "student_id", "academic_year", "academic_term",
                "tuition_fee", "scholarship_amount",
            ]),
            on=["student_id", "academic_year", "academic_term"],
            how="inner",
        )
    )

    agg = both.group_by(["institution_id", "academic_year", "academic_term"]).agg([
        pl.len().alias("total_enrolment"),
        (pl.col("semester_number") == 1).sum().alias("new_admissions"),
        (pl.col("retention_status") == "Retained").sum().alias("student_retention_count"),
        (pl.col("retention_status") == "Dropped").sum().alias("student_dropout_count"),
        pl.col("tuition_fee").sum().alias("tuition_revenue"),
        pl.col("scholarship_amount").sum().alias("scholarship_expenditure"),
        pl.col("employability_index").mean().alias("_mean_employability"),
    ])
    return agg


def finalize_institutional_financials(
    partials: pl.DataFrame,
    institutions: pl.DataFrame,
    cfg: GenerationConfig,
    rng: np.random.Generator,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Expand partial aggregates into institutional financial + resource facts."""
    p = cfg.institutional_financial_parameters

    inst_lookup = institutions.select([
        "institution_id", "_latent_financial_headroom",
        "institutional_reputation_index", "operational_efficiency_index",
    ])
    df = partials.join(inst_lookup, on="institution_id", how="left")

    n = df.height
    tuition_rev = df["tuition_revenue"].to_numpy()
    scholar_exp = df["scholarship_expenditure"].to_numpy()
    enrolment = df["total_enrolment"].to_numpy()
    headroom = df["_latent_financial_headroom"].to_numpy()
    reputation = df["institutional_reputation_index"].to_numpy()
    efficiency = df["operational_efficiency_index"].to_numpy()

    # Research revenue: reputation and size
    research_rev = (reputation / 100.0) * p.research_revenue_intensity * tuition_rev * (0.5 + 0.5 * rng.random(n))
    gov_grant = p.government_grant_per_student * enrolment
    total_rev = tuition_rev + research_rev + gov_grant

    # Expenditures
    operational_exp = (tuition_rev * p.tuition_operational_cost_ratio
                       + (1.0 - efficiency) * tuition_rev * 0.15)
    faculty_exp = operational_exp * 0.55
    infra_exp = operational_exp * 0.20
    total_exp = operational_exp + faculty_exp + infra_exp + scholar_exp

    op_margin = operating_margin(total_rev, total_exp)

    # Liquidity & volatility — institution-level, slowly varying
    liquidity = np.clip(
        p.liquidity_ratio_default + 0.4 * headroom + rng.normal(0, 0.08, n), 0.3, 3.0
    )
    rev_vol = np.clip(
        0.10 + 0.05 * np.abs(rng.standard_normal(n)) + 0.03 * (1.0 - efficiency), 0.0, 1.0
    )

    risk_score = financial_risk_score(op_margin, liquidity, rev_vol)
    # Compute label from rounded value so it's deterministic from stored features.
    risk_score_rounded = np.round(risk_score, 4)
    risk_label = np.where(
        risk_score_rounded >= cfg.outcome_thresholds.institutional_risk_high,
        "high_risk", "low_risk",
    )

    fin_df = pl.DataFrame({
        "institution_id": df["institution_id"],
        "academic_year": df["academic_year"],
        "academic_term": df["academic_term"],
        "total_enrolment": enrolment.astype(np.int32),
        "new_admissions": df["new_admissions"].cast(pl.Int32),
        "student_retention_count": df["student_retention_count"].cast(pl.Int32),
        "student_dropout_count": df["student_dropout_count"].cast(pl.Int32),
        "tuition_revenue": tuition_rev.round(2),
        "scholarship_expenditure": scholar_exp.round(2),
        "research_revenue": research_rev.round(2),
        "government_grant_revenue": gov_grant.round(2),
        "operational_expenditure": operational_exp.round(2),
        "faculty_expenditure": faculty_exp.round(2),
        "infrastructure_expenditure": infra_exp.round(2),
        "operating_surplus": (total_rev - total_exp).round(2),
        "operating_margin": op_margin.round(4),
        "liquidity_ratio": liquidity.round(3),
        "debt_to_revenue_ratio": (p.debt_to_revenue_ratio_default - 0.1 * headroom + rng.normal(0, 0.05, n)).clip(0.05, 1.5).round(3),
        "revenue_volatility": rev_vol.round(3),
        "enrolment_volatility": (0.05 + 0.03 * np.abs(rng.standard_normal(n))).clip(0.0, 0.5).round(3),
        "institutional_financial_risk_score": risk_score.round(4),
        "institutional_financial_risk_label": risk_label,
    })

    # Resource fact — capacity-related, derived from enrolment + infrastructure
    infra_idx = institutions.select(["institution_id", "infrastructure_index"]).rename(
        {"infrastructure_index": "_infra"}
    )
    res_base = df.join(infra_idx, on="institution_id", how="left")
    n_res = res_base.height
    infra = res_base["_infra"].to_numpy()
    faculty_count = (enrolment / 18.0 + rng.integers(5, 30, n_res)).astype(np.int32)
    admin_count = (faculty_count * 0.35 + rng.integers(3, 15, n_res)).astype(np.int32)
    capacity = (enrolment * 1.15).astype(np.int32)
    lab_cap = (capacity * 0.4).astype(np.int32)
    pressure = np.clip(enrolment / np.maximum(capacity, 1), 0.0, 1.5)
    util = np.clip(0.55 + 0.25 * infra + rng.normal(0, 0.05, n_res), 0.0, 1.0)
    compute_cap = (capacity * (1.0 + 0.5 * infra)).astype(np.int32)
    alloc_eff = np.clip(0.6 + 0.3 * infra - 0.2 * pressure, 0.0, 1.0)

    resource_df = pl.DataFrame({
        "institution_id": res_base["institution_id"],
        "academic_year": res_base["academic_year"],
        "academic_term": res_base["academic_term"],
        "classroom_capacity": capacity,
        "laboratory_capacity": lab_cap,
        "faculty_count": faculty_count,
        "administrative_staff_count": admin_count,
        "infrastructure_utilization": util.round(3),
        "computing_resource_capacity": compute_cap,
        "resource_pressure_index": pressure.round(3),
        "resource_allocation_efficiency": alloc_eff.round(3),
    })

    return fin_df, resource_df