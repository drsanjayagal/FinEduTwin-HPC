"""Student dimension. IDs are stable across all tables for the lifetime of a batch's students."""

from __future__ import annotations

import numpy as np
import polars as pl

from .. import constants as C
from ..models.distributions import truncated_normal
from ..models.latent_variables import sample_student_traits
from .base_generator import BaseGenerator, GenerationContext


class StudentGenerator(BaseGenerator):
    name = "student"

    def __init__(self, global_id_offset: int, n_students: int):
        self.global_id_offset = global_id_offset
        self.n_students = n_students

    def generate(self, ctx: GenerationContext) -> pl.DataFrame:
        n = self.n_students
        rng = ctx.rng(f"student_batch_{ctx.batch_id}")
        traits = sample_student_traits(rng, n)

        # Global IDs (used across batches; deterministic from offset)
        global_idx = self.global_id_offset + np.arange(n)
        student_ids = np.array([f"STU_{i:010d}" for i in global_idx], dtype=object)

        # --- observable traits derived from latents + noise ---
        gender = rng.choice(C.GENDER_CATEGORIES, size=n, p=[0.49, 0.49, 0.01, 0.01])
        socio = np.empty(n, dtype=object)
        p_socio = [0.15, 0.20, 0.30, 0.20, 0.15]
        # Financial need shifts the socioeconomic distribution
        for i in range(n):
            shift = int(np.clip(round(traits["financial_need"][i] * 0.7), -2, 2))
            p = np.array(p_socio)
            p = np.roll(p, -shift)  # negative shift → up (poorer)
            p = p / p.sum()
            socio[i] = rng.choice(C.SOCIOECONOMIC_CATEGORIES, p=p)
        income_map = {"Low": 18000, "LowerMiddle": 35000, "Middle": 55000,
                      "UpperMiddle": 85000, "High": 140000}
        family_income = np.array([income_map[s] for s in socio]) + rng.normal(0, 4000, n)
        family_income = np.maximum(family_income, 8000)

        region = rng.choice(C.GEOGRAPHIC_REGIONS, size=n)
        urban_rural = rng.choice(C.URBAN_RURAL, size=n, p=[0.55, 0.25, 0.20])
        first_gen = (rng.random(n) < 0.35).astype(np.int8)

        age = rng.integers(17, 24, n)
        prior_acad = truncated_normal(
            rng,
            mean=ctx.config.prior_academic_distribution["mean"],
            sd=ctx.config.prior_academic_distribution["sd"],
            low=ctx.config.prior_academic_distribution["low"],
            high=ctx.config.prior_academic_distribution["high"],
            size=n,
        ) + 4 * traits["ability"] + 3 * traits["conscientiousness"]
        prior_acad = np.clip(prior_acad, 40, 100).round(2)

        entrance = (prior_acad + 6 * traits["ability"] + rng.normal(0, 4, n)).clip(30, 100).round(2)

        # Scholarship eligibility: poor + able students are likely eligible
        logit = -0.8 - 0.6 * traits["financial_need"] + 0.5 * traits["ability"]
        eligible_p = 1 / (1 + np.exp(-logit))
        scholarship_eligible = (rng.random(n) < eligible_p).astype(np.int8)

        # admission cohort / year / term
        start_year, end_year = ctx.config.academic_year_range
        years = rng.integers(start_year, end_year + 1, n)
        terms = rng.choice(C.ACADEMIC_TERMS, size=n, p=[0.55, 0.45])

        return pl.DataFrame({
            "student_id": student_ids,
            "synthetic_person_id": student_ids,   # 1:1 in this implementation
            "admission_cohort": years.astype(np.int32),
            "admission_year": years.astype(np.int32),
            "admission_term": terms,
            "gender_category": gender,
            "age_at_admission": age.astype(np.int32),
            "socioeconomic_category": socio,
            "family_income_bracket": family_income.round(0),
            "geographic_region": region,
            "urban_rural_category": urban_rural,
            "prior_academic_performance": prior_acad,
            "entrance_score": entrance,
            "first_generation_student": first_gen,
            "scholarship_eligibility": scholarship_eligible,
            # latents kept for downstream (dropped before write)
            "_latent_ability": traits["ability"].round(4),
            "_latent_conscientiousness": traits["conscientiousness"].round(4),
            "_latent_financial_need": traits["financial_need"].round(4),
        })