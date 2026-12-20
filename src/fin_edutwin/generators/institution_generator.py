"""Institution dimension. All synthetic — no real names."""

from __future__ import annotations

import numpy as np
import polars as pl

from .. import constants as C
from ..models.latent_variables import sample_institution_traits
from .base_generator import BaseGenerator, GenerationContext


class InstitutionGenerator(BaseGenerator):
    name = "institution"

    def generate(self, ctx: GenerationContext) -> pl.DataFrame:
        n = ctx.config.number_of_institutions
        rng = ctx.rng("institution")
        traits = sample_institution_traits(rng, n)

        ids = np.array([f"INST_{i:05d}" for i in range(1, n + 1)], dtype=object)
        inst_type = rng.choice(C.INSTITUTION_TYPES, size=n, p=[0.45, 0.25, 0.20, 0.10])
        size_cat = rng.choice(C.INSTITUTION_SIZE, size=n, p=[0.20, 0.35, 0.30, 0.15])
        funding = rng.choice(C.FUNDING_MODELS, size=n, p=[0.40, 0.30, 0.15, 0.15])
        age_cat = rng.choice(C.INSTITUTION_AGE, size=n, p=[0.55, 0.30, 0.15])
        region = rng.choice(C.GEOGRAPHIC_REGIONS, size=n)

        # Reputation correlates with type and age
        rep = 50 + 10 * traits["reputation"] + np.where(inst_type == "PublicUniversity", 5, 0)
        rep = np.clip(rep, 10, 100)
        eff = np.clip(0.75 + 0.15 * traits["operational_efficiency"], 0.30, 1.0)
        infra = np.clip(0.65 + 0.20 * traits["operational_efficiency"], 0.20, 1.0)

        return pl.DataFrame({
            "institution_id": ids,
            "institution_type": inst_type,
            "institution_size_category": size_cat,
            "university_funding_model": funding,
            "geographic_region": region,
            "institution_age_category": age_cat,
            "programme_diversity": np.clip(0.4 + 0.2 * traits["reputation"], 0.1, 1.0).round(3),
            "faculty_student_ratio": np.clip(0.08 + 0.03 * rng.standard_normal(n) + 0.02, 0.02, 0.25).round(3),
            "infrastructure_index": infra.round(3),
            "research_intensity": np.clip(0.2 + 0.15 * traits["reputation"] + 0.1 * rng.standard_normal(n), 0.0, 1.0).round(3),
            "institutional_reputation_index": rep.round(2),
            "operational_efficiency_index": eff.round(3),
            "_latent_financial_headroom": traits["financial_headroom"].round(4),
        })