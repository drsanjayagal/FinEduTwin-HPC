"""Programme dimension. Every programme belongs to exactly one institution."""

from __future__ import annotations

import numpy as np
import polars as pl

from .. import constants as C
from .base_generator import BaseGenerator, GenerationContext


class ProgrammeGenerator(BaseGenerator):
    name = "programme"

    def generate(self, ctx: GenerationContext) -> pl.DataFrame:
        n = ctx.config.number_of_programmes
        n_inst = ctx.config.number_of_institutions
        rng = ctx.rng("programme")

        # Distribute programmes across institutions (round-robin with jitter)
        inst_ids = np.array([f"INST_{i:05d}" for i in range(1, n_inst + 1)], dtype=object)
        assignment = rng.choice(inst_ids, size=n)

        p_ids = np.array([f"PROG_{i:06d}" for i in range(1, n + 1)], dtype=object)
        discipline = rng.choice(C.DISCIPLINE_CATEGORIES, size=n,
                                p=[0.20, 0.18, 0.12, 0.10, 0.12, 0.15, 0.08, 0.05])
        level = rng.choice(C.PROGRAMME_LEVELS, size=n, p=[0.75, 0.25])
        duration = np.where(level == "Undergraduate", rng.integers(3, 5, n), rng.integers(1, 3, n))
        annual_fee = np.where(level == "Undergraduate",
                              rng.uniform(900, 3000, n),
                              rng.uniform(1500, 6000, n)).round(2)
        capacity = rng.integers(40, 400, n)

        # Difficulty and employability vary by discipline (documented assumptions)
        difficulty_map = {
            "Engineering": 0.75, "Business": 0.55, "HealthSciences": 0.80,
            "Humanities": 0.50, "SocialSciences": 0.55, "NaturalSciences": 0.70,
            "Education": 0.55, "Arts": 0.50,
        }
        employ_map = {
            "Engineering": 0.85, "Business": 0.75, "HealthSciences": 0.90,
            "Humanities": 0.60, "SocialSciences": 0.65, "NaturalSciences": 0.75,
            "Education": 0.70, "Arts": 0.55,
        }
        diff = np.array([difficulty_map[d] for d in discipline])
        employ = np.array([employ_map[d] for d in discipline])
        demand = np.clip(0.4 + 0.3 * (employ - 0.5) + rng.normal(0, 0.1, n), 0.1, 1.0)

        return pl.DataFrame({
            "programme_id": p_ids,
            "institution_id": assignment,
            "discipline_category": discipline,
            "programme_level": level,
            "programme_duration": duration.astype(np.int32),
            "annual_tuition_fee": annual_fee,
            "programme_capacity": capacity.astype(np.int32),
            "programme_demand_index": demand.round(3),
            "employability_index": (employ + rng.normal(0, 0.05, n)).clip(0.1, 1.0).round(3),
            "academic_difficulty_index": (diff + rng.normal(0, 0.05, n)).clip(0.1, 1.0).round(3),
        })