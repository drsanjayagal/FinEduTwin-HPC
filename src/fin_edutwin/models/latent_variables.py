"""Latent traits — the causal backbone of the synthetic population.

Each student has three continuous latent traits (ability, conscientiousness, financial_need).
Every observable feature is a noisy monotone function of these traits and prior state. This
is what makes the resulting correlations *scientific* rather than arbitrary.
"""

from __future__ import annotations

import numpy as np

from .distributions import correlated_latents


def sample_student_traits(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    """Return a dict of latent traits (all ~ N(0,1), mildly correlated)."""
    lat = correlated_latents(rng, n=n, n_dims=3, target_corr=0.25)
    return {
        "ability": lat[:, 0],
        "conscientiousness": lat[:, 1],
        "financial_need": lat[:, 2],
    }


def sample_institution_traits(rng: np.random.Generator, n: int) -> dict[str, np.ndarray]:
    lat = correlated_latents(rng, n=n, n_dims=3, target_corr=0.30)
    return {
        "reputation": lat[:, 0],
        "operational_efficiency": lat[:, 1],
        "financial_headroom": lat[:, 2],
    }