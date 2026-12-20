"""Logistic outcome generation. All thresholds live in the config, not here."""

from __future__ import annotations

import numpy as np

from .distributions import sigmoid


def logistic_probability(features: np.ndarray, weights: np.ndarray, intercept: float) -> np.ndarray:
    """features: [n, k]. weights: [k]. Returns P(y=1)."""
    return sigmoid(features @ weights + intercept)


def bernoulli(rng: np.random.Generator, p: np.ndarray) -> np.ndarray:
    return rng.random(len(p)) < p