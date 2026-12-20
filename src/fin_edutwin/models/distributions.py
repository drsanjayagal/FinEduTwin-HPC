"""Sampling primitives used throughout generation. All support a `size` argument for vectorization."""

from __future__ import annotations

import numpy as np
from scipy import stats


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def truncated_normal(rng: np.random.Generator, mean: float, sd: float, low: float, high: float,
                     size: int) -> np.ndarray:
    """Rejection-free truncated normal via inverse CDF."""
    a = (low - mean) / sd
    b = (high - mean) / sd
    u = rng.uniform(stats.norm.cdf(a), stats.norm.cdf(b), size=size)
    return np.clip(stats.norm.ppf(u) * sd + mean, low, high)


def beta_scaled(rng: np.random.Generator, a: float, b: float, low: float, high: float,
                size: int) -> np.ndarray:
    """Beta on [0,1] mapped to [low, high]."""
    return low + (high - low) * rng.beta(a, b, size=size)


def categorical(rng: np.random.Generator, probabilities: list[float], labels: list[str],
                size: int) -> np.ndarray:
    p = np.asarray(probabilities, dtype=float)
    p = p / p.sum()
    idx = rng.choice(len(labels), size=size, p=p)
    return np.asarray(labels, dtype=object)[idx]


def correlated_latents(rng: np.random.Generator, n: int, n_dims: int,
                       target_corr: float = 0.35) -> np.ndarray:
    """Sample n × n_dims correlated Gaussian latents with equicorrelation ~ target_corr."""
    cov = np.full((n_dims, n_dims), target_corr)
    np.fill_diagonal(cov, 1.0)
    # Cholesky for exact multivariate normal
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((n, n_dims))
    return z @ L.T