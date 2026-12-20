"""Base class for all generators. Owns RNG derivation and ensures reproducibility."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import polars as pl

from ..config import GenerationConfig
from ..utils.reproducibility import derive_child_rng, make_batch_rng


@dataclass
class GenerationContext:
    config: GenerationConfig
    batch_id: int
    master_rng: np.random.Generator

    def rng(self, tag: str) -> np.random.Generator:
        return derive_child_rng(self.master_rng, tag)


class BaseGenerator(ABC):
    """Subclasses implement `generate(ctx) -> pl.DataFrame`."""

    name: str = "base"

    @abstractmethod
    def generate(self, ctx: GenerationContext) -> pl.DataFrame: ...


def batch_context(config: GenerationConfig, batch_id: int) -> GenerationContext:
    return GenerationContext(
        config=config,
        batch_id=batch_id,
        master_rng=make_batch_rng(config.random_seed, batch_id),
    )