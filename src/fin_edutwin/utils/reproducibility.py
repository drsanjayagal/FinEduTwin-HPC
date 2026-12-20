"""Deterministic RNG helpers. Batches get independent SeedSequences derived from a master seed."""

from __future__ import annotations

import numpy as np


def make_batch_rng(master_seed: int, batch_id: int) -> np.random.Generator:
    """Return a Generator seeded deterministically from (master_seed, batch_id).

    This makes output independent of execution order and safe under future parallelism.
    """
    seed_seq = np.random.SeedSequence([int(master_seed), int(batch_id)])
    return np.random.default_rng(seed_seq)


def derive_child_rng(parent: np.random.Generator, tag: str) -> np.random.Generator:
    """Derive a child generator with an explicit integer state, so successive draws are stable."""
    # Deterministic 64-bit hash of the tag; independent of parent state ordering.
    tag_hash = 1469598103934665603
    for ch in tag.encode("utf-8"):
        tag_hash ^= ch
        tag_hash = (tag_hash * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return np.random.default_rng(np.random.SeedSequence([tag_hash, int(parent.integers(0, 2**63 - 1))]))