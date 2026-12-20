"""Shared fixtures for the test suite.

Uses a session-scoped `generated_dataset` fixture so tests that need a full
generated dataset share one (regenerating per-test would blow up suite time).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from fin_edutwin.config import load_config
from fin_edutwin.pipelines.generation_pipeline import GenerationPipeline

_SMALL_OVERRIDES = {
    "target_student_term_records": 2000,
    "batch_student_size": 500,
    "number_of_institutions": 3,
    "number_of_programmes": 10,
    "random_seed": 42,
}


def _small_config(tmp_path: Path):
    cfg = load_config("configs/development.yaml", overrides=_SMALL_OVERRIDES)
    # Redirect checkpoint dir into the test's temp space
    return cfg.model_copy(update={"checkpoint_dir": str(tmp_path / "ckpt")})


@pytest.fixture
def small_config(tmp_path: Path):
    """A cheap config suitable for per-test generation (~1-2s per run)."""
    return _small_config(tmp_path)


@pytest.fixture(scope="session")
def generated_dataset(tmp_path_factory):
    """Session-scoped generated dataset — shared by tests that only inspect it.

    Generated once per test session. Slow tests should use this fixture
    rather than generating their own.
    """
    tmp = tmp_path_factory.mktemp("shared")
    cfg = load_config("configs/development.yaml", overrides=_SMALL_OVERRIDES)
    cfg = cfg.model_copy(update={"checkpoint_dir": str(tmp / "ckpt")})
    out = tmp / "data"
    GenerationPipeline(cfg, out).run(resume=False)
    return out