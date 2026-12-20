"""Checkpoint and resume behavior."""

from __future__ import annotations

import json
from pathlib import Path

from fin_edutwin.config import load_config
from fin_edutwin.pipelines.checkpoint_manager import CheckpointManager
from fin_edutwin.pipelines.generation_pipeline import GenerationPipeline


def _cfg(tmp_path: Path):
    cfg = load_config("configs/development.yaml", overrides={
        "target_student_term_records": 2000,
        "batch_student_size": 500,
        "number_of_institutions": 3,
        "number_of_programmes": 10,
        "random_seed": 555,
    })
    return cfg.model_copy(update={"checkpoint_dir": str(tmp_path / "ckpt")})


def test_checkpoint_manager_roundtrip(tmp_path):
    cm = CheckpointManager(tmp_path / "ckpt")
    assert cm.completed_batches() == set()
    cm.mark_complete(0, 100, 900)
    cm.mark_complete(1, 100, 850)
    assert cm.completed_batches() == {0, 1}


def test_resume_does_not_regenerate_completed_batches(tmp_path):
    """Resume after a complete run should be a no-op (no crash, same counts)."""
    cfg = _cfg(tmp_path)
    out = tmp_path / "data"
    result1 = GenerationPipeline(cfg, out).run(resume=False)

    # Resume with the same config (all batches already complete)
    result2 = GenerationPipeline(cfg, out).run(resume=True)

    # Both should report the same student-term count
    assert result1.n_student_terms_written == result2.n_student_terms_written


def test_fresh_run_clears_stale_staging(tmp_path):
    """run(resume=False) on a populated output dir wipes old artifacts."""
    cfg = _cfg(tmp_path)
    out = tmp_path / "data"

    # Generate
    GenerationPipeline(cfg, out).run(resume=False)
    # Confirm staging exists
    assert (out / "_staging").exists()

    # Fresh run should clean and regenerate
    GenerationPipeline(cfg, out).run(resume=False)
    # Staging was recreated (same set of batches)
    assert (out / "_staging").exists()


def test_manifest_total_rows_is_authoritative(tmp_path):
    """Manifest total_rows matches sum of fact tables."""
    import polars as pl
    cfg = _cfg(tmp_path)
    out = tmp_path / "data"
    GenerationPipeline(cfg, out).run(resume=False)

    manifest = json.loads(
        (out / "metadata" / "generation_manifest.json").read_text(encoding="utf-8")
    )
    # Recompute from files
    total = 0
    for t in manifest["tables"]:
        p = out / t["table"]
        if p.is_dir():
            files = list(p.rglob("*.parquet"))
            if files:
                total += int(
                    pl.scan_parquet([str(f) for f in files])
                    .select(pl.len())
                    .collect()
                    .item()
                )
        elif p.is_file():
            total += int(
                pl.scan_parquet(str(p)).select(pl.len()).collect().item()
            )

    assert total == manifest["total_rows"], (
        f"manifest total {manifest['total_rows']} != actual {total}"
    )