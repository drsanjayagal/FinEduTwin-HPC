"""Top-level generation orchestration.

Memory-bounded streaming:

    1. Dimensions (institutions, programmes) — small, cached across runs.
    2. Student batches — each batch generates a cohort, simulates all their
       terms, writes staged Parquet, then marks a checkpoint.
    3. Institutional financials — aggregated from all student batches.
    4. Partition pass — staged files → partitioned datasets under facts/.
    5. Manifest — reconciled row counts read back from Parquet.

Resume policy: any batch whose checkpoint is missing has its staging files
pruned and regenerated. This makes interrupted runs safe to restart.

RNG derivation policy: ``make_batch_rng(seed, batch_id)`` requires
non-negative integers because it feeds ``np.random.SeedSequence``. Student
batches use their loop index (0, 1, 2, …). Dimension tables and the
institutional-aggregate RNG use the reserved high ids defined below — chosen
well above any plausible student-batch count (a 100M-record run is ~40
batches) so they cannot collide.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from ..config import GenerationConfig
from ..generators.base_generator import batch_context
from ..generators.institution_generator import InstitutionGenerator
from ..generators.institutional_financial_generator import (
    finalize_institutional_financials,
    partial_aggregate,
)
from ..generators.programme_generator import ProgrammeGenerator
from ..generators.scenario_generator import generate_scenarios
from ..generators.student_generator import StudentGenerator
from ..generators.temporal_generator import simulate_cohort_terms
from ..storage.parquet_writer import StagingWriter, partition_pass
from ..utils.reproducibility import make_batch_rng
from .checkpoint_manager import CheckpointManager
from .manifest_manager import write_manifest

# Reserved batch ids for RNG derivation of tables that are not keyed by a
# student-batch index. Must be non-negative (SeedSequence requirement) and
# large enough to never collide with a real batch id.
_RESERVED_BATCH_ID_INSTITUTION = 1_000_000_001
_RESERVED_BATCH_ID_PROGRAMME = 1_000_000_002
_RESERVED_BATCH_ID_INSTITUTIONAL_FIN = 1_000_000_003

# Subdirectories of the output root that are *owned* by the pipeline and may
# safely be wiped on a fresh (non-resume) run.
_CLEANABLE_SUBDIRS = (
    "_staging",
    "facts",
    "dimensions",
    "scenarios",
    "metadata",
    "validation",
)

# Staging tables that are keyed by student-batch id.
_STUDENT_STAGING_TABLES = ("student_academic", "student_financial", "students")

# Staging tables that are always regenerated at the end of the pipeline.
# Their batch_id is 0, which can collide with student batch 0 in the
# checkpoint, so we treat them separately and prune them unconditionally.
_INSTITUTIONAL_STAGING_TABLES = (
    "institutional_financial",
    "institutional_resources",
    "institutional_scenarios",
)


@dataclass
class GenerationResult:
    """Summary returned by :meth:`GenerationPipeline.run`."""

    output_root: Path
    batch_id_completed: int
    n_student_terms_requested: int
    n_student_terms_written: int
    tables: list[str] = field(default_factory=list)


class GenerationPipeline:
    """End-to-end synthetic dataset generator.

    Two execution modes:

    * ``run(resume=False)`` — wipe generated artifacts under the output root
      and regenerate from scratch.
    * ``run(resume=True)`` — reuse completed batches recorded in the
      checkpoint, prune any staging files whose batch is not marked
      complete, and regenerate only what is missing.
    """

    def __init__(self, config: GenerationConfig, output_root: Path):
        self.cfg = config
        self.output_root = Path(output_root)
        self.staging = self.output_root / "_staging"
        self.staging_writer = StagingWriter(
            self.staging,
            compression=config.compression,
            compression_level=config.compression_level,
        )
        self.ckpt = CheckpointManager(Path(config.checkpoint_dir))

    # ------------------------------------------------------------------ #
    # Cleanup helpers                                                    #
    # ------------------------------------------------------------------ #

    def _clean_generated_artifacts(self) -> None:
        """Remove prior outputs and clear the checkpoint state.

        Used on a fresh (non-resume) run so we never silently merge new
        data with old files. Non-artifact content under ``output_root``
        (user-added files, etc.) is preserved.
        """
        for sub in _CLEANABLE_SUBDIRS:
            p = self.output_root / sub
            if p.exists():
                shutil.rmtree(p)
        if self.ckpt.state_file.exists():
            self.ckpt.state_file.unlink()

    def _prune_incomplete_staging(self, completed: set[int]) -> None:
        """Remove staging files for batches whose checkpoint is missing.

        A crash between :meth:`StagingWriter.write_batch` and
        :meth:`CheckpointManager.mark_complete` can leave a stale staging
        file for a batch that will be regenerated on resume. We delete it
        first so the fresh write is never silently skipped.

        Institutional tables are always regenerated at the end of the
        pipeline (their ``batch_id`` = 0 collides with student batch 0 in
        the checkpoint set), so they are pruned unconditionally.
        """
        for table_dir in _STUDENT_STAGING_TABLES:
            tdir = self.staging / table_dir
            if not tdir.exists():
                continue
            for f in tdir.glob("batch_*.parquet"):
                try:
                    bid = int(f.stem.split("_")[1])
                except (IndexError, ValueError):
                    continue
                if bid not in completed:
                    f.unlink()

        for table_dir in _INSTITUTIONAL_STAGING_TABLES:
            tdir = self.staging / table_dir
            if not tdir.exists():
                continue
            for f in tdir.glob("batch_*.parquet"):
                f.unlink()

    # ------------------------------------------------------------------ #
    # Public entry point                                                 #
    # ------------------------------------------------------------------ #

    def run(self, resume: bool = False) -> GenerationResult:
        """Execute the full generation pipeline.

        Parameters
        ----------
        resume:
            When ``True``, reuse completed batches from the checkpoint and
            regenerate only missing ones. When ``False``, start clean.
        """
        self.output_root.mkdir(parents=True, exist_ok=True)

        if not resume:
            self._clean_generated_artifacts()
            completed: set[int] = set()
        else:
            completed = self.ckpt.completed_batches()
            self._prune_incomplete_staging(completed)

        # ---- 1. Dimensions (cheap; preserved across resume) -----------
        inst = self._load_or_generate_institution()
        prog = self._load_or_generate_programme(inst)

        # ---- 2. Batch plan --------------------------------------------
        # Approximate terms per student (dropout shortens the tail).
        approx_terms = self.cfg.max_terms_per_student * 0.6
        n_students_total = max(
            1, int(self.cfg.target_student_term_records / approx_terms)
        )
        n_batches = max(
            1,
            int(np.ceil(n_students_total / self.cfg.batch_student_size)),
        )

        partials: list[pl.DataFrame] = []
        fresh_batch_ids: set[int] = set()

        students_offset = 0
        for batch_id in range(n_batches):
            n_students_this_batch = min(
                self.cfg.batch_student_size,
                n_students_total - students_offset,
            )
            if n_students_this_batch <= 0:
                break

            if batch_id in completed:
                students_offset += n_students_this_batch
                continue

            ctx = batch_context(self.cfg, batch_id)
            students = StudentGenerator(
                students_offset, n_students_this_batch
            ).generate(ctx)

            acad, fin = simulate_cohort_terms(students, prog, inst, ctx)
            if acad.height == 0:
                # Degenerate batch (e.g. all students dropped before term 1).
                students_offset += n_students_this_batch
                continue

            partials.append(partial_aggregate(fin, acad, prog))
            fresh_batch_ids.add(batch_id)

            self.staging_writer.write_batch("student_academic", batch_id, acad)
            self.staging_writer.write_batch("student_financial", batch_id, fin)
            self.staging_writer.write_batch(
                "students",
                batch_id,
                students.drop(
                    [
                        "_latent_ability",
                        "_latent_conscientiousness",
                        "_latent_financial_need",
                    ]
                ),
            )

            self.ckpt.mark_complete(batch_id, n_students_this_batch, acad.height)
            students_offset += n_students_this_batch

        # ---- 3. Institutional financials ------------------------------
        # ``fresh_partials`` already contains one aggregate per batch we
        # generated in *this* run. We must add aggregates for any batches
        # that were completed in a *previous* run (resume path) — but must
        # NOT re-add batches we just generated, or we would double-count.
        partials = self._merge_with_resumed_partials(
            fresh_partials=partials,
            fresh_batch_ids=fresh_batch_ids,
            prog=prog,
        )

        if partials:
            combined = (
                pl.concat(partials, how="vertical")
                .group_by(["institution_id", "academic_year", "academic_term"])
                .agg(
                    [
                        pl.col("total_enrolment").sum(),
                        pl.col("new_admissions").sum(),
                        pl.col("student_retention_count").sum(),
                        pl.col("student_dropout_count").sum(),
                        pl.col("tuition_revenue").sum(),
                        pl.col("scholarship_expenditure").sum(),
                        pl.col("_mean_employability").mean(),
                    ]
                )
            )
            rng = make_batch_rng(
                self.cfg.random_seed, _RESERVED_BATCH_ID_INSTITUTIONAL_FIN
            )
            inst_fin, inst_res = finalize_institutional_financials(
                combined, inst, self.cfg, rng
            )
            self.staging_writer.write_batch(
                "institutional_financial", 0, inst_fin
            )
            self.staging_writer.write_batch(
                "institutional_resources", 0, inst_res
            )

            scenarios = generate_scenarios(
                inst_fin, self.cfg, rng, n_scenarios=2000
            )
            if scenarios.height > 0:
                self.staging_writer.write_batch(
                    "institutional_scenarios", 0, scenarios
                )

        # ---- 4. Partition pass: staging → facts/ ----------------------
        partition_cols = self.cfg.partition_columns
        table_spec = [
            ("student_academic", "facts/student_academic"),
            ("student_financial", "facts/student_financial"),
            ("institutional_financial", "facts/institutional_financial"),
            ("institutional_resources", "facts/institutional_resources"),
        ]
        final_counts: dict[str, int] = {}
        for staging_name, final_subpath in table_spec:
            final_counts[staging_name] = partition_pass(
                self.staging,
                self.output_root,
                staging_table=staging_name,
                final_subpath=final_subpath,
                partition_columns=partition_cols,
                compression=self.cfg.compression,
                compression_level=self.cfg.compression_level,
            )

        # ---- 5. Dimension + scenario finalization ---------------------
        self._finalize_student_dimension()
        self._finalize_scenarios()

        # ---- 6. Manifest (reconciled row counts read from Parquet) ----
        tables_for_manifest = [
            "facts/student_academic",
            "facts/student_financial",
            "facts/institutional_financial",
            "facts/institutional_resources",
            "dimensions/students",
            "dimensions/institutions",
            "dimensions/programmes",
            "scenarios/institutional_scenarios",
        ]
        write_manifest(
            self.output_root,
            config_dict=self.cfg.model_dump(),
            tables=tables_for_manifest,
            checkpoint_info={
                "completed_batches": sorted(self.ckpt.completed_batches())
            },
        )

        return GenerationResult(
            output_root=self.output_root,
            batch_id_completed=n_batches - 1,
            n_student_terms_requested=self.cfg.target_student_term_records,
            n_student_terms_written=final_counts.get("student_academic", 0),
            tables=tables_for_manifest,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers                                                   #
    # ------------------------------------------------------------------ #

    def _merge_with_resumed_partials(
        self,
        fresh_partials: list[pl.DataFrame],
        fresh_batch_ids: set[int],
        prog: pl.DataFrame,
    ) -> list[pl.DataFrame]:
        """Combine fresh partials with aggregates reconstructed from disk.

        The critical invariant: each batch's aggregate must appear in the
        returned list **exactly once**. Batches generated in this run are
        already in ``fresh_partials``; batches that were completed in an
        earlier run (resume path) are rebuilt from staging. The set
        difference ``completed - fresh_batch_ids`` gives precisely the
        batches we still need to rebuild.

        Without this distinction the naive reconstruction would re-add the
        freshly generated batches, doubling institutional totals.
        """
        completed = self.ckpt.completed_batches()
        to_reconstruct = completed - fresh_batch_ids
        if not to_reconstruct:
            return fresh_partials

        acad_dir = self.staging / "student_academic"
        fin_dir = self.staging / "student_financial"

        merged = list(fresh_partials)
        for batch_id in sorted(to_reconstruct):
            acad_file = acad_dir / f"batch_{batch_id:06d}.parquet"
            fin_file = fin_dir / f"batch_{batch_id:06d}.parquet"
            if not acad_file.exists() or not fin_file.exists():
                raise FileNotFoundError(
                    f"Checkpoint marks batch {batch_id} complete, but staging "
                    f"files are missing ({acad_file}, {fin_file}). "
                    f"Delete {self.ckpt.state_file} and re-run without "
                    f"--resume to regenerate from scratch."
                )
            acad = pl.read_parquet(acad_file)
            fin = pl.read_parquet(fin_file)
            merged.append(partial_aggregate(fin, acad, prog))

        return merged

    def _finalize_student_dimension(self) -> None:
        """Deduplicate per-batch student files into one dimension table."""
        src = self.staging / "students"
        if not src.exists():
            return
        files = sorted(src.glob("batch_*.parquet"))
        if not files:
            return
        df = pl.concat([pl.read_parquet(f) for f in files], how="vertical")
        df = df.unique(subset=["student_id"], keep="first")
        out = self.output_root / "dimensions" / "students"
        out.mkdir(parents=True, exist_ok=True)
        df.write_parquet(
            out / "students.parquet",
            compression=self.cfg.compression,
            compression_level=self.cfg.compression_level,
        )

    def _finalize_scenarios(self) -> None:
        """Move the staged scenario table into its final location."""
        src = self.staging / "institutional_scenarios" / "batch_000000.parquet"
        if not src.exists():
            return
        out = self.output_root / "scenarios" / "institutional_scenarios"
        out.mkdir(parents=True, exist_ok=True)
        pl.read_parquet(src).write_parquet(
            out / "scenarios.parquet",
            compression=self.cfg.compression,
            compression_level=self.cfg.compression_level,
        )

    def _load_or_generate_institution(self) -> pl.DataFrame:
        """Load institutions from disk, or generate them once and cache."""
        path = (
            self.output_root
            / "dimensions"
            / "institutions"
            / "institutions.parquet"
        )
        if path.exists():
            return pl.read_parquet(path)
        # Reserved non-negative batch id → deterministic RNG stream that
        # cannot collide with any student-batch id.
        ctx = batch_context(self.cfg, _RESERVED_BATCH_ID_INSTITUTION)
        inst = InstitutionGenerator().generate(ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        inst.write_parquet(path, compression=self.cfg.compression)
        return inst

    def _load_or_generate_programme(self, inst: pl.DataFrame) -> pl.DataFrame:
        """Load programmes from disk, or generate them once and cache."""
        path = (
            self.output_root
            / "dimensions"
            / "programmes"
            / "programmes.parquet"
        )
        if path.exists():
            return pl.read_parquet(path)
        ctx = batch_context(self.cfg, _RESERVED_BATCH_ID_PROGRAMME)
        prog = ProgrammeGenerator().generate(ctx)
        path.parent.mkdir(parents=True, exist_ok=True)
        prog.write_parquet(path, compression=self.cfg.compression)
        return prog