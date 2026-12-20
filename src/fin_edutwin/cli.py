"""FinEduTwin-HPC command-line interface.

Commands:

    fin-edutwin generate    Generate a synthetic dataset from a YAML config.
    fin-edutwin resume      Resume an interrupted generation.
    fin-edutwin validate    Run structural (or full) validation on a dataset.
    fin-edutwin analyze     Run all analytics modules (profiler, distributions, correlations, temporal, summary).
    fin-edutwin report      Print a reconciled summary from the manifest.
    fin-edutwin system-info Report machine specs and batch-size guidance.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

import click
import psutil

from . import __version__
from .config import load_config
from .pipelines.generation_pipeline import GenerationPipeline

log = logging.getLogger("fin_edutwin")

_GENERATED_SUBDIRS = (
    "_staging",
    "facts",
    "dimensions",
    "scenarios",
    "metadata",
    "validation",
    "reports",
)


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def _has_generated_artifacts(out_root: Path) -> bool:
    if not out_root.exists():
        return False
    for sub in _GENERATED_SUBDIRS:
        p = out_root / sub
        if p.exists() and any(f.is_file() for f in p.rglob("*")):
            return True
    return False


def _clean_generated_artifacts(out_root: Path) -> None:
    for sub in _GENERATED_SUBDIRS:
        p = out_root / sub
        if p.exists():
            shutil.rmtree(p)


@click.group()
@click.version_option(version=__version__, prog_name="fin-edutwin")
@click.option("-v", "--verbose", is_flag=True, help="Enable debug logging.")
def main(verbose: bool) -> None:
    """FinEduTwin-HPC — scalable synthetic academic–financial data generation."""
    _setup_logging(verbose)


@main.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
@click.option("--output", "-o", default="data/generated", type=click.Path())
@click.option("--dry-run", is_flag=True, help="Validate config and print plan without generating.")
@click.option("--overwrite", is_flag=True, help="Confirm overwrite of existing generated artifacts.")
def generate(config: str, output: str, dry_run: bool, overwrite: bool) -> None:
    """Generate a synthetic dataset from a YAML configuration."""
    cfg = load_config(config)
    out_root = Path(output)

    has_prior = _has_generated_artifacts(out_root)
    if has_prior and not overwrite:
        click.echo(
            f"ERROR: output directory '{out_root}' already contains generated "
            f"artifacts.\nRe-run with --overwrite to confirm.",
            err=True,
        )
        sys.exit(2)

    click.echo(f"[config] target records: {cfg.target_student_term_records:,}")
    click.echo(f"[config] batch size: {cfg.batch_student_size:,} students/batch")
    click.echo(f"[config] random seed: {cfg.random_seed}")
    click.echo(f"[config] institutions: {cfg.number_of_institutions}")
    click.echo(f"[config] programmes: {cfg.number_of_programmes}")
    click.echo(f"[output] {out_root}")

    approx_terms = cfg.max_terms_per_student * 0.6
    n_students = max(1, int(cfg.target_student_term_records / approx_terms))
    n_batches = max(1, int((n_students + cfg.batch_student_size - 1) // cfg.batch_student_size))
    click.echo(f"[plan] ~{n_students:,} students across {n_batches} batch(es)")

    if dry_run:
        click.echo("DRY RUN — nothing written.")
        return

    if has_prior and overwrite:
        _clean_generated_artifacts(out_root)
        click.echo(f"[cleanup] removed prior generated artifacts under {out_root}")

    pipeline = GenerationPipeline(cfg, out_root)
    result = pipeline.run(resume=False)

    click.echo("\n=== Generation complete ===")
    click.echo(f"Requested student-term records: {result.n_student_terms_requested:,}")
    click.echo(f"Actual student-term records:    {result.n_student_terms_written:,}")
    click.echo(f"Output: {result.output_root}")


@main.command()
@click.option("--config", "-c", required=True, type=click.Path(exists=True))
@click.option("--output", "-o", default="data/generated", type=click.Path())
def resume(config: str, output: str) -> None:
    """Resume an interrupted generation."""
    cfg = load_config(config)
    out_root = Path(output)
    if not out_root.exists():
        click.echo(f"ERROR: no existing output at {out_root}", err=True)
        sys.exit(2)
    pipeline = GenerationPipeline(cfg, out_root)
    result = pipeline.run(resume=True)
    click.echo(f"Resumed and completed: {result.n_student_terms_written:,} records.")


@main.command()
@click.option("--input", "-i", "input_dir", required=True, type=click.Path(exists=True))
@click.option("--strict", is_flag=True, help="Exit non-zero if validation reports a failure.")
@click.option("--full", is_flag=True, help="Run all validators.")
@click.option("--sample-size", default=50_000, type=int, show_default=True)
def validate(input_dir: str, strict: bool, full: bool, sample_size: int) -> None:
    """Run structural validation, or the full suite with --full."""
    root = Path(input_dir)
    if full:
        from .validation.validation_runner import run_full_validation
        report = run_full_validation(root, sample_size=sample_size)
        click.echo(json.dumps(report, indent=2))
        if strict and not report.get("all_passed", False):
            sys.exit(1)
    else:
        from .validation.structural_validator import validate_dataset
        report = validate_dataset(root)
        click.echo(json.dumps(report, indent=2))
        if strict and not report.get("passed", False):
            sys.exit(1)


@main.command()
@click.option("--input", "-i", "input_dir", required=True, type=click.Path(exists=True))
@click.option("--sample-size", default=100_000, type=int, show_default=True)
def analyze(input_dir: str, sample_size: int) -> None:
    """Run all analytics modules and write reports to <input>/reports/analytics/."""
    from .analytics.runner import run_all_analytics
    root = Path(input_dir)
    result = run_all_analytics(root, sample_size=sample_size)
    click.echo(json.dumps(result, indent=2))


@main.command()
@click.option("--input", "-i", "input_dir", required=True, type=click.Path(exists=True))
def report(input_dir: str) -> None:
    """Print a reconciled summary of a generated dataset from its manifest."""
    root = Path(input_dir)
    manifest_path = root / "metadata" / "generation_manifest.json"
    if not manifest_path.exists():
        click.echo("ERROR: manifest missing — dataset may be incomplete.", err=True)
        sys.exit(2)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    click.echo(f"Generator version: {manifest['generator_version']}")
    click.echo(f"Total rows across all tables: {manifest['total_rows']:,}")
    for t in manifest["tables"]:
        click.echo(
            f"  {t['table']:<40} {t['row_count']:>15,} rows  "
            f"{t['byte_size'] / 1e6:>8.2f} MB"
        )


@main.command("system-info")
def system_info() -> None:
    """Display machine information relevant to generation planning."""
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(".")
    info = {
        "python_version": sys.version.split()[0],
        "platform": sys.platform,
        "cpu_count": psutil.cpu_count(logical=True),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gb": round(mem.total / 1e9, 2),
        "ram_available_gb": round(mem.available / 1e9, 2),
        "disk_total_gb": round(disk.total / 1e9, 2),
        "disk_free_gb": round(disk.free / 1e9, 2),
    }
    click.echo(json.dumps(info, indent=2))

    avail = mem.available / 1e9
    if avail < 4:
        click.echo("\n[recommendation] <4GB free RAM — use batch_student_size ≤ 25,000.")
    elif avail < 8:
        click.echo("\n[recommendation] 4-8GB free RAM — use batch_student_size ≤ 100,000.")
    else:
        click.echo("\n[recommendation] ≥8GB free RAM — batch_student_size up to 250,000 is safe.")


if __name__ == "__main__":
    main()