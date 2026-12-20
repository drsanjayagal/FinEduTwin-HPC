"""Orchestrator: runs the full validation suite and writes a summary + markdown."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .fairness_validator import validate_fairness
from .leakage_validator import validate_leakage
from .privacy_validator import validate_privacy
from .referential_validator import validate_referential
from .statistical_validator import validate_statistics
from .structural_validator import validate_dataset
from .temporal_validator import validate_temporal


def run_full_validation(root: Path, sample_size: int = 50_000) -> dict:
    root = Path(root)
    results = {
        "structural":  validate_dataset(root),
        "statistical": validate_statistics(root, sample_size=sample_size),
        "temporal":    validate_temporal(root),
        "referential": validate_referential(root),
        "fairness":    validate_fairness(root, sample_size=sample_size),
        "privacy":     validate_privacy(root, sample_size=sample_size),
        "leakage":     validate_leakage(root),
    }

    combined = {
        "root": str(root),
        "run_at": datetime.now(timezone.utc).isoformat(),
        "sample_size": sample_size,
        "validators": {k: bool(v.get("passed", False)) for k, v in results.items()},
        "all_passed": all(v.get("passed", False) for v in results.values()),
        "finding_counts": {k: len(v.get("findings", [])) for k, v in results.items()},
        "reports": {
            "structural":  "validation/structural_validation.json",
            "statistical": "validation/statistical_validation.json",
            "temporal":    "validation/temporal_validation.json",
            "referential": "validation/referential_validation.json",
            "fairness":    "validation/fairness_validation.json",
            "privacy":     "validation/privacy_audit.json",
            "leakage":     "validation/leakage_validation.json",
        },
    }
    out_dir = root / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation_summary.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    _write_markdown(out_dir / "validation_summary.md", combined, results)
    return combined


def _write_markdown(path: Path, combined: dict, results: dict) -> None:
    """Human-readable mirror of the summary."""
    lines = [
        "# Validation Summary",
        "",
        f"- **Root**: `{combined['root']}`",
        f"- **Run at**: {combined['run_at']}",
        f"- **Sample size**: {combined['sample_size']:,}",
        f"- **All passed**: {'✅ YES' if combined['all_passed'] else '❌ NO'}",
        "",
        "## Per-validator status",
        "",
        "| Validator | Passed | Findings |",
        "|---|---|---|",
    ]
    for name, passed in combined["validators"].items():
        n = combined["finding_counts"][name]
        icon = "✅" if passed else "❌"
        lines.append(f"| {name} | {icon} | {n} |")
    lines.append("")
    lines.append("## Findings")
    lines.append("")
    for name, result in results.items():
        findings = result.get("findings", [])
        if not findings:
            lines.append(f"### {name}: no findings")
            continue
        lines.append(f"### {name}: {len(findings)} finding(s)")
        for f in findings:
            lines.append(f"- {f}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")