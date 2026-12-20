"""Orchestrator for all analytics modules."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .correlation_analysis import analyze_correlations
from .dataset_profiler import profile_dataset
from .dataset_summary import summarize_dataset
from .distribution_analysis import analyze_distributions
from .temporal_analysis import analyze_temporal


def run_all_analytics(root: Path, sample_size: int = 100_000) -> dict[str, Any]:
    root = Path(root)
    results: dict[str, Any] = {}
    results["summary"] = summarize_dataset(root)
    results["profile"] = profile_dataset(root, sample_size=sample_size)
    results["distributions"] = analyze_distributions(root, sample_size=sample_size)
    results["correlations"] = analyze_correlations(root, sample_size=sample_size)
    results["temporal"] = analyze_temporal(root)

    return {
        "root": str(root),
        "run_at": datetime.now(timezone.utc).isoformat(),
        "sample_size": sample_size,
        "outputs": {
            "summary": "reports/analytics/dataset_summary.json",
            "profile": "reports/analytics/dataset_profile.json",
            "distributions": "reports/analytics/distribution_analysis.json",
            "correlations": "reports/analytics/correlation_analysis.json",
            "temporal": "reports/analytics/temporal_analysis.json",
        },
        "completed": list(results.keys()),
    }