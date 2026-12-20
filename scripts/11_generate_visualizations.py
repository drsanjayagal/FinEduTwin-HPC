"""Generate summary visualizations from a generated dataset.

Optional — requires matplotlib. Uses the sampled analytics outputs so it runs
quickly even against a 100M dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="data/generated_100m")
    args = parser.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping visualizations.")
        print("Install with: pip install matplotlib")
        return 0

    root = Path(args.input)
    analytics_dir = root / "reports" / "analytics"
    out_dir = root / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: temporal trends
    temporal = json.loads((analytics_dir / "temporal_analysis.json").read_text(encoding="utf-8"))
    trend = temporal.get("trends", {}).get("student_academic", [])
    if trend:
        labels = [f"{r['academic_year']} {r['academic_term']}" for r in trend]
        cgpa = [r["avg_cgpa"] for r in trend]
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(labels, cgpa, marker="o")
        ax.set_ylabel("Average CGPA")
        ax.set_title("Average CGPA by academic term")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(out_dir / "avg_cgpa_by_term.png", dpi=120)
        plt.close(fig)

    # Fig 2: distribution quantiles
    dist = json.loads((analytics_dir / "distribution_analysis.json").read_text(encoding="utf-8"))
    academic = dist.get("tables", {}).get("facts/student_academic", {}).get("columns", {})
    if "examination_score" in academic:
        q = academic["examination_score"]
        fig, ax = plt.subplots(figsize=(8, 5))
        pct_keys = ["p01", "p05", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]
        pct_vals = [q.get(k, 0) for k in pct_keys]
        ax.bar(pct_keys, pct_vals)
        ax.set_ylabel("Examination score")
        ax.set_title("Examination score percentiles")
        fig.tight_layout()
        fig.savefig(out_dir / "exam_score_percentiles.png", dpi=120)
        plt.close(fig)

    # Fig 3: correlation heatmap (academic, top features only)
    corr = json.loads((analytics_dir / "correlation_analysis.json").read_text(encoding="utf-8"))
    matrix = corr.get("matrices", {}).get("academic", {})
    if matrix:
        cols = [c for c in matrix if c in (
            "attendance_percentage", "internal_assessment_score",
            "examination_score", "current_semester_cgpa",
            "academic_stress_proxy", "dropout_risk_score",
        )]
        if len(cols) >= 3:
            data = [[matrix[a].get(b, 0) for b in cols] for a in cols]
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(data, vmin=-1, vmax=1, cmap="RdBu_r")
            ax.set_xticks(range(len(cols)))
            ax.set_yticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=45, ha="right")
            ax.set_yticklabels(cols)
            ax.set_title("Academic feature correlations")
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(out_dir / "academic_correlation_heatmap.png", dpi=120)
            plt.close(fig)

    print(f"Wrote figures to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())