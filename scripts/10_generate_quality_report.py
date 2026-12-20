"""Generate a consolidated Markdown quality report from validation + analytics outputs."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _load(p: Path) -> dict:
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="data/generated_100m")
    parser.add_argument("--output", "-o", default=None,
                        help="Output .md path (default: <input>/reports/dataset_quality_report.md)")
    args = parser.parse_args()

    root = Path(args.input)
    out = Path(args.output) if args.output else \
        root / "reports" / "dataset_quality_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)

    validation = {
        k: _load(root / "validation" / f"{k}.json")
        for k in (
            "validation_summary",
            "structural_validation", "statistical_validation",
            "temporal_validation", "referential_validation",
            "fairness_validation", "privacy_audit", "leakage_validation",
        )
    }
    analytics = {
        k: _load(root / "reports" / "analytics" / f"{k}.json")
        for k in (
            "dataset_summary", "dataset_profile", "distribution_analysis",
            "correlation_analysis", "temporal_analysis",
        )
    }

    lines = [
        "# Dataset Quality Report",
        "",
        f"- **Dataset root**: `{root}`",
        f"- **Generated at**: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Summary",
        "",
    ]

    summary = analytics.get("dataset_summary", {})
    if summary:
        lines.append(f"- **Total rows (all tables)**: {summary.get('total_rows', 0):,}")
        lines.append(f"- **Students**: {summary.get('entities', {}).get('students', 0):,}")
        lines.append(f"- **Institutions**: {summary.get('entities', {}).get('institutions', 0)}")
        lines.append(f"- **Programmes**: {summary.get('entities', {}).get('programmes', 0)}")
        lines.append(f"- **Generator version**: {summary.get('generator_version', '?')}")
        lines.append(f"- **Random seed**: {summary.get('random_seed', '?')}")
        lines.append("")

    # Validation table
    vs = validation.get("validation_summary", {})
    lines.append("## Validation")
    lines.append("")
    lines.append("| Validator | Passed | Findings |")
    lines.append("|---|---|---|")
    for name, passed in vs.get("validators", {}).items():
        icon = "✅" if passed else "❌"
        findings = vs.get("finding_counts", {}).get(name, 0)
        lines.append(f"| {name} | {icon} | {findings} |")
    lines.append("")

    # Correlations
    corr = analytics.get("correlation_analysis", {})
    if corr.get("matrices", {}).get("academic"):
        lines.append("## Key Correlations (academic)")
        lines.append("")
        matrix = corr["matrices"]["academic"]
        pairs_to_report = [
            ("attendance_percentage", "examination_score"),
            ("internal_assessment_score", "examination_score"),
            ("attendance_percentage", "current_semester_cgpa"),
            ("academic_stress_proxy", "dropout_risk_score"),
            ("backlog_count", "current_semester_cgpa"),
        ]
        for a, b in pairs_to_report:
            if a in matrix and b in matrix[a]:
                lines.append(f"- `{a}` ↔ `{b}`: **{matrix[a][b]}**")
        lines.append("")

    # Temporal summary
    trend = analytics.get("temporal_analysis", {}).get("trends", {}).get("student_academic", [])
    if trend:
        lines.append("## Temporal Trends (sample)")
        lines.append("")
        lines.append("| Year | Term | Records | Avg CGPA | Success rate | Dropout risk |")
        lines.append("|---|---|---|---|---|---|")
        for row in trend[:14]:
            lines.append(
                f"| {row.get('academic_year')} | {row.get('academic_term')} "
                f"| {row.get('n_records', 0):,} | {row.get('avg_cgpa')} "
                f"| {row.get('success_rate')} | {row.get('avg_dropout_risk')} |"
            )
        lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append("- Records are synthetic. Statistical relationships are *internal to the generation assumptions*, ")
    lines.append("  not validated against real institutional ground truth.")
    lines.append("- No formal differential privacy mechanism is implemented.")
    lines.append("")

    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())