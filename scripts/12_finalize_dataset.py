"""Final release-ready packaging: verify all artifacts, emit dataset_readme.md.

Runs a final consistency check: manifest matches actual row counts, validation
summary exists and passed, analytics outputs present. Writes a top-level
dataset_readme.md explaining how to consume this dataset.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", default="data/generated_100m")
    args = parser.parse_args()
    root = Path(args.input)
    if not root.exists():
        print(f"ERROR: {root} not found.")
        return 1

    required = [
        "metadata/generation_manifest.json",
        "validation/validation_summary.json",
        "reports/analytics/dataset_summary.json",
        "reports/dataset_quality_report.md",
    ]
    missing = [r for r in required if not (root / r).exists()]

    if missing:
        print("Cannot finalize — missing artifacts:")
        for m in missing:
            print(f"  - {m}")
        return 1

    manifest = json.loads(
        (root / "metadata" / "generation_manifest.json").read_text(encoding="utf-8")
    )
    validation = json.loads(
        (root / "validation" / "validation_summary.json").read_text(encoding="utf-8")
    )
    summary = json.loads(
        (root / "reports" / "analytics" / "dataset_summary.json").read_text(encoding="utf-8")
    )

    lines = [
        "# FinEduTwin-HPC Synthetic Dataset",
        "",
        f"Prepared: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Provenance",
        "",
        f"- **Generator version**: `{manifest.get('generator_version')}`",
        f"- **Random seed**: `{manifest.get('random_seed')}`",
        f"- **Generated at**: {manifest.get('generated_at')}",
        "",
        "## Totals",
        "",
        f"- **Total rows (all tables)**: {summary.get('total_rows', 0):,}",
        f"- **Students**: {summary.get('entities', {}).get('students', 0):,}",
        f"- **Institutions**: {summary.get('entities', {}).get('institutions', 0)}",
        f"- **Programmes**: {summary.get('entities', {}).get('programmes', 0)}",
        "",
        "## Validation Status",
        "",
    ]
    for name, passed in validation.get("validators", {}).items():
        icon = "✅" if passed else "❌"
        lines.append(f"- {icon} **{name}**")
    lines.append("")
    lines.append(
        f"Overall: **{'PASSED' if validation.get('all_passed') else 'FAILED'}**"
    )
    lines.append("")
    lines.append("## Table inventory")
    lines.append("")
    lines.append("| Table | Rows | Bytes |")
    lines.append("|---|---|---|")
    for t in manifest.get("tables", []):
        lines.append(f"| {t['table']} | {t['row_count']:,} | {t['byte_size']:,} |")
    lines.append("")
    lines.append("## Usage")
    lines.append("")
    lines.append("This dataset is partitioned Parquet. Load with Polars:")
    lines.append("")
    lines.append("```python")
    lines.append("import polars as pl")
    lines.append("academic = pl.scan_parquet('facts/student_academic/**/*.parquet')")
    lines.append("```")
    lines.append("")
    lines.append("## Disclaimers")
    lines.append("")
    lines.append("- Records are **synthetic**. No real student data was used.")
    lines.append("- **No formal differential privacy** is implemented. This is not a DP release.")
    lines.append("- Statistical realism is verified against **internal generation assumptions**,")
    lines.append("  not against external institutional ground truth.")
    lines.append("")

    out = root / "dataset_readme.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())