"""Generate a machine-readable data dictionary from configs/schema.yaml.

Outputs:
    <output>/metadata/data_dictionary.json  — full machine-readable
    docs/DATA_DICTIONARY.md                 — human-readable (optional --write-docs)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schema", default="configs/schema.yaml")
    parser.add_argument("--output", default="data/generated/metadata")
    parser.add_argument("--write-docs", action="store_true",
                        help="Also write docs/DATA_DICTIONARY.md")
    args = parser.parse_args()

    schema = yaml.safe_load(Path(args.schema).read_text(encoding="utf-8"))
    tables = schema["tables"]
    targets = schema.get("targets", {})

    dictionary = {
        "version": schema.get("version", "unknown"),
        "generated_from": args.schema,
        "tables": {},
        "targets": targets,
    }

    for tname, tdef in tables.items():
        dictionary["tables"][tname] = {
            "grain": tdef.get("grain"),
            "primary_key": tdef.get("primary_key"),
            "composite_primary_key": tdef.get("composite_primary_key"),
            "foreign_keys": tdef.get("foreign_keys", {}),
            "partitioning": tdef.get("partitioning"),
            "columns": tdef.get("columns", {}),
        }

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_dictionary.json").write_text(
        json.dumps(dictionary, indent=2), encoding="utf-8"
    )
    print(f"Wrote {out_dir / 'data_dictionary.json'}")

    if args.write_docs:
        _write_md(dictionary)

    return 0


def _write_md(dictionary: dict) -> None:
    lines = [
        "# Data Dictionary",
        "",
        f"Version: `{dictionary['version']}`",
        f"Source: `{dictionary['generated_from']}`",
        "",
    ]
    for tname, tdef in dictionary["tables"].items():
        lines.append(f"## `{tname}`")
        lines.append("")
        lines.append(f"- **Grain**: {tdef.get('grain', '—')}")
        if tdef.get("primary_key"):
            lines.append(f"- **Primary key**: `{tdef['primary_key']}`")
        if tdef.get("composite_primary_key"):
            lines.append(f"- **Composite key**: `{tdef['composite_primary_key']}`")
        if tdef.get("foreign_keys"):
            lines.append("- **Foreign keys**:")
            for fk, target in tdef["foreign_keys"].items():
                lines.append(f"  - `{fk}` → `{target}`")
        if tdef.get("partitioning"):
            lines.append(f"- **Partitioning**: `{tdef['partitioning']}`")
        lines.append("")
        lines.append("| Column | Type | Notes |")
        lines.append("|---|---|---|")
        for col, spec in tdef.get("columns", {}).items():
            notes = []
            for k in ("values", "range", "pattern", "note", "target"):
                if k in spec:
                    notes.append(f"{k}: {spec[k]}")
            lines.append(
                f"| `{col}` | {spec.get('dtype', '?')} | {'; '.join(notes) or '—'} |"
            )
        lines.append("")

    lines.append("## Targets")
    lines.append("")
    for tname, tdef in dictionary.get("targets", {}).items():
        lines.append(f"### `{tname}`")
        lines.append(f"- Table: `{tdef.get('table')}`")
        lines.append(f"- Column: `{tdef.get('column')}`")
        lines.append(f"- Definition: {tdef.get('definition')}")
        lines.append("")

    Path("docs").mkdir(parents=True, exist_ok=True)
    Path("docs/DATA_DICTIONARY.md").write_text("\n".join(lines), encoding="utf-8")
    print("Wrote docs/DATA_DICTIONARY.md")


if __name__ == "__main__":
    raise SystemExit(main())