"""Resume an interrupted generation from a config file.

Usage: python scripts/07_resume_generation.py [config] [output]
Defaults: configs/full_scale_100m.yaml, data/generated_100m.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    cfg = sys.argv[1] if len(sys.argv) > 1 else "configs/full_scale_100m.yaml"
    out = sys.argv[2] if len(sys.argv) > 2 else "data/generated_100m"

    if not Path(cfg).exists():
        print(f"ERROR: {cfg} not found.")
        return 1
    if not Path(out).exists():
        print(f"ERROR: {out} not found. Use 02_generate_sample.py to start fresh.")
        return 1

    cmd = [
        sys.executable, "-m", "fin_edutwin.cli", "resume",
        "-c", cfg, "-o", out,
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())