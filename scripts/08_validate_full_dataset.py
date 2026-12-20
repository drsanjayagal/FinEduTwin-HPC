"""Run full validation on a dataset — prompts for the input path."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "data/generated_100m"
    if not Path(out).exists():
        print(f"ERROR: {out} not found.")
        return 1

    cmd = [
        sys.executable, "-m", "fin_edutwin.cli", "validate",
        "-i", out, "--full", "--strict",
        "--sample-size", "100000",
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())