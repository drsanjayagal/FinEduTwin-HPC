"""Generate the 100M student-term dataset.

Explicit confirmation is REQUIRED. This is intentional — see README and
docs/RELEASE_CHECKLIST.md. The 100M run takes 4-6 hours and writes ~6 GB.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import psutil


def main() -> int:
    cfg = Path("configs/full_scale_100m.yaml")
    if not cfg.exists():
        print(f"ERROR: {cfg} not found — run from repo root.")
        return 1

    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(".")
    print("=" * 70)
    print("  FINEDUTWIN-HPC — 100 MILLION STUDENT-TERM GENERATION")
    print("=" * 70)
    print()
    print(f"  RAM available:  {mem.available / 1e9:.2f} GB")
    print(f"  Disk free:      {disk.free / 1e9:.2f} GB")
    print()
    print("  Estimated:")
    print("    Actual records:  ~128,000,000 (with overshoot)")
    print("    Disk output:     ~6 GB")
    print("    Runtime:         4-6 hours at 25K batch")
    print()
    print("  Checkpoints every batch. Resume via:")
    print("    python -m fin_edutwin.cli resume "
          "-c configs/full_scale_100m.yaml -o data/generated_100m")
    print()

    if mem.available / 1e9 < 3:
        print("  WARNING: <3 GB free RAM. Consider closing applications or")
        print("  reducing batch_student_size to 100,000 in the config.")
        print()

    answer = input("Type 'YES' (uppercase) to proceed, anything else to abort: ")
    if answer.strip() != "YES":
        print("Aborted. Nothing was written.")
        return 0

    cmd = [
        sys.executable, "-m", "fin_edutwin.cli", "generate",
        "-c", "configs/full_scale_100m.yaml",
        "-o", "data/generated_100m",
        "--overwrite",
    ]
    print("\nRunning:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())