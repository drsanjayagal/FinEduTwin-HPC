"""Verify environment: Python version, dependencies, CPU/RAM/disk, generation readiness."""

from __future__ import annotations

import importlib
import json
import shutil
import sys
from pathlib import Path

import psutil

REQUIRED = ["numpy", "polars", "pyarrow", "scipy", "sklearn",
            "psutil", "pydantic", "yaml", "tqdm", "click"]


def main() -> int:
    print(f"Python: {sys.version.split()[0]}  ({sys.executable})")
    print(f"Platform: {sys.platform}")
    print()

    missing = []
    for pkg in REQUIRED:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "?")
            print(f"  [OK] {pkg:<12} {ver}")
        except ImportError:
            print(f"  [MISSING] {pkg}")
            missing.append(pkg)

    if missing:
        print(f"\nMissing: {missing}. Install with: pip install -r requirements.txt")
        return 1

    mem = psutil.virtual_memory()
    disk = psutil.disk_usage(".")
    print()
    print(f"CPU cores:   {psutil.cpu_count(logical=False)} physical / "
          f"{psutil.cpu_count(logical=True)} logical")
    print(f"RAM total:   {mem.total / 1e9:.2f} GB")
    print(f"RAM avail:   {mem.available / 1e9:.2f} GB")
    print(f"Disk free:   {disk.free / 1e9:.2f} GB")
    print()

    # Batch-size guidance
    avail = mem.available / 1e9
    if avail < 4:
        rec = 25_000
    elif avail < 8:
        rec = 100_000
    else:
        rec = 250_000
    print(f"Recommended batch_student_size: {rec:,}")

    # 100M viability
    print()
    print("100M record viability:")
    print(f"  Disk needed: ~6 GB  → {'OK' if disk.free / 1e9 > 10 else 'TIGHT'}")
    print(f"  RAM needed:  ~1.2 GB at 25K batch → "
          f"{'OK' if avail > 2 else 'TIGHT'}")
    if avail < 3:
        print("  → Close other applications before starting 100M.")

    # Config check
    cfg_path = Path("configs/development.yaml")
    if not cfg_path.exists():
        print(f"\nWARNING: {cfg_path} not found — run from repo root.")
        return 1

    print("\nEnvironment check complete.")
    return 0


if __name__ == "__main__":
    sys.exit(main())