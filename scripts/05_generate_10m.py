"""Generate a 10M student-term dataset using the medium profile."""

import subprocess
import sys


def main() -> int:
    cmd = [
        sys.executable, "-m", "fin_edutwin.cli", "generate",
        "-c", "configs/medium_10m.yaml",
        "-o", "data/generated_10m",
        "--overwrite",
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())