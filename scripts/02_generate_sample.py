"""Generate a 10K student-term sample using the development profile."""

import subprocess
import sys


def main() -> int:
    cmd = [
        sys.executable, "-m", "fin_edutwin.cli", "generate",
        "-c", "configs/development.yaml",
        "-o", "data/generated_dev",
        "--overwrite",
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())