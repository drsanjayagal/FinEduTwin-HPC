"""Generate a 1M student-term dataset using the validation profile."""

import subprocess
import sys


def main() -> int:
    cmd = [
        sys.executable, "-m", "fin_edutwin.cli", "generate",
        "-c", "configs/validation.yaml",
        "-o", "data/generated_1m",
        "--overwrite",
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())