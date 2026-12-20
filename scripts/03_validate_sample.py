"""Run full validation on the 10K sample."""

import subprocess
import sys


def main() -> int:
    cmd = [
        sys.executable, "-m", "fin_edutwin.cli", "validate",
        "-i", "data/generated_dev",
        "--full", "--strict",
    ]
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())