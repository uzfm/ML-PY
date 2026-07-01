from __future__ import annotations

import subprocess
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
BAT = ROOT / "START_ML_TRAINER.bat"


def main() -> int:
    if not BAT.exists():
        print(f"Missing launcher: {BAT}")
        return 1
    print(f"Launching: {BAT}")
    result = subprocess.run(
        ["cmd.exe", "/c", str(BAT)],
        cwd=str(ROOT),
    )
    print(f"Launcher exited with code {result.returncode}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
