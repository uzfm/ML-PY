from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main() -> int:
    root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
    project_dir = root / "my_project"
    app_py = project_dir / "app.py"
    if not app_py.exists():
        raise FileNotFoundError(f"Server app not found: {app_py}")

    os.chdir(str(project_dir))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))

    sys.argv = [str(app_py)]
    runpy.run_path(str(app_py), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
