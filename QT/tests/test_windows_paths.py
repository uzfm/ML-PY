import os
import unittest
from pathlib import Path
from unittest.mock import patch

from QT import installer


class WindowsPathsTests(unittest.TestCase):
    def test_resolve_windows_paths_from_environment(self) -> None:
        with patch.dict(os.environ, {
            "APPDATA": r"C:\Users\Test\AppData\Roaming",
            "LOCALAPPDATA": r"C:\Users\Test\AppData\Local",
            "USERPROFILE": r"C:\Users\Test",
        }, clear=False):
            paths = installer.resolve_windows_paths()

        self.assertEqual(paths["desktop_dir"], Path(r"C:\Users\Test\Desktop"))
        self.assertEqual(paths["start_menu_dir"], Path(r"C:\Users\Test\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\ML MicrOptik"))
        self.assertEqual(paths["install_dir"], Path(r"C:\Users\Test\AppData\Local\Programs\ML MicrOptik"))


if __name__ == "__main__":
    unittest.main()
