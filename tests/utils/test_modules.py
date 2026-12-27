import importlib
import os
import sys
import tempfile
import unittest

from utils.modules import find_subclasses_in_package


class TestModulesUtils(unittest.TestCase):
    def _make_temp_package(self, files: dict[str, str], pkg_name: str):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)

        sys.path.insert(0, tmpdir.name)
        self.addCleanup(lambda: sys.path.remove(tmpdir.name) if tmpdir.name in sys.path else None)

        def cleanup_modules():
            for name in list(sys.modules):
                if name == pkg_name or name.startswith(f"{pkg_name}.") or name == "external_mod":
                    sys.modules.pop(name, None)

        self.addCleanup(cleanup_modules)

        for rel_path, content in files.items():
            full_path = os.path.join(tmpdir.name, rel_path)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)

        importlib.invalidate_caches()
        return importlib.import_module(pkg_name)

    def test_find_subclasses_deduplicates_reexported_and_excludes_external(self):
        pkg = self._make_temp_package(
            {
                "external_mod.py": (
                    "class Base:\n"
                    "    pass\n"
                    "class ExternalSub(Base):\n"
                    "    pass\n"
                ),
                "sample_pkg/__init__.py": "",
                "sample_pkg/mod_a.py": (
                    "from external_mod import Base\n"
                    "class SubA(Base):\n"
                    "    pass\n"
                ),
                "sample_pkg/mod_b.py": (
                    "from sample_pkg.mod_a import SubA\n"
                    "from external_mod import ExternalSub\n"
                ),
            },
            "sample_pkg",
        )
        external_mod = importlib.import_module("external_mod")
        subclasses = find_subclasses_in_package(pkg, external_mod.Base)
        self.assertEqual([c.__name__ for c in subclasses], ["SubA"])

    def test_find_subclasses_includes_package_init(self):
        pkg = self._make_temp_package(
            {
                "init_pkg/__init__.py": (
                    "class Base:\n"
                    "    pass\n"
                    "class InitSub(Base):\n"
                    "    pass\n"
                ),
            },
            "init_pkg",
        )
        subclasses = find_subclasses_in_package(pkg, pkg.Base)
        self.assertEqual([c.__name__ for c in subclasses], ["InitSub"])

    def test_find_subclasses_handles_broken_subpackage_gracefully(self):
        pkg = self._make_temp_package(
            {
                "broken_pkg/__init__.py": (
                    "class Base:\n"
                    "    pass\n"
                ),
                "broken_pkg/broken_sub/__init__.py": (
                    "raise RuntimeError('broken subpackage')\n"
                ),
                "broken_pkg/good_mod.py": (
                    "from broken_pkg import Base\n"
                    "class GoodSub(Base):\n"
                    "    pass\n"
                ),
            },
            "broken_pkg",
        )
        subclasses = find_subclasses_in_package(pkg, pkg.Base)
        self.assertEqual([c.__name__ for c in subclasses], ["GoodSub"])


if __name__ == "__main__":
    unittest.main()
