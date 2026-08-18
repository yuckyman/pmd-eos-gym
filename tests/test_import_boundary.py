"""Layer cut: emulator/environment must not import rl or agents.

    PYTHONPATH=src python3 -m tests.test_import_boundary
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src"
FORBIDDEN = {"rl", "agents"}
# CLI entrypoints may attach views/locks; packages under these dirs must not.
LAYERS = {
    "emulator": FORBIDDEN | {"environment"},
    "environment": FORBIDDEN,
    "agents": {"emulator"},
}


def _imported_roots(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_layer_imports() -> None:
    violations: list[str] = []
    for pkg, banned in LAYERS.items():
        for path in (ROOT / pkg).rglob("*.py"):
            got = _imported_roots(path)
            bad = sorted(got & banned)
            if bad:
                rel = path.relative_to(ROOT)
                violations.append(f"{rel}: {bad}")
    assert not violations, "import-boundary leaks:\n  " + "\n  ".join(violations)


if __name__ == "__main__":
    test_layer_imports()
    print("test_import_boundary: ok")
