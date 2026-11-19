"""The library does not know the experiment: nothing under ``src/`` imports ``experiments`` or ``legacy``."""

from __future__ import annotations

import ast
from pathlib import Path

import src

FORBIDDEN = ("experiments", "legacy")


def imported_modules(path: Path) -> list[tuple[int, str]]:
    """``(line, module)`` of every import statement in a file, also the ones inside functions."""
    found = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            found += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.append((node.lineno, node.module))
    return found


def test_src_does_not_import_experiments_or_legacy():
    files = sorted(Path(src.__file__).parent.rglob("*.py"))
    assert len(files) >= 8  # the library is really scanned
    bad = [
        f"{f}:{line}: import {mod}"
        for f in files
        for line, mod in imported_modules(f)
        if mod.split(".")[0] in FORBIDDEN
    ]
    assert not bad, "src/ must not import experiments/ or legacy/:\n" + "\n".join(bad)


def test_the_scan_sees_a_forbidden_import(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("import os\n\ndef g():\n    from experiments.train import main\n    import legacy.project.x\n")
    assert [m for _, m in imported_modules(f)] == ["os", "experiments.train", "legacy.project.x"]
