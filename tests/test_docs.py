"""Every module of ours and every public top-level function / class / method has a docstring
(the course asks for code the student can explain line by line)."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
OURS = [p for p in sorted(SRC.glob("*.py")) if p.name not in ("run.py", "esa_problem.py")]   # VSI files


@pytest.mark.parametrize("path", OURS, ids=lambda p: p.name)
def test_public_definitions_have_docstrings(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree), "module docstring"
    missing = []
    for node in tree.body:
        defs = [node] + (node.body if isinstance(node, ast.ClassDef) and not node.name.startswith("_") else [])
        for d in defs:
            if isinstance(d, (ast.FunctionDef, ast.ClassDef)) and not d.name.startswith("_") \
                    and not ast.get_docstring(d):
                missing.append(d.name)
    assert not missing, f"no docstring: {missing}"
