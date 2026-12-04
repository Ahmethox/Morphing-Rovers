"""Every experiment script compiles and uses the shared set-up (scripts/_paths.py)."""

import py_compile
from pathlib import Path

import pytest

SCRIPTS = sorted(p for p in (Path(__file__).resolve().parent.parent / "scripts").glob("*.py")
                 if p.name != "_paths.py")


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_script_compiles_and_uses_shared_setup(script):
    py_compile.compile(str(script), doraise=True)
    text = script.read_text(encoding="utf-8")
    assert "import _paths" in text
    assert text.lstrip().startswith('"""'), "every script starts with a docstring that explains it"
