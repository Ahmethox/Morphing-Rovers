"""Shared set-up for the experiment scripts: `import _paths` at the top of a script

    * puts src/ (our modules) and the repository root (vsi/, official/, esa_problem) on the import path,
    * makes the repository root the working directory, so results/ and docs/ resolve the same way
      no matter where the script is started from.

Child processes of the Evaluator re-import the script, so they get the same set-up.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(ROOT)
