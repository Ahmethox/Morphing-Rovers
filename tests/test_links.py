"""Every relative link and image in the documentation points to a file that exists, and every #anchor of the
README's table of contents matches a heading (GitHub's rule: lower case, punctuation removed, spaces -> '-')."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md"] + sorted((ROOT / "docs").glob("*.md"))
LINK = re.compile(r"\]\(([^)\s]+)\)")
GENERATED = ("results/",)               # written by the scripts, never committed (results/ is ignored)


def anchor(heading):
    """GitHub's anchor for a markdown heading."""
    text = heading.strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_relative_links_exist(doc):
    missing = []
    for target in LINK.findall(doc.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:", "#")) or target.startswith(GENERATED):
            continue
        path = (doc.parent / target.split("#")[0]).resolve()
        if not path.exists():
            missing.append(target)
    assert not missing, f"{doc.name}: broken links {missing}"


def test_readme_anchors_match_headings():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    headings = {anchor(h) for h in re.findall(r"^#+ (.+)$", text, flags=re.M)}
    wanted = [t[1:] for t in LINK.findall(text) if t.startswith("#")]
    assert wanted, "the README has a table of contents"
    assert not [a for a in wanted if a not in headings], "anchors without a heading"
