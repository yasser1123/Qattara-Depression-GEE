"""What the README says is true. It starts to count when the README has the marked place for the scores."""

import json
import re

import pytest

from qattara import publish
from qattara.config import PUBLISHED_SCORES, README, ROOT

TEXT = README.read_text(encoding="utf-8")
pytestmark = pytest.mark.skipif(publish.START not in TEXT, reason="the README is not rewritten yet")


def test_the_numbers_are_the_published_scores():
    scores = json.loads(PUBLISHED_SCORES.read_text(encoding="utf-8"))
    shown = TEXT.split(publish.START)[1].split(publish.END)[0].strip()
    assert shown == publish.scores_as_markdown(scores)


def test_the_files_it_names_exist():
    """The README of 2025 named a requirements.txt and a notebook that were not there."""
    named = set(re.findall(r"[\w./-]*\w\.(?:py|txt|toml|md|js|ipynb)\b", TEXT))
    here = {
        path.relative_to(ROOT).as_posix()
        for folder in ("qattara", "tests", "scripts", "data")
        for path in (ROOT / folder).rglob("*")
    }
    here |= {path.name for path in ROOT.iterdir()} | {path.rpartition("/")[2] for path in here}
    assert sorted(named - here) == []
