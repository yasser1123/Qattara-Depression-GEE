"""What the README says is true."""

import json
import re

from qattara import publish
from qattara.config import PUBLISHED_SCORES, README, ROOT

TEXT = README.read_text(encoding="utf-8")


def test_the_numbers_are_the_published_scores():
    scores = json.loads(PUBLISHED_SCORES.read_text(encoding="utf-8"))
    shown = TEXT.split(publish.START)[1].split(publish.END)[0].strip()
    assert shown == publish.scores_as_markdown(scores)


def test_the_short_answer_above_the_table_fits_the_scores():
    """The one sentence written by hand. If a new run changes the result, it has to be rewritten."""
    assert "One day ahead, a little. A week ahead, or for rain, no." in TEXT
    results = json.loads(PUBLISHED_SCORES.read_text(encoding="utf-8"))["forecasts"]
    better_than_all = {
        name: all(gain["clearly_better"] for gain in result["forest_against"].values())
        for name, result in results.items()
    }
    assert better_than_all == {"temperature_1_day": True, "temperature_7_days": False, "rain_1_day": False}
    assert "only two days with 1 mm or more" in TEXT
    assert results["rain_1_day"]["scores"]["forest"]["wet_days"] == 2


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
