"""Fixed facts of the study: which place, which days, which files."""

from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "qattara_daily.csv"  # published with the code, so nobody has to sign in
PUBLISHED_SCORES = ROOT / "results" / "scores.json"  # the README's numbers come from here
README = ROOT / "README.md"
OUTPUTS = ROOT / "outputs"  # everything the commands write
CACHE = ROOT / "cache"  # downloaded years

# The weather is read at one point in the middle of the depression.
LATITUDE = 29.9888
LONGITUDE = 27.4997
FIRST_DAY = date(2018, 12, 25)
LAST_DAY = date(2024, 12, 15)

# The maps cover the whole depression: 28°35' to 30°25' north, 26°20' to 29°02' east.
WEST, SOUTH, EAST, NORTH = 26.333, 28.583, 29.033, 30.417

# A day counts as wet from 1 mm of rain, the usual limit in climate statistics.
WET_DAY_MM = 1.0
