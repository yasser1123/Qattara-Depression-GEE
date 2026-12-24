"""Time three ways of downloading the study period, from a pretend server.

    python scripts/time_fetch.py

The pretend server answers every question after half a second. The real one answers faster or slower
and limits how much it does at once, so this shows what the order of the work changes, not how long
a real download takes.
"""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qattara.config import FIRST_DAY, LAST_DAY
from qattara.fetch import download, split_by_year

SECONDS = 0.5  # per question
OLD_QUESTIONS = 12  # the 2025 script asked once per variable, each time for the whole period


class PretendServer:
    """Answers with invented weather, `SECONDS` after each question."""

    def __init__(self):
        self.questions = 0
        self._counting = threading.Lock()

    def daily(self, first: date, last: date) -> pd.DataFrame:
        with self._counting:
            self.questions += 1
        time.sleep(SECONDS)
        days = pd.date_range(first, last)
        return pd.DataFrame(
            {
                "time": days.astype("datetime64[ms]").astype("int64"),
                "temperature_2m": 293.15,
                "dewpoint_temperature_2m": 283.15,
                "surface_pressure": 101325.0,
                "u_component_of_wind_10m": 1.0,
                "v_component_of_wind_10m": -3.0,
                "total_precipitation_sum": 0.0,
                "soil_temperature_level_1": 295.15,
            }
        )


def old_way(server: PretendServer) -> None:
    for _ in range(OLD_QUESTIONS):
        server.daily(FIRST_DAY, LAST_DAY)


def new_way(server: PretendServer, threads: int) -> None:
    with tempfile.TemporaryDirectory() as cache:
        download(server, FIRST_DAY, LAST_DAY, Path(cache), threads=threads)


def main() -> None:
    years = len(split_by_year(FIRST_DAY, LAST_DAY))
    print(f"PRETEND SERVER: every question takes {SECONDS} s. No real download is timed here.")
    print(f"Period: {FIRST_DAY} to {LAST_DAY}, in {years} calendar years\n")
    print(f"{'Way':<44}{'Questions':>10}{'Seconds':>9}")
    for name, way in (
        ("Old: one question per variable, in a row", old_way),
        ("New: one question per year, in a row", lambda server: new_way(server, threads=1)),
        ("New: one question per year, four at once", lambda server: new_way(server, threads=4)),
    ):
        server, start = PretendServer(), time.perf_counter()
        way(server)
        print(f"{name:<44}{server.questions:>10}{time.perf_counter() - start:>9.1f}")


if __name__ == "__main__":
    main()
