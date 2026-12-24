"""Download the weather from Google Earth Engine.

Three stages work at the same time, joined by queues:

    download (four threads)  ->  convert (one thread)  ->  save (one thread)

The period is cut into calendar years. Almost all of the time goes into waiting for the server, so
several years are asked for at once. Each year is converted and saved as soon as it arrives: if the
connection breaks, the next run asks only for the years that are still missing.
"""

from __future__ import annotations

import queue
import random
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Protocol

import pandas as pd

from . import weather
from .config import LATITUDE, LONGITUDE

DATASET = "ECMWF/ERA5_LAND/DAILY_AGGR"
BANDS = (
    "temperature_2m",
    "dewpoint_temperature_2m",
    "surface_pressure",
    "u_component_of_wind_10m",
    "v_component_of_wind_10m",
    "total_precipitation_sum",
    "soil_temperature_level_1",
)
SAMPLE_M = 1000  # size of the square read around the point, well inside one 11 km data cell

Period = tuple[date, date]


class Source(Protocol):
    """Where daily values come from: Earth Engine, or a pretend server for tests and timing."""

    def daily(self, first: date, last: date) -> pd.DataFrame: ...


class SignInError(RuntimeError):
    """Earth Engine did not accept the saved sign-in."""


class EarthEngine:
    """The real source. It signs in once, with the sign-in that `earthengine authenticate` saved."""

    def __init__(self, project: str | None):
        import ee

        self._ee = ee
        try:
            ee.Initialize(project=project)
        except Exception as error:
            raise SignInError(
                f"Earth Engine refused the saved sign-in: {error}\n"
                "Run `earthengine authenticate` once, then try again with --project YOUR-CLOUD-PROJECT."
            ) from error
        ee.data.setDeadline(120_000)  # milliseconds, so a lost connection cannot wait forever

    def daily(self, first: date, last: date) -> pd.DataFrame:
        rows = self.request(first, last).getInfo()
        return pd.DataFrame(rows[1:], columns=rows[0])

    def request(self, first: date, last: date):
        """One question to the server: all bands, every day of the period, at the study point."""
        ee = self._ee
        after_last = last + timedelta(days=1)  # filterDate leaves out its end
        return (
            ee.ImageCollection(DATASET)
            .filterDate(first.isoformat(), after_last.isoformat())
            .select(list(BANDS))
            .getRegion(ee.Geometry.Point([LONGITUDE, LATITUDE]), SAMPLE_M)
        )


def split_by_year(first: date, last: date) -> list[Period]:
    """Cut a period at every 1 January."""
    if first > last:
        raise weather.WeatherError(f"the period starts on {first} but ends on {last}")
    return [
        (max(first, date(year, 1, 1)), min(last, date(year, 12, 31)))
        for year in range(first.year, last.year + 1)
    ]


# Signs of trouble that may be gone a moment later. A wrong project or a missing permission is not.
_PASSING_WORDS = ("too many", "timed out", "timeout", "deadline", "unavailable")
_PASSING_STATUS = {408, 429, 500, 502, 503, 504}
_REFUSED_STATUS = {401, 403, 404}
# Only a number that is called a status counts. A project number can contain 500 as well.
_STATUS_IN_TEXT = re.compile(r"\b(?:HttpError|HTTP|status|code)[ :=]+(\d{3})\b", re.IGNORECASE)


def _status(error: BaseException | None) -> int | None:
    """The HTTP status behind an error, if there is one.

    `ee` raises an error that holds only the server's sentence. The number is in the error it was
    made from, which Python keeps in __cause__ or __context__.
    """
    while error is not None:
        if isinstance(status := getattr(error, "status_code", None), int):
            return status
        if found := _STATUS_IN_TEXT.search(str(error)):
            return int(found[1])
        error = error.__cause__ or error.__context__
    return None


def is_passing(error: Exception) -> bool:
    """True if it makes sense to ask again."""
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    status = _status(error)
    if status in _REFUSED_STATUS:
        return False
    return status in _PASSING_STATUS or any(word in str(error).lower() for word in _PASSING_WORDS)


def ask_again(
    question: Callable[[], pd.DataFrame],
    attempts: int = 5,
    first_wait: float = 1.0,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Ask, and after passing trouble ask again. The wait doubles each time."""
    for attempt in range(attempts):
        try:
            return question()
        except Exception as error:
            if attempt == attempts - 1 or not is_passing(error):
                raise
            # The random part keeps four waiting threads from asking again at the same moment.
            sleep(first_wait * 2**attempt * random.uniform(1, 1.5))
    raise ValueError("attempts must be at least 1")


def _cache_file(folder: Path, period: Period) -> Path:
    return folder / f"era5_land_{LATITUDE}_{LONGITUDE}_{period[0]}_{period[1]}.csv"


_END = object()  # put on a queue after the last piece of work


def download(
    source: Source,
    first: date,
    last: date,
    cache: Path,
    threads: int = 4,
    refresh: bool = False,
    say: Callable[[str], None] = lambda text: None,
    sleep: Callable[[float], None] = time.sleep,
) -> pd.DataFrame:
    """Return the weather of every day from `first` to `last`.

    Years already saved in `cache` are not asked for again, unless `refresh` is set.
    """
    periods = split_by_year(first, last)
    missing = [p for p in periods if refresh or not _cache_file(cache, p).exists()]
    raw: queue.Queue = queue.Queue()
    converted: queue.Queue = queue.Queue()
    problems: list[Exception] = []
    stop = threading.Event()

    def fail(error: Exception) -> None:
        problems.append(error)
        stop.set()  # years that are not started yet are skipped

    def fetch(period: Period) -> None:
        if stop.is_set():
            return
        try:
            say(f"{period[0].year}: asking Earth Engine")
            raw.put((period, ask_again(lambda: source.daily(*period), sleep=sleep)))
        except Exception as error:
            fail(error)

    def convert() -> None:
        while (item := raw.get()) is not _END:
            period, rows = item
            try:
                if rows.empty:
                    raise _incomplete(period, "no days")
                table = weather.from_era5_land(rows)
                _check_period(table, period)
                converted.put((period, table))
            except Exception as error:
                fail(error)
        converted.put(_END)

    def save() -> None:
        while (item := converted.get()) is not _END:
            period, table = item
            try:
                path = _cache_file(cache, period)
                unfinished = path.with_suffix(".part")
                weather.write(table, unfinished)
                unfinished.replace(path)  # a stopped run never leaves half a file under the real name
                say(f"{period[0].year}: {len(table)} days saved")
            except Exception as error:
                fail(error)

    if missing:
        later_stages = [threading.Thread(target=convert), threading.Thread(target=save)]
        for stage in later_stages:
            stage.start()
        try:
            with ThreadPoolExecutor(threads, thread_name_prefix="download") as pool:
                try:
                    list(pool.map(fetch, missing))
                except BaseException:  # such as Ctrl+C: do not start the years that still wait
                    stop.set()
                    raise
        finally:
            raw.put(_END)  # always sent, so the later stages always come to an end
            for stage in later_stages:
                stage.join()
    if problems:
        raise problems[0]
    return weather.tidy(pd.concat([weather.read(_cache_file(cache, p)) for p in periods]))


def _check_period(table: pd.DataFrame, period: Period) -> None:
    first, last = table["date"].iloc[0].date(), table["date"].iloc[-1].date()
    if (first, last) != period:
        raise _incomplete(period, f"{first} to {last}")


def _incomplete(period: Period, got: str) -> weather.WeatherError:
    return weather.WeatherError(
        f"asked for {period[0]} to {period[1]} but got {got}. "
        "ERA5-Land is published about a week late: choose an earlier last day."
    )
