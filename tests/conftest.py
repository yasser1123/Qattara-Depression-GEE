"""Invented weather shared by the tests. No network and no sign-in is needed anywhere."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from qattara import forecast, report, weather


def invent_weather(days: int, seed: int = 0, first: str = "2020-01-01") -> pd.DataFrame:
    """Weather with seasons and with days that resemble the day before."""
    rng = np.random.default_rng(seed)
    date = pd.date_range(first, periods=days)
    season = np.cos(2 * np.pi * (date.day_of_year.to_numpy() - 200) / 365.25)
    drift = np.zeros(days)
    for day in range(1, days):
        drift[day] = 0.7 * drift[day - 1] + rng.normal(0, 1.5)
    wet = rng.random(days) < 0.06
    table = pd.DataFrame(
        {
            "date": date,
            "temperature_c": 22 + 9 * season + drift,
            "soil_temperature_c": 25 + 11 * season + 0.8 * drift,
            "relative_humidity_pct": np.clip(45 - 8 * season + rng.normal(0, 8, days), 5, 100),
            "specific_humidity_g_kg": 8 + 3 * season + rng.normal(0, 1, days),
            "wind_speed_m_s": rng.uniform(1, 8, days),
            "wind_from_deg": rng.uniform(0, 359, days),
            "rain_mm": np.where(wet, rng.exponential(2.0, days), 0.0),
        }
    )
    return weather.tidy(table)


@pytest.fixture(scope="session")
def invented_weather() -> pd.DataFrame:
    """Three years."""
    return invent_weather(3 * 365)


SMALL_FORESTS = {"trees": 10, "starts": ("today", "usual_value"), "leaves": (20,)}


@dataclass(frozen=True)
class Study:
    """Everything `python -m qattara model` leaves behind, made from invented weather."""

    folder: Path  # scores.json, test_year.csv and models/
    data_file: Path
    weather: pd.DataFrame
    scores: dict
    test_year: pd.DataFrame


@pytest.fixture(scope="session")
def study(tmp_path_factory) -> Study:
    """The same days as the real data, so the first and the last winter are not complete.

    Tests read this folder. A test that writes into it must work on a copy.
    """
    folder = tmp_path_factory.mktemp("study")
    data_file = folder / "weather.csv"
    weather.write(invent_weather(2183, seed=7, first="2018-12-25"), data_file)
    table = weather.read(data_file)
    scores = forecast.save(forecast.run_all(table, **SMALL_FORESTS), table, data_file, folder)
    return Study(folder, data_file, table, scores, report.read_test_year(folder / "test_year.csv"))
