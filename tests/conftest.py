"""Invented weather shared by the tests. No network and no sign-in is needed anywhere."""

import numpy as np
import pandas as pd
import pytest

from qattara import weather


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
