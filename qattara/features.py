"""Inputs for the forecast, made from the past only.

A row stands for one day, called "today". Its inputs come from today and the days before it. The
only thing taken from the future is the calendar: the date of the forecast day is known in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .weather import wind_parts


def make_inputs(weather: pd.DataFrame, days_ahead: int) -> pd.DataFrame:
    """Inputs for a forecast `days_ahead` days after each day in the table, indexed by today.

    The first 29 days have gaps, because a 30-day average needs 30 days.
    """
    days = weather.set_index("date")
    air, soil, rain = days["temperature_c"], days["soil_temperature_c"], days["rain_mm"]
    humidity, vapour = days["relative_humidity_pct"], days["specific_humidity_g_kg"]
    speed = days["wind_speed_m_s"]
    # An angle jumps from 359 to 0 at north, so the model gets the two parts of the wind instead.
    east, north = wind_parts(speed, days["wind_from_deg"])

    inputs = {"temperature": air}
    for back in (1, 2, 3, 6):
        inputs[f"temperature_{back}_days_ago"] = air.shift(back)
    for window in (3, 7, 14, 30):
        inputs[f"temperature_mean_{window}_days"] = air.rolling(window).mean()
    inputs["temperature_spread_7_days"] = air.rolling(7).std()
    inputs["soil_temperature"] = soil
    inputs["soil_temperature_mean_7_days"] = soil.rolling(7).mean()

    inputs["relative_humidity"] = humidity
    inputs["relative_humidity_change"] = humidity.diff()
    inputs["relative_humidity_mean_7_days"] = humidity.rolling(7).mean()
    inputs["specific_humidity"] = vapour
    inputs["specific_humidity_change"] = vapour.diff()

    inputs["wind_speed"] = speed
    inputs["wind_eastward"], inputs["wind_northward"] = east, north
    inputs["wind_northward_change"] = north.diff()
    inputs["wind_northward_mean_3_days"] = north.rolling(3).mean()

    inputs["rain"] = rain
    inputs["rain_sum_7_days"] = rain.rolling(7).sum()
    inputs["rain_sum_30_days"] = rain.rolling(30).sum()

    # Position of the forecast day in the year, as a point on a circle: 31 December is next to 1 January.
    angle = 2 * np.pi * (days.index + pd.Timedelta(days=days_ahead)).day_of_year / 365.25
    inputs["season_sin"], inputs["season_cos"] = np.sin(angle), np.cos(angle)
    return pd.DataFrame(inputs, index=days.index)


def make_target(weather: pd.DataFrame, column: str, days_ahead: int) -> pd.Series:
    """The true value `days_ahead` days after each day. Empty where that day is not in the table."""
    return weather.set_index("date")[column].shift(-days_ahead).rename("target")
