"""The daily weather table: units, conversions and checks.

Every part of the project reads the same table. Its units are written once, in COLUMNS, and
every label in the report comes from there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# column in the table -> (name shown to people, unit, digits kept in the CSV file)
COLUMNS = {
    "temperature_c": ("Air temperature", "°C", 3),
    "soil_temperature_c": ("Soil temperature (0-7 cm)", "°C", 3),
    "relative_humidity_pct": ("Relative humidity", "%", 2),
    "specific_humidity_g_kg": ("Specific humidity", "g/kg", 3),
    "wind_speed_m_s": ("Wind speed", "m/s", 3),
    "wind_from_deg": ("Wind comes from", "° from north", 1),
    "rain_mm": ("Rain", "mm", 4),
}

# Values outside these limits mean broken input, not unusual weather.
LIMITS = {
    "temperature_c": (-20, 60),
    "soil_temperature_c": (-20, 80),
    "relative_humidity_pct": (0, 100),
    "specific_humidity_g_kg": (0, 40),
    "wind_speed_m_s": (0, 60),
    "wind_from_deg": (0, 360),
    "rain_mm": (0, 500),
}

KELVIN = 273.15


class WeatherError(ValueError):
    """The weather table cannot be used. The message says why."""


def label(column: str) -> str:
    """Name and unit for a heading, such as 'Rain (mm)'."""
    name, unit, _ = COLUMNS[column]
    return f"{name} ({unit})"


def _vapour_pressure_hpa(temperature_k):
    """Saturation vapour pressure over water (Bolton, 1980)."""
    celsius = np.asarray(temperature_k, dtype=float) - KELVIN
    return 6.112 * np.exp(17.67 * celsius / (celsius + 243.5))


def relative_humidity_pct(temperature_k, dewpoint_k):
    """Relative humidity from 0 to 100, from air temperature and dew point in kelvin."""
    share = _vapour_pressure_hpa(dewpoint_k) / _vapour_pressure_hpa(temperature_k)
    return np.clip(100 * share, 0, 100)


def specific_humidity_g_kg(dewpoint_k, pressure_pa):
    """Grams of water vapour in a kilogram of air, from dew point in kelvin and pressure in Pa."""
    vapour = _vapour_pressure_hpa(dewpoint_k)
    pressure = np.asarray(pressure_pa, dtype=float) / 100
    return 1000 * 0.622 * vapour / (pressure - 0.378 * vapour)


def wind_from_deg(eastward, northward):
    """Direction the wind comes from: 0 is north, 90 is east.

    ERA5-Land gives the two parts of the movement of the air, which points where the wind goes.
    Weather reports name the opposite side, so both signs are turned.
    """
    return np.degrees(np.arctan2(-np.asarray(eastward, float), -np.asarray(northward, float))) % 360


def wind_parts(speed, from_deg):
    """Eastward and northward movement of the air. The opposite of `wind_from_deg`."""
    angle = np.radians(from_deg)
    return -speed * np.sin(angle), -speed * np.cos(angle)


def mean_wind_from_deg(speed, from_deg) -> float:
    """Average wind direction, weighted by speed.

    Angles cannot be averaged as plain numbers: the middle of 350° and 10° is 0°, not 180°.
    """
    east, north = wind_parts(np.asarray(speed, float), np.asarray(from_deg, float))
    return float(wind_from_deg(np.mean(east), np.mean(north)))


def from_era5_land(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn ERA5-Land daily values (kelvin, pascal, metres) into the project's table.

    `raw` has a `time` column in milliseconds since 1970 (UTC), as Earth Engine returns it.
    """
    temperature, dewpoint = raw["temperature_2m"], raw["dewpoint_temperature_2m"]
    east, north = raw["u_component_of_wind_10m"], raw["v_component_of_wind_10m"]
    table = pd.DataFrame(
        {
            "date": pd.to_datetime(raw["time"].astype("int64"), unit="ms").dt.normalize(),
            "temperature_c": temperature - KELVIN,
            "soil_temperature_c": raw["soil_temperature_level_1"] - KELVIN,
            "relative_humidity_pct": relative_humidity_pct(temperature, dewpoint),
            "specific_humidity_g_kg": specific_humidity_g_kg(dewpoint, raw["surface_pressure"]),
            "wind_speed_m_s": np.hypot(east.astype(float), north.astype(float)),
            "wind_from_deg": wind_from_deg(east, north),
            "rain_mm": raw["total_precipitation_sum"] * 1000,
        }
    )
    return tidy(table)


def from_old_workbook(path: Path) -> pd.DataFrame:
    """Turn the workbook written by the 2024 scripts into the project's table.

    That workbook keeps rain in metres, humidity from 0 to 1, and the direction the wind goes to.
    """
    old = pd.read_excel(path, sheet_name="Real Weather Data")
    table = pd.DataFrame(
        {
            "date": pd.to_datetime(old["date"]).dt.normalize(),
            "temperature_c": old["temperature"],
            "soil_temperature_c": old["soil_temperature"],
            "relative_humidity_pct": old["relative_humidity"] * 100,
            "specific_humidity_g_kg": old["specific_humidity"],
            "wind_speed_m_s": old["wind_speed"],
            "wind_from_deg": (old["wind_direction"] + 180) % 360,
            "rain_mm": old["total_precipitation"] * 1000,
        }
    )
    return tidy(table)


def tidy(table: pd.DataFrame) -> pd.DataFrame:
    """Sort by date, round, and set the tiny negative rain values of ERA5-Land to zero."""
    table = table[["date", *COLUMNS]].sort_values("date").reset_index(drop=True)
    # ERA5-Land is stored in a packed format that turns some dry days into about -0.00002 mm.
    noise = table["rain_mm"].between(-0.01, 0, inclusive="left")
    table.loc[noise, "rain_mm"] = 0.0
    for column, (_, _, digits) in COLUMNS.items():
        table[column] = table[column].astype(float).round(digits)
    table["wind_from_deg"] %= 360  # 359.97 rounds up to 360, which is written as 0
    check(table)
    return table


def check(table: pd.DataFrame) -> None:
    """Raise WeatherError unless the table has every day once, with believable values."""
    missing = [column for column in ("date", *COLUMNS) if column not in table]
    if missing:
        raise WeatherError(f"missing columns: {', '.join(missing)}")
    if table.empty:
        raise WeatherError("the table is empty")
    dates = table["date"]
    if dates.duplicated().any():
        raise WeatherError(f"{dates[dates.duplicated()].iloc[0]:%Y-%m-%d} appears more than once")
    holes = dates.diff().dropna() != pd.Timedelta(days=1)
    if holes.any():
        after = dates[holes[holes].index[0] - 1]
        raise WeatherError(f"the days after {after:%Y-%m-%d} are missing or out of order")
    for column, (low, high) in LIMITS.items():
        values = table[column]
        bad = values.isna() | (values < low) | (values > high)
        if bad.any():
            first = bad[bad].index[0]
            raise WeatherError(
                f"{column} on {dates[first]:%Y-%m-%d} is {values[first]}, outside {low} to {high}"
            )


def read(path: Path) -> pd.DataFrame:
    """Read and check a weather table saved by `write`."""
    table = pd.read_csv(path, parse_dates=["date"])
    check(table)
    return table


def write(table: pd.DataFrame, path: Path) -> None:
    """Save the table. The same table always gives the same bytes."""
    check(table)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = table[["date", *COLUMNS]].to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\n")
    path.write_text(text, encoding="utf-8", newline="\n")
