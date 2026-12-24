"""Units, conversions and checks of the daily weather table."""

import numpy as np
import pandas as pd
import pytest

from qattara import weather
from qattara.config import DATA_FILE


def raw_days(days=3, **changes):
    """Invented ERA5-Land values, in the units Earth Engine returns."""
    time = pd.date_range("2024-01-01", periods=days).astype("datetime64[ms]").astype("int64")
    raw = {
        "time": time,
        "temperature_2m": 293.15,
        "dewpoint_temperature_2m": 283.15,
        "surface_pressure": 101325.0,
        "u_component_of_wind_10m": 0.0,
        "v_component_of_wind_10m": -5.0,
        "total_precipitation_sum": 0.004,
        "soil_temperature_level_1": 295.15,
    }
    return pd.DataFrame(raw | changes)


def test_units_of_every_column():
    day = weather.from_era5_land(raw_days()).iloc[0]
    assert day["date"] == pd.Timestamp("2024-01-01")
    assert day["temperature_c"] == 20
    assert day["soil_temperature_c"] == 22
    assert day["relative_humidity_pct"] == pytest.approx(52.5, abs=0.1)
    assert day["specific_humidity_g_kg"] == pytest.approx(7.57, abs=0.01)
    assert day["wind_speed_m_s"] == 5
    assert day["wind_from_deg"] == 0  # the air moves south, so the wind comes from the north
    assert day["rain_mm"] == 4


@pytest.mark.parametrize(
    ("eastward", "northward", "comes_from"),
    [(0, -5, 0), (-3, 0, 90), (0, 5, 180), (4, 0, 270), (-1, -1, 45), (2, -2, 315)],
)
def test_wind_direction_is_where_the_wind_comes_from(eastward, northward, comes_from):
    assert weather.wind_from_deg(eastward, northward) == pytest.approx(comes_from)
    speed = np.hypot(eastward, northward)
    assert weather.wind_parts(speed, comes_from) == pytest.approx((eastward, northward))


def test_average_wind_direction_goes_round_the_circle():
    middle = weather.mean_wind_from_deg([5, 5], [350, 20])
    assert middle == pytest.approx(5)


def test_average_wind_direction_gives_more_weight_to_strong_wind():
    assert weather.mean_wind_from_deg([9, 1], [90, 180]) == pytest.approx(96.3, abs=0.1)


def test_humidity_stays_between_0_and_100():
    # A dew point a little above the air temperature happens in averaged data.
    assert weather.relative_humidity_pct(290.0, 290.1) == 100
    assert weather.relative_humidity_pct(303.15, 283.15) == pytest.approx(28.9, abs=0.1)


def test_tiny_negative_rain_becomes_zero_and_real_negative_rain_is_refused():
    table = weather.from_era5_land(raw_days(total_precipitation_sum=-2.4e-08))
    assert (table["rain_mm"] == 0).all()
    with pytest.raises(weather.WeatherError, match=r"rain_mm on 2024-01-01 is -1\.0"):
        weather.from_era5_land(raw_days(total_precipitation_sum=-0.001))


def test_direction_just_below_360_is_written_as_0():
    table = weather.from_era5_land(
        raw_days(u_component_of_wind_10m=0.001, v_component_of_wind_10m=-5.0)
    )
    assert (table["wind_from_deg"] == 0).all()


def test_missing_and_repeated_days_are_refused():
    raw = raw_days(5)
    with pytest.raises(weather.WeatherError, match="days after 2024-01-02 are missing"):
        weather.from_era5_land(raw.drop(index=2))
    with pytest.raises(weather.WeatherError, match="2024-01-05 appears more than once"):
        weather.from_era5_land(pd.concat([raw, raw.tail(1)]))


def test_missing_values_are_refused():
    raw = raw_days(3).astype({"temperature_2m": object})
    raw.loc[1, "temperature_2m"] = None
    with pytest.raises(weather.WeatherError, match="temperature_c on 2024-01-02 is nan"):
        weather.from_era5_land(raw)


def test_missing_columns_are_named():
    with pytest.raises(weather.WeatherError, match="rain_mm"):
        weather.check(weather.from_era5_land(raw_days()).drop(columns="rain_mm"))


def test_old_workbook_is_converted(tmp_path):
    old = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-03-12", "2020-03-13"]),
            "temperature": [15.0, 14.0],
            "wind_speed": [9.0, 8.0],
            "wind_direction": [-10.0, 90.0],  # where the wind goes
            "total_precipitation": [0.0418, -1e-9],  # metres
            "relative_humidity": [0.8, 0.7],  # 0 to 1
            "specific_humidity": [8.0, 7.0],
            "soil_temperature": [17.0, 16.0],
            "month": [3, 3],
        }
    )
    path = tmp_path / "old.xlsx"
    old.to_excel(path, sheet_name="Real Weather Data", index=False)
    table = weather.from_old_workbook(path)
    assert list(table["rain_mm"]) == [41.8, 0]
    assert list(table["relative_humidity_pct"]) == [80, 70]
    assert list(table["wind_from_deg"]) == [170, 270]


def test_saving_twice_gives_the_same_bytes(tmp_path):
    table = weather.from_era5_land(raw_days())
    weather.write(table, tmp_path / "a.csv")
    weather.write(weather.read(tmp_path / "a.csv"), tmp_path / "b.csv")
    assert (tmp_path / "a.csv").read_bytes() == (tmp_path / "b.csv").read_bytes()


def test_labels_carry_the_right_units():
    assert weather.label("relative_humidity_pct") == "Relative humidity (%)"
    assert weather.label("rain_mm") == "Rain (mm)"


def test_the_published_data_file():
    table = weather.read(DATA_FILE)
    assert len(table) == 2183
    assert table["date"].iloc[0] == pd.Timestamp("2018-12-25")
    assert table["date"].iloc[-1] == pd.Timestamp("2024-12-15")
    # A check of dates and units against a known event: a storm flooded much of Egypt on 12 March 2020.
    wettest = table.loc[table["rain_mm"].idxmax()]
    assert wettest["date"] == pd.Timestamp("2020-03-12")
    assert 40 < wettest["rain_mm"] < 45
    # The usual wind over the Western Desert comes from the north.
    usual = weather.mean_wind_from_deg(table["wind_speed_m_s"], table["wind_from_deg"])
    assert usual < 45 or usual > 315


def test_the_published_file_is_already_tidy():
    raw = pd.read_csv(DATA_FILE, parse_dates=["date"])
    pd.testing.assert_frame_equal(weather.tidy(raw), raw)
