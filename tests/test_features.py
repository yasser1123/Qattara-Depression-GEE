"""The inputs of the forecast come from the past only."""

import numpy as np
import pandas as pd
import pytest

from qattara.features import make_inputs, make_target
from qattara.weather import COLUMNS


@pytest.mark.parametrize("days_ahead", [1, 7])
def test_nothing_after_today_changes_the_inputs_of_today(invented_weather, days_ahead):
    """Replace every value after one day with nonsense. That day and all before it must not notice."""
    today = 200
    future_replaced = invented_weather.copy()
    future_replaced.loc[today + 1 :, list(COLUMNS)] = 12345.0
    before = make_inputs(invented_weather, days_ahead).iloc[: today + 1]
    after = make_inputs(future_replaced, days_ahead).iloc[: today + 1]
    pd.testing.assert_frame_equal(before, after)


def test_today_itself_does_change_the_inputs(invented_weather):
    """The test above would also pass if the inputs never changed at all."""
    today = 200
    changed = invented_weather.copy()
    changed.loc[today, list(COLUMNS)] += 1.0
    before, after = make_inputs(invented_weather, 1), make_inputs(changed, 1)
    moved = [name for name in before if before[name].iloc[today] != after[name].iloc[today]]
    from_the_calendar = {"season_sin", "season_cos"}
    from_earlier_days = {f"temperature_{n}_days_ago" for n in (1, 2, 3, 6)}
    assert set(before) - set(moved) == from_the_calendar | from_earlier_days


@pytest.mark.parametrize("days_ahead", [1, 7])
def test_the_target_is_the_value_that_many_days_later(invented_weather, days_ahead):
    target = make_target(invented_weather, "temperature_c", days_ahead)
    assert target.iloc[100] == invented_weather["temperature_c"].iloc[100 + days_ahead]
    assert target.iloc[-days_ahead:].isna().all()
    assert target.iloc[:-days_ahead].notna().all()


def test_only_the_first_29_days_have_gaps(invented_weather):
    inputs = make_inputs(invented_weather, 1)
    assert inputs.iloc[:29].isna().any(axis=1).all()
    assert inputs.iloc[29:].notna().all(axis=None)


def test_the_season_belongs_to_the_forecast_day(invented_weather):
    """On 25 December, seven days ahead is 1 January, the start of the circle."""
    inputs = make_inputs(invented_weather, 7)
    angle = np.arctan2(inputs["season_sin"], inputs["season_cos"])
    day = angle.loc["2021-12-25"] / (2 * np.pi) * 365.25
    assert day == pytest.approx(1)
