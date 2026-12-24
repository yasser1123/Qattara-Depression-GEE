"""The score is honest: no look at the future, fair simple guesses, right arithmetic."""

import numpy as np
import pandas as pd
import pytest
from conftest import invent_weather

from qattara import forecast
from qattara.forecast import Target
from qattara.weather import COLUMNS

TOMORROW = Target("t1", "Temperature tomorrow", "temperature_c", 1)
NEXT_WEEK = Target("t7", "Temperature in a week", "temperature_c", 7)
RAIN = Target("r1", "Rain tomorrow", "rain_mm", 1)
FAST = {"trees": 20, "starts": ("today", "usual_value"), "leaves": (5, 40)}


@pytest.fixture(scope="module")
def six_years():
    """The first tuning year needs a full year before it, so the study needs at least five years."""
    return invent_weather(6 * 365)


@pytest.fixture(scope="module")
def outcomes(six_years):
    return {t.name: forecast.run(six_years, t, **FAST) for t in (TOMORROW, NEXT_WEEK, RAIN)}


# --- the last 12 months stay unseen ---


@pytest.mark.parametrize("target", [TOMORROW, NEXT_WEEK])
def test_the_test_year_cannot_change_the_model(six_years, outcomes, target):
    """Replace everything after the day of the first forecast with nonsense.

    The chosen settings and the forecast for the first test day must stay the same. A model that
    looks at the test year anywhere, even only to choose its settings, fails here.
    """
    first_day = forecast.first_test_day(six_years)
    made_on = first_day - pd.Timedelta(days=target.days_ahead)
    spoiled = six_years.copy()
    rng = np.random.default_rng(1)
    after = spoiled["date"] > made_on
    for column in COLUMNS:
        spoiled.loc[after, column] = rng.permutation(spoiled.loc[after, column].to_numpy()) * 0.5
    other = forecast.run(spoiled, target, **FAST)
    normal = outcomes[target.name]
    assert other.summary["settings"] == normal.summary["settings"]
    assert other.summary["earlier_years"] == normal.summary["earlier_years"]
    for method in ("forest", "same_as_today", "usual_value", "mix"):
        assert other.days[method].iloc[0] == pytest.approx(normal.days[method].iloc[0], abs=1e-9)
    # and the nonsense did reach the days after it
    assert other.days["real"].iloc[10] != normal.days["real"].iloc[10]


def test_the_test_year_is_the_last_12_months(six_years, outcomes):
    summary = outcomes["t7"].summary
    assert summary["tested_on"]["last_day"] == f"{six_years['date'].iloc[-1]:%Y-%m-%d}"
    assert summary["tested_on"]["days"] in (365, 366)
    gap = pd.Timestamp(summary["tested_on"]["first_day"]) - pd.Timestamp(summary["trained_on"]["last_day"])
    assert gap == pd.Timedelta(days=7)  # seven days ahead, so the last answer is a week old


def test_tuning_years_come_in_time_order_before_the_test_year(outcomes):
    for outcome in outcomes.values():
        years = outcome.summary["earlier_years"]
        assert len(years) == 3
        assert years[0]["last_day"] < years[1]["first_day"] <= years[2]["first_day"]
        assert years[-1]["last_day"] < outcome.summary["tested_on"]["first_day"]


def test_pure_chance_cannot_be_forecast():
    """The old scripts scored R2 = 0.83 on random rain. The true answer is zero or less."""
    data = invent_weather(6 * 365, seed=5)
    data["rain_mm"] = np.random.default_rng(5).exponential(4, len(data)).round(4)
    scores = forecast.run(data, RAIN, **FAST).summary["scores"]
    assert scores["forest"]["r2"] < 0.05


# --- it does learn when there is something to learn ---


def test_the_forest_beats_both_guesses_on_weather_with_a_rule():
    """Tomorrow is today plus an effect of today's wind. The guesses cannot know that rule."""
    data = invent_weather(6 * 365, seed=3)
    from_north = np.cos(np.radians(data["wind_from_deg"])) * data["wind_speed_m_s"]
    air = data["temperature_c"].to_numpy().copy()
    for day in range(1, len(air)):
        air[day] = 20 + 0.6 * (air[day - 1] - 20) - 0.6 * from_north.iloc[day - 1]
    data["temperature_c"] = air.round(3)
    summary = forecast.run(data, TOMORROW, **FAST).summary
    for guess in ("same_as_today", "usual_value", "mix"):
        assert summary["forest_against"][guess]["clearly_better"], guess


# --- simple guesses ---


def test_same_as_today_is_the_value_on_the_day_of_the_forecast(six_years, outcomes):
    air = six_years.set_index("date")["temperature_c"]
    for name, days_ahead in (("t1", 1), ("t7", 7)):
        days = outcomes[name].days
        day = days.index[50]
        assert days.loc[day, "same_as_today"] == air[day - pd.Timedelta(days=days_ahead)]
        assert days.loc[day, "real"] == air[day]


def test_usual_value_averages_the_same_date_over_the_years():
    days = pd.date_range("2019-01-01", "2020-12-31")
    history = pd.Series(np.where(days.year == 2019, 10.0, 20.0), index=days)
    history["2019-06-15"] = 40.0
    said = forecast.usual_value(history, pd.DatetimeIndex(["2021-06-15", "2021-06-17"]), window=1)
    assert said == pytest.approx([(10 + 40 + 10 + 20 * 3) / 6, 15.0])


def test_usual_value_goes_round_the_end_of_the_year():
    days = pd.date_range("2019-01-01", "2019-12-31")
    history = pd.Series(0.0, index=days)
    history["2019-12-31"] = 9.0
    assert forecast.usual_value(history, pd.DatetimeIndex(["2020-01-01"]), window=1) == pytest.approx([3.0])


def test_usual_value_needs_a_whole_year():
    half = pd.Series(1.0, index=pd.date_range("2019-01-01", periods=180))
    with pytest.raises(ValueError, match="one whole year"):
        forecast.usual_value(half, pd.DatetimeIndex(["2020-01-01"]), window=5)


def test_always_dry_is_the_extra_guess_for_rain(outcomes):
    assert (outcomes["r1"].days["always_dry"] == 0).all()
    assert (outcomes["r1"].days["forest"] >= 0).all()
    assert "mix" not in outcomes["r1"].days


# --- arithmetic ---


def test_score_on_a_worked_example():
    result = forecast.score([1, 2, 3, 6], [2, 2, 1, 6])
    assert result["mae"] == pytest.approx(0.75)
    assert result["rmse"] == pytest.approx(np.sqrt(5 / 4))
    assert result["bias"] == pytest.approx(-0.25)
    assert result["r2"] == pytest.approx(1 - 5 / 14)


def test_compare_on_a_worked_example():
    real = np.zeros(100)
    result = forecast.compare(real, forest=real + 1, guess=real + 4)
    assert result["error_saved"] == result["low"] == result["high"] == 3
    assert result["percent"] == 75
    assert result["clearly_better"]


def test_a_lucky_looking_gain_is_not_called_clear():
    rng = np.random.default_rng(0)
    real = np.zeros(366)
    result = forecast.compare(real, rng.normal(0, 1, 366), rng.normal(0, 1.02, 366))
    assert result["low"] < 0 < result["high"]
    assert not result["clearly_better"]


def test_wet_days_counts():
    assert forecast.wet_days([0, 1, 5, 0.9], [2, 0.5, 1, 0]) == {
        "wet_days": 2,
        "found": 1,
        "false_alarms": 1,
    }


# --- files ---


def test_a_saved_model_forecasts_without_training(six_years, outcomes, tmp_path, monkeypatch):
    data_file = tmp_path / "data.csv"
    data_file.write_text("any")
    scores = forecast.save(list(outcomes.values()), six_years, data_file, tmp_path)
    assert set(scores["forecasts"]) == {"t1", "t7", "r1"}
    assert len(pd.read_csv(tmp_path / "test_year.csv")) == sum(len(o.days) for o in outcomes.values())

    def no_training(*args, **kwargs):
        raise AssertionError("a saved model must not be trained again")

    monkeypatch.setattr(forecast.RandomForestRegressor, "fit", no_training)
    saved = forecast.load_model(tmp_path, "t7")
    day, value = forecast.next_forecast(six_years, saved)
    assert day == six_years["date"].iloc[-1] + pd.Timedelta(days=7)
    assert 0 < value < 50
    # The saved model is the one that was scored: it repeats a forecast from the test year.
    shown_again = forecast.next_forecast(six_years.iloc[:-7], saved)
    last = outcomes["t7"].days.iloc[-1]
    assert shown_again == (last.name, pytest.approx(last["forest"]))
