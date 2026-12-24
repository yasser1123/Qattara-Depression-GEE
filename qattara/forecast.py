"""Forecasts by a random forest, scored on a year it has never seen.

1. The last 12 months are put aside. Nothing looks at them before step 4.
2. On the days before, every setting is trained on the past of a year and scored on that year, for
   three years in a row. The setting with the smallest average error wins.
3. The forest is trained again with that setting, on everything that was known on the day the first
   forecast of the last 12 months is made.
4. It then forecasts every day of those 12 months. Simple guesses forecast the same days.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit

from .config import WET_DAY_MM
from .features import make_inputs, make_target
from .weather import COLUMNS, WeatherError

TEST_MONTHS = 12
TUNING_YEARS = 3
YEARS_NEEDED = 1 + TUNING_YEARS + 1  # one to learn from, three to choose settings, one to test
STARTS = ("today", "usual_value", "zero")  # the forest forecasts the difference from this
LEAVES = (3, 5, 10, 20, 40)  # smallest number of days in one leaf of a tree
WINDOWS = (5, 10, 20, 30, 40, 50)  # days around a date that make up its usual value


@dataclass(frozen=True)
class Target:
    name: str
    title: str
    column: str
    days_ahead: int

    @property
    def unit(self) -> str:
        return COLUMNS[self.column][1]


TARGETS = (
    Target("temperature_1_day", "Mean temperature, 1 day ahead", "temperature_c", 1),
    Target("temperature_7_days", "Mean temperature, 7 days ahead", "temperature_c", 7),
    Target("rain_1_day", "Rain, 1 day ahead", "rain_mm", 1),
)

METHODS = {
    "forest": "Random forest",
    "same_as_today": "Same as today",
    "usual_value": "Usual value for this date",
    "mix": "Mix of both guesses",
    "always_dry": "Always dry",
}


@dataclass
class Outcome:
    target: Target
    summary: dict  # what goes into scores.json
    days: pd.DataFrame  # one row per forecast day: the real value and what every method said
    saved: dict  # what is needed to forecast again without training


# --- rows ---------------------------------------------------------------------------------------


def first_test_day(weather: pd.DataFrame) -> pd.Timestamp:
    last = weather["date"].iloc[-1]
    return last - pd.DateOffset(months=TEST_MONTHS) + pd.Timedelta(days=1)


def make_rows(weather: pd.DataFrame, target: Target) -> pd.DataFrame:
    """One row per forecast day: the inputs, the value on the day of the forecast, and the answer.

    The answer is empty for days after the end of the table.
    """
    inputs = make_inputs(weather, target.days_ahead).dropna()
    rows = inputs.assign(
        value_today=weather.set_index("date")[target.column],
        answer=make_target(weather, target.column, target.days_ahead),
    )
    rows.index = rows.index + pd.Timedelta(days=target.days_ahead)
    rows.index.name = "forecast_day"
    return rows


def known_on_the_first_forecast(rows: pd.DataFrame, first_day: pd.Timestamp, days_ahead: int):
    """Rows whose answer was already known when the forecast for `first_day` was made."""
    return rows[rows.index <= first_day - pd.Timedelta(days=days_ahead)]


def _inputs(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.drop(columns=["value_today", "answer"])


# --- simple guesses -----------------------------------------------------------------------------


def usual_value(history: pd.Series, days: pd.DatetimeIndex, window: int) -> np.ndarray:
    """The average of `history` over all its years, within `window` days of the same date."""

    def place(dates):  # position in a leap year, so 1 March is the same place every year
        return pd.to_datetime("2020-" + dates.strftime("%m-%d")).day_of_year.to_numpy() - 1

    total = np.bincount(place(history.index), weights=history.to_numpy(), minlength=366)
    count = np.bincount(place(history.index), minlength=366)
    near = range(-window, window + 1)
    total = sum(np.roll(total, shift) for shift in near)
    count = sum(np.roll(count, shift) for shift in near)
    if (count == 0).any():
        raise ValueError("the usual value needs at least one whole year of earlier days")
    return (total / count)[place(days)]


def simple_guesses(train: pd.DataFrame, test: pd.DataFrame, history, target: Target, window: int) -> dict:
    """What the simple methods say for the days in `test`, knowing only `train` and `history`."""
    usual = usual_value(history, test.index, window)
    today = test["value_today"].to_numpy()
    guesses = {"same_as_today": today, "usual_value": usual}
    if target.column == "rain_mm":
        return guesses | {"always_dry": np.zeros(len(test))}
    # The usual value, moved by a fixed share of how unusual today is. The share is fitted on `train`.
    step = pd.Timedelta(days=target.days_ahead)
    unusual_then = train["value_today"].to_numpy() - usual_value(history, train.index - step, window)
    unusual_later = train["answer"].to_numpy() - usual_value(history, train.index, window)
    share = (unusual_then @ unusual_later) / (unusual_then @ unusual_then)
    unusual_today = today - usual_value(history, test.index - step, window)
    return guesses | {"mix": usual + share * unusual_today}


# --- the forest ---------------------------------------------------------------------------------


def _start(rows: pd.DataFrame, history: pd.Series, start: str, window: int):
    if start == "today":
        return rows["value_today"].to_numpy()
    if start == "usual_value":
        return usual_value(history, rows.index, window)
    return np.zeros(len(rows))


def train_forest(train, history, start: str, leaf: int, window: int, trees: int):
    forest = RandomForestRegressor(
        n_estimators=trees, min_samples_leaf=leaf, max_features=1 / 3, random_state=0, n_jobs=-1
    )
    return forest.fit(_inputs(train), train["answer"] - _start(train, history, start, window))


def use_forest(forest, rows, history, column: str, start: str, window: int) -> np.ndarray:
    said = forest.predict(_inputs(rows)) + _start(rows, history, start, window)
    return np.maximum(said, 0) if column == "rain_mm" else said


def tune(rows: pd.DataFrame, history: pd.Series, target: Target, trees: int, starts, leaves) -> dict:
    """Choose the settings on `rows`, which end before the test year. Returns the choice and its scores."""
    folds = []
    split = TimeSeriesSplit(n_splits=TUNING_YEARS, test_size=365, gap=target.days_ahead - 1)
    for past, year in split.split(rows):
        train, test = rows.iloc[past], rows.iloc[year]
        folds.append((train, test, history[: train.index[-1]]))

    def average_error(forecast) -> list[float]:
        return [score(test["answer"], forecast(train, test, known))["mae"] for train, test, known in folds]

    windows = {
        window: average_error(lambda train, test, known: usual_value(known, test.index, window))
        for window in WINDOWS
    }
    window = min(windows, key=lambda w: np.mean(windows[w]))

    def try_forest(start, leaf):
        def forecast(train, test, known):
            forest = train_forest(train, known, start, leaf, window, trees)
            return use_forest(forest, test, known, target.column, start, window)

        return average_error(forecast)

    tried = {(start, leaf): try_forest(start, leaf) for start in starts for leaf in leaves}
    start, leaf = min(tried, key=lambda setting: np.mean(tried[setting]))
    earlier_years = []
    for number, (train, test, known) in enumerate(folds):
        guesses = simple_guesses(train, test, known, target, window)
        errors = {name: score(test["answer"], said)["mae"] for name, said in guesses.items()}
        earlier_years.append(
            {"first_day": _day(test.index[0]), "last_day": _day(test.index[-1])}
            | {"forest": tried[start, leaf][number]}
            | errors
        )
    return {
        "settings": {"start": start, "leaf": leaf, "window": window},
        "settings_tried": len(tried),
        "earlier_years": earlier_years,
    }


# --- scores -------------------------------------------------------------------------------------


def score(answer, said) -> dict:
    """Average error, root mean square error, average lean to one side, and R2."""
    answer, said = np.asarray(answer, float), np.asarray(said, float)
    error = said - answer
    spread = ((answer - answer.mean()) ** 2).sum()
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt((error**2).mean())),
        "bias": float(error.mean()),
        "r2": float(1 - (error**2).sum() / spread) if spread else None,
    }


def compare(answer, forest, guess, block: int = 14, draws: int = 5000) -> dict:
    """How much smaller the forest's average error is than the guess's, with a 95 % range.

    One year is one sample, so the range shows how much luck could change the result. It comes from
    drawing the year again many times, two weeks at a time, because neighbouring days are alike.
    """
    answer, forest, guess = (np.asarray(values, float) for values in (answer, forest, guess))
    saved = np.abs(guess - answer) - np.abs(forest - answer)
    days = len(saved)
    starts = np.random.default_rng(0).integers(0, days, size=(draws, -(-days // block)))
    chosen = (starts[:, :, None] + np.arange(block)) % days
    low, high = np.percentile(saved[chosen.reshape(draws, -1)[:, :days]].mean(axis=1), [2.5, 97.5])
    return {
        "error_saved": float(saved.mean()),
        "low": float(low),
        "high": float(high),
        "percent": float(100 * saved.mean() / np.abs(guess - answer).mean()),
        "clearly_better": bool(low > 0),
    }


def wet_days(answer, said) -> dict:
    wet, called = np.asarray(answer) >= WET_DAY_MM, np.asarray(said) >= WET_DAY_MM
    return {
        "wet_days": int(wet.sum()),
        "found": int((wet & called).sum()),
        "false_alarms": int((~wet & called).sum()),
    }


# --- the whole study ----------------------------------------------------------------------------


def run(weather: pd.DataFrame, target: Target, trees=300, starts=STARTS, leaves=LEAVES) -> Outcome:
    """Tune, train and score one forecast."""
    # 37 days more: the inputs start after 29 days, and a forecast reaches up to 7 days ahead.
    if len(weather) < YEARS_NEEDED * 365 + 37:
        raise WeatherError(
            f"the forecast needs at least {YEARS_NEEDED} years of days, "
            f"and this table has {len(weather)} days"
        )
    first_day = first_test_day(weather)
    rows = make_rows(weather, target).dropna()
    before = known_on_the_first_forecast(rows, first_day, target.days_ahead)
    test = rows[rows.index >= first_day]
    history = weather.set_index("date")[target.column][: before.index[-1]]

    tuning = tune(before, history, target, max(10, trees // 3), starts, leaves)
    start, leaf, window = tuning["settings"].values()
    forest = train_forest(before, history, start, leaf, window, trees)

    said = {"forest": use_forest(forest, test, history, target.column, start, window)}
    said |= simple_guesses(before, test, history, target, window)
    scores = {name: score(test["answer"], values) for name, values in said.items()}
    if target.column == "rain_mm":
        for name, values in said.items():
            scores[name] |= wet_days(test["answer"], values)

    summary = {
        "title": target.title,
        "unit": target.unit,
        "days_ahead": target.days_ahead,
        "trained_on": _period(before.index),
        "tested_on": _period(test.index),
        "settings": tuning["settings"] | {"trees": trees, "max_features": round(1 / 3, 3)},
        "settings_tried": tuning["settings_tried"],
        "scores": scores,
        "forest_against": {
            name: compare(test["answer"], said["forest"], values)
            for name, values in said.items()
            if name != "forest"
        },
        "earlier_years": tuning["earlier_years"],
    }
    days = pd.DataFrame({"real": test["answer"]} | said, index=test.index)
    saved = {"target": target, "forest": forest, "history": history, "settings": tuning["settings"]}
    return Outcome(target, _rounded(summary), days, saved | {"summary": _rounded(summary)})


def run_all(weather: pd.DataFrame, say=lambda text: None, **options) -> list[Outcome]:
    outcomes = []
    for target in TARGETS:
        say(f"{target.title}: tuning, training and scoring")
        outcomes.append(run(weather, target, **options))
    return outcomes


def next_forecast(weather: pd.DataFrame, saved: dict) -> tuple[pd.Timestamp, float]:
    """Forecast the first day that is not in the table yet, with a saved model and no training."""
    target, settings = saved["target"], saved["settings"]
    row = make_rows(weather, target).tail(1)
    said = use_forest(
        saved["forest"], row, saved["history"], target.column, settings["start"], settings["window"]
    )
    return row.index[0], float(said[0])


# --- files --------------------------------------------------------------------------------------


def save(outcomes: list[Outcome], weather: pd.DataFrame, data_file: Path, folder: Path) -> dict:
    """Write the scores, every forecast of the test year, and the models. Returns the scores."""
    (folder / "models").mkdir(parents=True, exist_ok=True)
    scores = {
        "data": _period(pd.DatetimeIndex(weather["date"])) | {"sha256": file_hash(data_file)},
        "forecasts": {outcome.target.name: outcome.summary for outcome in outcomes},
        "made_with": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    write_json(scores, folder / "scores.json")
    days = [outcome.days.assign(forecast=outcome.target.name) for outcome in outcomes]
    table = pd.concat(days).set_index("forecast", append=True).swaplevel().round(4)
    table.to_csv(folder / "test_year.csv", date_format="%Y-%m-%d", lineterminator="\n")
    for outcome in outcomes:
        joblib.dump(outcome.saved, folder / "models" / f"{outcome.target.name}.joblib", compress=3)
    return scores


def load_model(folder: Path, name: str) -> dict:
    """Load a model saved by `save`. Only open files you made yourself: loading one can run code."""
    return joblib.load(folder / "models" / f"{name}.joblib")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(content: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _day(moment: pd.Timestamp) -> str:
    return f"{moment:%Y-%m-%d}"


def _period(days: pd.DatetimeIndex) -> dict:
    return {"first_day": _day(days[0]), "last_day": _day(days[-1]), "days": len(days)}


def _rounded(value):
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return round(value, 4) if isinstance(value, float) else value
