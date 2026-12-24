"""What is wrong in the scripts published in February 2025.

Each test states something the project says it does. All of them fail on the old scripts.
When the new package replaces the scripts, tests with the same meaning move to the package
and this file goes away.
"""

import ast
import pathlib
import queue
import sys
import threading
import types

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class FakeEarthEngine(types.ModuleType):
    """Just enough of the `ee` library to run the old scripts without a network."""

    def __init__(self, days=100):
        super().__init__("ee")
        self.days = days
        self.exports = []
        self.batch = types.SimpleNamespace(
            Export=types.SimpleNamespace(image=types.SimpleNamespace(toDrive=self._export))
        )

    def _export(self, **request):
        self.exports.append(request)
        return types.SimpleNamespace(start=lambda: None)


def load_script(filename, **names):
    """Run one old script from top to bottom, the way `import` would."""
    ee = names.pop("ee", FakeEarthEngine())
    saved = {key: sys.modules.get(key) for key in ("ee", "utils", "matplotlib", "matplotlib.pyplot")}
    sys.modules["ee"] = ee
    for key in ("matplotlib", "matplotlib.pyplot"):
        sys.modules[key] = types.ModuleType(key)
    sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]
    sys.path.insert(0, str(ROOT))
    module = types.ModuleType(filename.removesuffix(".py"))
    module.__dict__.update(names)
    try:
        exec(compile((ROOT / filename).read_text(encoding="utf-8"), filename, "exec"), module.__dict__)
    finally:
        sys.path.remove(str(ROOT))
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value
    return module


def load_model_functions(past_the_type_error=True):
    """model.py trains when it is imported, so take only its functions.

    Current pandas refuses to put decimals into a whole-number column, which stops the script even
    before its other problems. That line is corrected here, so each test reaches its own subject.
    """
    source = (ROOT / "model.py").read_text(encoding="utf-8")
    if past_the_type_error:
        source = source.replace(".dt.dayofweek", ".dt.dayofweek.astype('float64')")
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
    module = types.ModuleType("model")
    exec(compile(tree, "model.py", "exec"), module.__dict__)
    return module


def weather(days=400, seed=0, start="2019-01-01"):
    """Invented weather with the columns and units of the old scripts (rain in metres)."""
    rng = np.random.default_rng(seed)
    date = pd.date_range(start, periods=days)
    return pd.DataFrame(
        {
            "date": date,
            "temperature": rng.normal(22, 6, days),
            "wind_speed": rng.uniform(1, 8, days),
            "wind_direction": rng.uniform(-180, 180, days),
            "total_precipitation": rng.exponential(0.004, days),
            "relative_humidity": rng.uniform(0.1, 0.8, days),
            "specific_humidity": rng.uniform(3, 14, days),
            "soil_temperature": rng.normal(25, 6, days),
            "month": date.month.astype("int64"),
        }
    )


def run_with_limit(*threads, seconds=3):
    """Start threads in the given order. Return the ones still waiting after the limit."""
    for thread in threads:
        thread.daemon = True
        thread.start()
    for thread in threads:
        thread.join(seconds)
    return [type(thread).__name__ for thread in threads if thread.is_alive()]


# 1. Units


def test_a_perfect_rain_forecast_matches_the_real_rain_in_the_report():
    data = weather()
    _, perfect = load_model_functions().preprocess_data(data.copy())
    real = data.iloc[60:]
    forecast = pd.DataFrame({"date": real["date"], "total_precipitation": perfect})
    aggregator = load_script("weatherRelations.py").WeatherAggregator(None, None, None)
    real_mean = real["total_precipitation"].mean()
    shown = aggregator.create_yearly_aggregation(forecast, is_predicted=True)["total_precipitation"]
    assert shown["mean"].iloc[0] == pytest.approx(real_mean, rel=0.05)


def test_yearly_rain_is_not_rounded_to_zero():
    data = weather().assign(total_precipitation=0.004)  # 4 mm of rain every day
    aggregator = load_script("weatherRelations.py").WeatherAggregator(None, None, None)
    yearly = aggregator.create_yearly_aggregation(data)["total_precipitation"]
    assert yearly["mean"].iloc[0] > 0


# 2. Score


def test_the_answer_is_not_among_the_inputs():
    data = weather()
    changed = data.copy()
    changed.loc[200, "total_precipitation"] += 0.05
    model = load_model_functions()
    model.StandardScaler = lambda: types.SimpleNamespace(fit_transform=lambda table: table)
    before, _ = model.preprocess_data(data)
    after, _ = model.preprocess_data(changed)
    moved = [column for column in before if before.loc[200, column] != after.loc[200, column]]
    assert moved == []


def test_random_rain_cannot_be_forecast():
    model = load_model_functions()
    x, y = model.preprocess_data(weather(days=260))
    _, _, r2 = model.train_and_evaluate(x, y)
    assert r2 < 0.1  # the rain above is pure chance, so a good score proves the score is wrong


# 3. The published code runs


def test_inputs_can_be_made_with_current_pandas():
    load_model_functions(past_the_type_error=False).preprocess_data(weather())


def test_importing_the_model_does_not_train():
    downloads = []
    model_source = (ROOT / "model.py").read_text(encoding="utf-8")
    module = types.ModuleType("model")

    def no_network(url, *args, **kwargs):
        downloads.append(url)
        raise ConnectionError("no network in tests")

    original, pd.read_csv = pd.read_csv, no_network
    try:
        exec(compile(model_source, "model.py", "exec"), module.__dict__)
    except ConnectionError:
        pass
    finally:
        pd.read_csv = original
    assert downloads == []


def test_the_model_script_finishes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = load_model_functions()
    model.load_google_sheet = lambda url: weather(days=200)
    model.train_and_evaluate = lambda x, y: (x.assign(y=y, y_pred=y), None, 1.0)
    model.main("any address")
    assert (tmp_path / "predicted_weather.csv").exists()


# 4. Dates


def test_predictions_keep_their_own_dates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pd.DataFrame({"total_precipitation": np.zeros(40)}).to_csv("predicted_weather.csv", index=False)
    script = load_script("threads.py")
    days = pd.date_range("2019-01-01", periods=100)
    raw = pd.DataFrame({"time": days.astype("datetime64[ms]").astype("int64")})
    for column in ("temperature_2m", "dewpoint_temperature_2m", "soil_temperature_level_1"):
        raw[column] = 290.0
    raw["surface_pressure"] = 101000.0
    raw[["u_component_of_wind_10m", "v_component_of_wind_10m", "total_precipitation_sum"]] = 1.0
    source, predicted = queue.Queue(), queue.Queue()
    source.put(raw)
    script.DataOrganizer(source, queue.Queue(), queue.Queue(), predicted, threading.Lock()).run()
    # 100 days of weather, 40 predictions: the model lost the first 60 days
    assert predicted.get(timeout=1)["date"].iloc[0] == days[60]


# 5. Threads


class SlowFetcher(threading.Thread):
    """Does what DataFetcher does with the lock and the queue."""

    def __init__(self, output, lock):
        super().__init__()
        self.output, self.lock = output, lock

    def run(self):
        with self.lock:
            self.output.put(None)


def test_the_organizer_can_start_first():
    script = load_script("threads.py")
    lock, source = threading.Lock(), queue.Queue()
    organizer = script.DataOrganizer(source, queue.Queue(), queue.Queue(), queue.Queue(), lock)
    assert run_with_limit(organizer, SlowFetcher(source, lock)) == []


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_one_failed_stage_does_not_freeze_the_others():
    script = load_script("threads.py")
    lock, detailed, broken = threading.Lock(), queue.Queue(), queue.Queue()
    broken.put("not a table")  # a fresh clone fails here too: predicted_weather.csv is missing
    organizer = script.DataOrganizer(broken, queue.Queue(), detailed, queue.Queue(), lock)
    writer = script.RealWeatherWriter(detailed, lock)
    assert run_with_limit(organizer, writer) == []


# 6. Labels and averages


def test_humidity_is_not_labelled_as_a_temperature():
    stats = load_script("threads.py").BaseWeatherWriter.calculate_stats_by_year_and_variable(weather())
    assert "Humidity (°C)" not in set(stats["Weather Variable"])


def test_wind_direction_says_where_the_wind_comes_from():
    source = (ROOT / "threads.py").read_text(encoding="utf-8")
    line = next(part for part in source.splitlines() if "weather_df['wind_direction'] =" in part)
    frame = {"wind_direction": None}
    south_going = pd.DataFrame({"u_component_of_wind_10m": [0.0], "v_component_of_wind_10m": [-5.0]})
    exec(line.strip(), {"np": np, "df": south_going, "weather_df": frame})
    assert float(frame["wind_direction"].iloc[0]) % 360 == 0  # it comes from the north


def test_average_of_two_almost_equal_wind_directions():
    data = weather(days=2).assign(wind_direction=[170.0, -170.0])
    stats = load_script("threads.py").BaseWeatherWriter.calculate_stats_by_year_and_variable(data)
    average = stats.loc[stats["Weather Variable"].str.startswith("Wind Direction"), "Average"].iloc[0]
    assert abs(average) == pytest.approx(180)


def test_winter_is_one_winter():
    data = weather(days=365 * 2)
    script = load_script("threads.py")
    winter = data[data["date"].dt.month.isin(script.BaseWeatherWriter(None, None).seasons["Winter"])].copy()
    script.BaseWeatherWriter.calculate_stats_by_year_and_variable(winter)
    dates = winter.loc[winter["year"] == 2019, "date"]
    assert dates.diff().max() == pd.Timedelta(days=1)  # no hole from March to November


# 7. Maps


def test_the_map_script_exports_the_region():
    ee = FakeEarthEngine()
    load_script("Map-Tiff.py", ee=ee)
    assert ee.exports


# 8. README


def test_files_named_in_the_readme_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    named = {line.split()[1] for line in text.splitlines() if line.startswith("│──")}
    assert sorted(name for name in named if not (ROOT / name).exists()) == []
