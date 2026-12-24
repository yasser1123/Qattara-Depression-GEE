"""The download: four years at once, stages that overlap, and no lost work when something breaks.

A pretend source stands in for Earth Engine. No test sleeps or measures time: where the order of
events matters, the pretend source waits for the event itself.
"""

import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd
import pytest

from qattara import fetch, weather
from qattara.fetch import BANDS, download

FIRST, LAST = date(2019, 11, 1), date(2023, 2, 10)  # five years, two of them not complete
PATIENCE = 20  # seconds until a test gives up on something that should happen at once


def answer(first: date, last: date) -> pd.DataFrame:
    """What Earth Engine returns: one row per day, in kelvin, pascal and metres."""
    days = pd.date_range(first, last)
    return pd.DataFrame(
        {
            "id": days.strftime("%Y%m%d"),
            "longitude": 27.5,
            "latitude": 29.99,
            "time": days.astype("datetime64[ms]").astype("int64"),
            "temperature_2m": 273.15 + days.day_of_year / 10,  # so each day can be recognised
            "dewpoint_temperature_2m": 270.0,
            "surface_pressure": 101325.0,
            "u_component_of_wind_10m": 1.0,
            "v_component_of_wind_10m": -3.0,
            "total_precipitation_sum": 0.001,
            "soil_temperature_level_1": 295.15,
        }
    )


class Pretend:
    """Answers like Earth Engine, remembers the questions, and first does what a test asks for."""

    def __init__(self, before=lambda first, last: None):
        self.asked = []
        self.before = before

    def daily(self, first, last):
        self.asked.append(first.year)
        changed = self.before(first, last)
        return answer(first, last) if changed is None else changed


def run(source, cache, **options):
    """Download in a thread of its own, so a download that hangs fails the test and not the test run."""
    ended = {}

    def work():
        try:
            ended["table"] = download(source, FIRST, LAST, cache, sleep=lambda seconds: None, **options)
        except BaseException as error:
            ended["error"] = error

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(3 * PATIENCE)
    assert not thread.is_alive(), "the download hangs"
    if "error" in ended:
        raise ended["error"]
    return ended["table"]


def saved_years(cache) -> list[int]:
    assert list(cache.glob("*.part")) == []
    return sorted(weather.read(path)["date"].dt.year.iloc[0] for path in cache.glob("*.csv"))


def in_year(year, action):
    """Do something when one year is asked for, and answer the other years normally."""
    return lambda first, last: action() if first.year == year else None


def raises(error):
    def action():
        raise error

    return action


# --- the period ---


def test_the_period_is_cut_at_new_year():
    assert fetch.split_by_year(date(2019, 11, 1), date(2021, 2, 10)) == [
        (date(2019, 11, 1), date(2019, 12, 31)),
        (date(2020, 1, 1), date(2020, 12, 31)),
        (date(2021, 1, 1), date(2021, 2, 10)),
    ]
    assert fetch.split_by_year(LAST, LAST) == [(LAST, LAST)]


def test_a_period_that_ends_before_it_starts_is_refused():
    with pytest.raises(weather.WeatherError, match="starts on 2023-02-10 but ends on 2019-11-01"):
        fetch.split_by_year(LAST, FIRST)


def test_every_day_arrives_once_and_in_order(tmp_path):
    source = Pretend()
    table = run(source, tmp_path)
    assert list(table["date"]) == list(pd.date_range(FIRST, LAST))
    assert table["temperature_c"].tolist() == pytest.approx([d.day_of_year / 10 for d in table["date"]])
    assert set(table["rain_mm"]) == {1.0}
    assert sorted(source.asked) == [2019, 2020, 2021, 2022, 2023]


# --- several things at the same time ---


def test_four_years_are_asked_for_at_the_same_time(tmp_path):
    """Each question waits until four are open. One after another, the first would wait in vain."""
    together = threading.Barrier(4)
    first_four = threading.Semaphore(4)  # the fifth year has nobody left to wait for

    def meet(first, last):
        if first_four.acquire(blocking=False):
            together.wait(PATIENCE)

    assert len(run(Pretend(meet), tmp_path, threads=4)) == (LAST - FIRST).days + 1


def test_never_more_questions_than_threads(tmp_path):
    counting, free = threading.Lock(), threading.Semaphore(2)

    def count(first, last):
        with counting:
            allowed = free.acquire(blocking=False)
        assert allowed, "a third question at the same time"
        together.wait(PATIENCE)
        free.release()

    together = threading.Barrier(2)
    periods = fetch.split_by_year(date(2019, 1, 1), date(2022, 12, 31))
    assert len(periods) == 4  # two pairs
    download(Pretend(count), date(2019, 1, 1), date(2022, 12, 31), tmp_path, threads=2)


def test_one_year_is_saved_while_another_is_still_on_its_way(tmp_path):
    """The last year does not arrive before the first one is in the cache."""
    first_is_saved = threading.Event()

    def say(text):
        if text.startswith("2019") and "saved" in text:
            assert saved_years(tmp_path) == [2019]
            first_is_saved.set()

    def wait():
        assert first_is_saved.wait(PATIENCE), "nothing was saved before the last download ended"

    everything_but_2019_waits = Pretend(lambda first, last: None if first.year == 2019 else wait())
    run(everything_but_2019_waits, tmp_path, say=say)
    assert saved_years(tmp_path) == [2019, 2020, 2021, 2022, 2023]


# --- when something breaks ---


def broken_download(monkeypatch):
    return Pretend(in_year(2021, raises(RuntimeError("broken in 2021"))))


def broken_conversion(monkeypatch):
    whole = weather.from_era5_land

    def convert(rows):
        if len(rows) and pd.Timestamp(rows["time"].iloc[0], unit="ms").year == 2021:
            raise RuntimeError("broken in 2021")
        return whole(rows)

    monkeypatch.setattr(weather, "from_era5_land", convert)
    return Pretend()


def broken_save(monkeypatch):
    whole = weather.write

    def write(table, path):
        if table["date"].iloc[0].year == 2021:
            path.write_text("half a file")
            raise RuntimeError("broken in 2021")
        whole(table, path)

    monkeypatch.setattr(weather, "write", write)
    return Pretend()


@pytest.mark.parametrize("broken", [broken_download, broken_conversion, broken_save])
def test_an_error_stops_the_run_and_keeps_the_finished_years(tmp_path, monkeypatch, broken):
    with monkeypatch.context() as patch, pytest.raises(RuntimeError, match="broken in 2021"):
        run(broken(patch), tmp_path, threads=1)
    assert [path.name.split("_")[4][:4] for path in sorted(tmp_path.glob("*.csv"))][:2] == ["2019", "2020"]
    kept = {weather.read(path)["date"].iloc[0].year for path in tmp_path.glob("*.csv")}
    assert 2021 not in kept

    again = Pretend()
    table = run(again, tmp_path)
    assert sorted(again.asked) == sorted({2019, 2020, 2021, 2022, 2023} - kept)
    assert list(table["date"]) == list(pd.date_range(FIRST, LAST))


def test_years_that_have_not_started_are_skipped_after_an_error(tmp_path):
    source = Pretend(in_year(2020, raises(RuntimeError("broken"))))
    with pytest.raises(RuntimeError, match="broken"):
        run(source, tmp_path, threads=1)
    assert source.asked == [2019, 2020]


class InterruptedPool(ThreadPoolExecutor):
    """One worker. The user presses Ctrl+C after the first year, while the others wait their turn."""

    def map(self, work, periods):
        self.gate = threading.Event()
        self.submit(work, periods[0]).result()
        self.submit(self.gate.wait, PATIENCE)
        for period in periods[1:]:
            self.submit(work, period)
        raise KeyboardInterrupt

    def __exit__(self, *error):
        self.gate.set()  # the worker goes on, as it would after a real Ctrl+C
        return super().__exit__(*error)


def test_ctrl_c_stops_the_run_and_keeps_the_finished_years(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "ThreadPoolExecutor", InterruptedPool)
    source = Pretend()
    with pytest.raises(KeyboardInterrupt):
        run(source, tmp_path, threads=1)
    assert source.asked == [2019]
    assert saved_years(tmp_path) == [2019]


# --- asking again ---


class HttpError(Exception):
    """The part of Google's error that counts here."""

    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.status_code = status


def as_earth_engine_tells(status: int, sentence: str) -> Exception:
    """`ee` raises an error with only the sentence. The number stays in the error it came from."""
    try:
        try:
            raise HttpError(status)
        except HttpError:
            raise RuntimeError(sentence)  # noqa: B904  the same way as in ee.data
    except RuntimeError as error:
        return error


PASSING = [
    ConnectionResetError("connection reset"),
    TimeoutError(),
    RuntimeError("The read operation timed out"),
    RuntimeError("Too many concurrent aggregations."),
    RuntimeError("HTTP 503"),
    RuntimeError('<HttpError 500 when requesting https://example.org returned "Internal error">'),
    as_earth_engine_tells(500, "An internal error has occurred"),
    as_earth_engine_tells(429, "Slow down."),
]
LASTING = [
    RuntimeError("Permission denied for project 1500"),
    RuntimeError("Project 429-weather is not registered to use Earth Engine"),
    RuntimeError("Image.load: asset 'x/500' not found"),
    as_earth_engine_tells(403, "The caller does not have permission: project 503, service unavailable"),
    as_earth_engine_tells(404, "Project 5020 was not found"),
    ValueError("wrong"),
]


@pytest.mark.parametrize("error", PASSING, ids=repr)
def test_passing_trouble_is_recognised(error):
    assert fetch.is_passing(error)


@pytest.mark.parametrize("error", LASTING, ids=repr)
def test_lasting_trouble_is_recognised(error):
    """The first version looked for "500" anywhere, so project 1500 looked like a server problem."""
    assert not fetch.is_passing(error)


def test_passing_trouble_is_tried_again_with_growing_waits():
    errors, waits = [TimeoutError()] * 4, []

    def question():
        if errors:
            raise errors.pop()
        return "answer"

    assert fetch.ask_again(question, attempts=5, first_wait=1, sleep=waits.append) == "answer"
    assert len(waits) == 4
    for number, wait in enumerate(waits):
        assert 2**number <= wait <= 1.5 * 2**number


def test_it_gives_up_after_the_last_attempt():
    waits, asked = [], []

    def question():
        asked.append(1)
        raise TimeoutError("still no answer")

    with pytest.raises(TimeoutError, match="still no answer"):
        fetch.ask_again(question, attempts=3, sleep=waits.append)
    assert (len(asked), len(waits)) == (3, 2)


def test_a_refused_permission_is_not_tried_again(tmp_path):
    refuse = raises(as_earth_engine_tells(403, "Permission denied for project 1500"))
    source = Pretend(lambda first, last: refuse())
    with pytest.raises(RuntimeError, match="Permission denied"):
        run(source, tmp_path, threads=1)
    assert source.asked == [2019]


def test_a_download_survives_passing_trouble(tmp_path):
    trouble = [TimeoutError(), ConnectionError()]

    def sometimes():
        if trouble:
            raise trouble.pop()

    source = Pretend(in_year(2020, sometimes))
    assert len(run(source, tmp_path)) == (LAST - FIRST).days + 1
    assert source.asked.count(2020) == 3


# --- answers that cannot be used ---


def test_a_year_that_comes_back_too_short_is_refused(tmp_path):
    """The newest days are not published yet: the answer simply ends earlier."""
    short = Pretend(in_year(2023, lambda: answer(date(2023, 1, 1), LAST - timedelta(days=3))))
    with pytest.raises(weather.WeatherError) as refused:
        run(short, tmp_path)
    assert str(refused.value).startswith(
        "asked for 2023-01-01 to 2023-02-10 but got 2023-01-01 to 2023-02-07"
    )
    assert "choose an earlier last day" in str(refused.value)
    assert 2023 not in saved_years(tmp_path)


def test_a_year_without_any_day_is_refused(tmp_path):
    empty = Pretend(in_year(2023, lambda: answer(FIRST, LAST).iloc[:0]))
    with pytest.raises(weather.WeatherError, match="asked for 2023-01-01 to 2023-02-10 but got no days"):
        run(empty, tmp_path)
    assert 2023 not in saved_years(tmp_path)


@pytest.mark.parametrize("days", [slice(5, 6), slice(None)], ids=["one day", "every day"])
def test_values_that_are_none_are_refused_by_name(tmp_path, days):
    """Earth Engine returns None where an image has no value."""

    def with_none():
        rows = answer(date(2023, 1, 1), LAST)
        values = rows["temperature_2m"].tolist()
        values[days] = [None] * len(values[days])
        return rows.assign(temperature_2m=pd.Series(values, dtype=object))

    with pytest.raises(weather.WeatherError, match=r"temperature_c on 2023-01-0\d is nan"):
        run(Pretend(in_year(2023, with_none)), tmp_path)
    assert 2023 not in saved_years(tmp_path)


# --- the cache ---


def test_saved_years_are_not_asked_for_again_unless_refreshed(tmp_path):
    before = run(Pretend(), tmp_path)
    second, third = Pretend(), Pretend()
    pd.testing.assert_frame_equal(run(second, tmp_path), before)
    assert second.asked == []
    run(third, tmp_path, refresh=True)
    assert sorted(third.asked) == [2019, 2020, 2021, 2022, 2023]


def test_the_source_gives_every_band_the_conversion_needs():
    assert set(BANDS) == set(answer(FIRST, FIRST)) - {"id", "longitude", "latitude", "time"}
