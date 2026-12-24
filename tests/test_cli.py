"""The commands, from the command line to the files. Everything happens in a temporary folder."""

import functools
import json
import shutil
import subprocess
import sys

import pandas as pd
import pytest
from conftest import SMALL_FORESTS, invent_weather
from openpyxl import load_workbook

from qattara import __main__ as cli
from qattara import forecast, publish, weather
from qattara.config import DATA_FILE, OUTPUTS, PUBLISHED_SCORES, README, ROOT


def fingerprint() -> dict:
    """Size and time of every file the commands could write in the project."""
    folders = (PUBLISHED_SCORES.parent, OUTPUTS)
    files = [README, DATA_FILE, *(p for folder in folders for p in folder.rglob("*") if p.is_file())]
    return {path: (path.stat().st_size, path.stat().st_mtime_ns) for path in files}


@pytest.fixture(autouse=True, scope="module")
def project_files_stay_as_they_are():
    before = fingerprint()
    yield
    assert fingerprint() == before


@pytest.fixture(autouse=True)
def published(monkeypatch, tmp_path):
    """The published scores and the README of a pretend project."""
    scores, readme = tmp_path / "published" / "scores.json", tmp_path / "README.md"
    readme.write_text(f"# Title\n{publish.START}\n{publish.END}\nEnd\n", encoding="utf-8")
    monkeypatch.setattr(cli, "PUBLISHED_SCORES", scores)
    monkeypatch.setattr(cli, "README", readme)
    return scores


@pytest.fixture
def small_forests(monkeypatch):
    monkeypatch.setattr(forecast, "run_all", functools.partial(forecast.run_all, **SMALL_FORESTS))


@pytest.fixture
def out(study, tmp_path):
    """A folder in which `model` has already run."""
    return shutil.copytree(study.folder, tmp_path / "out")


def fails(*arguments) -> str:
    """Run a command that has to stop with a message. Returns the message."""
    with pytest.raises(SystemExit) as stopped:
        cli.main([str(argument) for argument in arguments])
    assert isinstance(stopped.value.code, str), "it ended without a message"
    assert "Traceback" not in stopped.value.code
    return stopped.value.code


def run(*arguments) -> None:
    cli.main([str(argument) for argument in arguments])


# --- commands that work ---


def test_model_and_report(study, small_forests, tmp_path, capsys):
    out = tmp_path / "new" / "folder"
    run("model", "--data", study.data_file, "--out", out)
    said = capsys.readouterr().out
    assert said.count("The forest is wrong by") == 3
    assert json.loads((out / "scores.json").read_text(encoding="utf-8")) == study.scores
    assert (out / "test_year.csv").read_bytes() == (study.folder / "test_year.csv").read_bytes()
    assert len(list((out / "models").iterdir())) == 3

    run("report", "--data", study.data_file, "--out", out)
    book = load_workbook(out / "qattara_report.xlsx", data_only=True)
    assert book.sheetnames[0] == "Summary"
    assert book["Temperature 1 day"]["C5"].value == pytest.approx(
        study.scores["forecasts"]["temperature_1_day"]["scores"]["forest"]["mae"], abs=1e-3
    )


def test_all_is_model_and_report(monkeypatch):
    done = []
    monkeypatch.setattr(cli, "step_model", lambda args: done.append("model"))
    monkeypatch.setattr(cli, "step_report", lambda args: done.append("report"))
    run("all")
    assert done == ["model", "report"]


def test_forecast_names_the_first_days_after_the_table(study, out, capsys):
    run("forecast", "--data", study.data_file, "--out", out)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("  ")[0] for line in lines] == ["2024-12-16", "2024-12-22", "2024-12-16"]
    assert lines[0].split("  ")[1].startswith("Mean temperature, 1 day ahead: ")
    assert [line.split()[-1] for line in lines] == ["°C", "°C", "mm"]


def test_publish_and_compare(study, out, published, tmp_path, capsys):
    run("publish", "--out", out)
    assert json.loads(published.read_text(encoding="utf-8")) == study.scores
    assert publish.scores_as_markdown(study.scores) in (tmp_path / "README.md").read_text(encoding="utf-8")
    capsys.readouterr()
    run("compare", "--out", out)
    assert "The scores are the same" in capsys.readouterr().out

    changed = json.loads(published.read_text(encoding="utf-8"))
    changed["forecasts"]["rain_1_day"]["settings"]["leaf"] = 99
    forecast.write_json(changed, published)
    message = fails("compare", "--out", out)
    assert "The scores differ" in message
    assert "forecasts.rain_1_day.settings.leaf: 20 instead of 99" in message


def test_import_workbook(tmp_path, capsys):
    table = invent_weather(40)
    old = pd.DataFrame(
        {
            "date": table["date"],
            "temperature": table["temperature_c"],
            "wind_speed": table["wind_speed_m_s"],
            "wind_direction": (table["wind_from_deg"] + 180) % 360 - 360,  # where the wind goes
            "total_precipitation": table["rain_mm"] / 1000,
            "relative_humidity": table["relative_humidity_pct"] / 100,
            "specific_humidity": table["specific_humidity_g_kg"],
            "soil_temperature": table["soil_temperature_c"],
        }
    )
    old.to_excel(tmp_path / "old.xlsx", sheet_name="Real Weather Data", index=False)
    run("import-workbook", tmp_path / "old.xlsx", "--data", tmp_path / "new.csv")
    assert "Saved 40 days" in capsys.readouterr().out
    pd.testing.assert_frame_equal(weather.read(tmp_path / "new.csv"), table)


# --- commands that cannot work ---


def test_a_missing_score_file_gives_a_short_message(study, tmp_path):
    for step in ("report", "publish", "compare"):
        message = fails(step, "--data", study.data_file, "--out", tmp_path)
        assert message.endswith("scores.json is missing. Run: python -m qattara model")


def test_missing_published_scores_give_another_message(out, published):
    """`model` does not write the published scores, so the advice has to be another one."""
    assert fails("compare", "--out", out) == f"{published} is missing. Run: python -m qattara publish"


def test_a_missing_model_gives_a_short_message(study, tmp_path):
    message = fails("forecast", "--data", study.data_file, "--out", tmp_path)
    assert message == "There is no saved model yet. Run: python -m qattara model"


def test_a_missing_data_file_gives_a_short_message(tmp_path):
    message = fails("model", "--data", tmp_path / "nothing.csv", "--out", tmp_path)
    assert message.startswith("Stopped: ")
    assert "nothing.csv" in message


def test_broken_weather_gives_a_short_message(study, tmp_path):
    lines = study.data_file.read_text(encoding="utf-8").splitlines()
    (tmp_path / "hole.csv").write_text("\n".join(lines[:50] + lines[51:]), encoding="utf-8")
    message = fails("model", "--data", tmp_path / "hole.csv", "--out", tmp_path)
    assert message == "Stopped: the days after 2019-02-11 are missing or out of order"


def test_publish_changes_nothing_without_a_place_in_the_readme(out, published, tmp_path):
    (tmp_path / "README.md").write_text("# no markers", encoding="utf-8")
    assert "README.md needs these two lines" in fails("publish", "--out", out)
    assert not published.exists()


def test_a_wrong_command_is_refused():
    with pytest.raises(SystemExit) as stopped:
        cli.main(["trian"])
    assert stopped.value.code == 2


# --- importing ---


def test_importing_the_package_does_nothing():
    """Importing the 2025 scripts started a training and asked for a sign-in at Google."""
    code = (
        "import socket, sys\n"
        "def refuse(*args): raise SystemExit('a connection was opened')\n"
        "socket.socket.connect = refuse\n"
        "import qattara.__main__, qattara.fetch, qattara.maps, qattara.publish\n"
        "assert 'ee' not in sys.modules, 'Earth Engine was loaded'\n"
        "print('quiet')"
    )
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert (done.stdout.strip(), done.stderr) == ("quiet", "")


# --- stops found by the independent review ---


def test_too_few_years_are_refused_with_a_message(tmp_path):
    data = tmp_path / "three_years.csv"
    weather.write(invent_weather(3 * 365), data)
    message = fails("model", "--data", data, "--out", tmp_path / "out")
    assert "the forecast needs at least 5 years of days, and this table has 1095 days" in message


@pytest.mark.parametrize("step", ["fetch", "maps"])
def test_a_request_that_earth_engine_refuses_gives_a_message(monkeypatch, tmp_path, step):
    """Its error is a plain Exception, which is none of the kinds the command line expects."""
    import ee

    def refuse(*args, **kwargs):
        raise ee.EEException("the caller does not have permission")

    monkeypatch.setattr("qattara.fetch.EarthEngine", lambda project: None)
    monkeypatch.setattr("qattara.fetch.download", refuse)
    monkeypatch.setattr("qattara.maps.make_maps", refuse)
    message = fails(step, "--project", "any", "--out", tmp_path)
    assert message == "Stopped: Earth Engine: the caller does not have permission"


def test_a_report_of_two_different_data_files_is_refused(study, out, tmp_path):
    other = tmp_path / "other.csv"
    weather.write(invent_weather(6 * 365, seed=9), other)
    (out / "qattara_report.xlsx").unlink(missing_ok=True)
    message = fails("report", "--data", other, "--out", out)
    assert "were made from another data file" in message
    assert not (out / "qattara_report.xlsx").exists()
