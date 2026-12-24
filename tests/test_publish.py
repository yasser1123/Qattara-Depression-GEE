"""The README's numbers come from the saved scores, and a changed score is noticed."""

import copy

import pytest

from qattara import publish
from qattara.forecast import METHODS
from qattara.report import sentence


@pytest.fixture
def changed(study):
    """A copy of the scores that a test may change."""
    return copy.deepcopy(study.scores)


# --- differences ---


def test_equal_scores_have_no_differences(study, changed):
    assert publish.differences(changed, study.scores) == []


def test_a_changed_number_is_found(study, changed):
    changed["forecasts"]["rain_1_day"]["scores"]["forest"]["mae"] += 0.02
    (line,) = publish.differences(changed, study.scores)
    new, old = (s["forecasts"]["rain_1_day"]["scores"]["forest"]["mae"] for s in (changed, study.scores))
    assert line == f"forecasts.rain_1_day.scores.forest.mae: {new} instead of {old}"


def test_a_number_in_a_list_is_found(study, changed):
    changed["forecasts"]["rain_1_day"]["earlier_years"][1]["forest"] += 0.02
    (line,) = publish.differences(changed, study.scores)
    assert line.startswith("forecasts.rain_1_day.earlier_years[1].forest: ")


@pytest.mark.parametrize(
    ("setting", "value"), [("start", "zero"), ("leaf", 21), ("window", 31), ("trees", 11)]
)
def test_a_changed_setting_is_found(study, changed, setting, value):
    changed["forecasts"]["temperature_1_day"]["settings"][setting] = value
    (line,) = publish.differences(changed, study.scores)
    assert line.startswith(f"forecasts.temperature_1_day.settings.{setting}: {value} instead of ")


def test_other_data_and_missing_parts_are_found(study, changed):
    changed["data"]["sha256"] = "another file"
    del changed["forecasts"]["rain_1_day"]
    lines = publish.differences(changed, study.scores)
    assert [line.split(":")[0] for line in lines] == ["data.sha256", "forecasts.rain_1_day"]
    assert len(publish.differences(study.scores, changed)) == 2  # also the other way round


def test_a_changed_verdict_is_found(study, changed):
    gain = changed["forecasts"]["rain_1_day"]["forest_against"]["always_dry"]
    gain["clearly_better"] = not gain["clearly_better"]
    assert len(publish.differences(changed, study.scores)) == 1


def test_versions_and_the_last_digits_do_not_count(study, changed):
    """Another computer has other versions and may round the last digit differently."""
    changed["made_with"] = {"python": "3.99", "numpy": "9.9"}
    forest = changed["forecasts"]["temperature_1_day"]["scores"]["forest"]
    forest["mae"] += 0.0002
    changed["forecasts"]["temperature_1_day"]["forest_against"]["mix"]["percent"] += 0.02
    assert publish.differences(changed, study.scores) == []


def test_a_change_that_the_readme_would_show_is_found(study, changed):
    rain = changed["forecasts"]["rain_1_day"]
    rain["scores"]["always_dry"]["mae"] += 0.0046  # enough to turn 0.03 mm into 0.04 mm
    rain["forest_against"]["always_dry"]["percent"] += 0.4
    assert len(publish.differences(changed, study.scores)) == 2


# --- README ---


def test_only_the_part_between_the_markers_is_replaced(study, tmp_path):
    readme = tmp_path / "README.md"
    before, after = "# Title\n\nSome text, 22 °C.\n\n", "\n\n## Next chapter\n\nMore | text\n"
    readme.write_text(f"{before}{publish.START}\nold numbers\n{publish.END}{after}", encoding="utf-8")
    publish.update_readme(readme, study.scores)
    text = readme.read_text(encoding="utf-8")
    table = publish.scores_as_markdown(study.scores)
    assert text == f"{before}{publish.START}\n\n{table}\n\n{publish.END}{after}"
    publish.update_readme(readme, study.scores)  # a second time changes nothing
    assert readme.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    "text",
    [
        "# no markers",
        publish.START,
        publish.END,
        f"{publish.END} {publish.START}",
        (publish.START + publish.END) * 2,
    ],
    ids=["none", "only the start", "only the end", "wrong order", "twice"],
)
def test_a_readme_without_its_markers_is_left_alone(study, tmp_path, text):
    readme = tmp_path / "README.md"
    readme.write_text(text, encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"README\.md needs these two lines once, in this order"):
        publish.update_readme(readme, study.scores)
    assert readme.read_text(encoding="utf-8") == text


def test_the_table_shows_the_saved_scores(study):
    lines = publish.scores_as_markdown(study.scores).splitlines()
    head, _, *rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[:5]]
    assert head[1:] == list(METHODS.values())
    for row, forecast in zip(rows, study.scores["forecasts"].values(), strict=True):
        assert row[0] == forecast["title"]
        for method, cell in zip(METHODS, row[1:], strict=True):
            score = forecast["scores"].get(method)
            assert cell.strip("*") == (f"{score['mae']:.2f} {forecast['unit']}" if score else "")
        assert f"- **{forecast['title']}.** {sentence(forecast)}" in lines
    assert lines[-1] == "Test year: 2023-12-16 to 2024-12-15, 366 days."
