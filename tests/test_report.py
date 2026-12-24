"""The Excel report shows the right days, values and units, and its charts have something to draw."""

import cmath
import math
import re

import pandas as pd
import pytest
from openpyxl import load_workbook
from openpyxl.utils import range_boundaries

from qattara import report, weather
from qattara.forecast import METHODS, TARGETS
from qattara.weather import COLUMNS

SEASON_MONTHS = {"Winter": (12, 1, 2), "Spring": (3, 4, 5), "Summer": (6, 7, 8), "Autumn": (9, 10, 11)}
INCOMPLETE = {
    "Years": {"2018": "2018 (7 days)", "2024": "2024 (350 days)"},
    "Winter": {"2018/19": "2018/19 (66 days)", "2024/25": "2024/25 (15 days)"},
}
PERIOD_SHEETS = ("Years", *SEASON_MONTHS)
FORECAST_SHEETS = {
    "temperature_1_day": "Temperature 1 day",
    "temperature_7_days": "Temperature 7 days",
    "rain_1_day": "Rain 1 day",
}


class Book:
    """The report as a reader sees it (`shown`) and as it is built (`built`: formulas and charts)."""

    def __init__(self, path):
        self.shown, self.built = load_workbook(path, data_only=True), load_workbook(path)

    def table(self, sheet: str, head: int) -> pd.DataFrame:
        """The table whose headings are in row `head` (as numbered in Excel), up to the first gap."""
        heads, *rows = self.shown[sheet].iter_rows(min_row=head, values_only=True)
        width = heads.index(None) if None in heads else len(heads)
        body = []
        for row in rows:
            if row[0] is None:
                break
            body.append(row[:width])
        return pd.DataFrame(body, columns=heads[:width])

    def headline(self, sheet: str) -> pd.DataFrame:
        """The upper table of a year or season sheet: one row per year."""
        return self.table(sheet, 4).set_index("Year" if sheet == "Years" else sheet)

    def variables(self, sheet: str) -> pd.DataFrame:
        """The lower table of a year or season sheet: one row per year and variable."""
        head = next(cell.row for cell in self.shown[sheet]["B"] if cell.value == "Variable")
        table = self.table(sheet, head)
        return table.set_index([table.columns[0], "Variable"])


def write(path, study, table=None, test_year=None) -> Book:
    report.write_report(
        study.weather if table is None else table,
        study.scores,
        study.test_year if test_year is None else test_year,
        path,
    )
    return Book(path)


@pytest.fixture(scope="module")
def book(study, tmp_path_factory) -> Book:
    return write(tmp_path_factory.mktemp("report") / "report.xlsx", study)


def periods(table: pd.DataFrame, sheet: str) -> dict:
    """The days behind each row of a sheet, by the name of the row. Written apart from report.py."""
    names = INCOMPLETE.get(sheet, {})
    return {names.get(name, name): days for name, days in _periods(table, sheet).items()}


def _periods(table: pd.DataFrame, sheet: str) -> dict:
    if sheet == "Years":
        return {str(year): days for year, days in table.groupby(table["date"].dt.year)}
    days = table[table["date"].dt.month.isin(SEASON_MONTHS[sheet])]
    if sheet != "Winter":
        return {str(year): group for year, group in days.groupby(days["date"].dt.year)}
    # One month later, December to February are January to March: all in the year the winter ends in.
    ends_in = (days["date"] + pd.DateOffset(months=1)).dt.year
    return {f"{year - 1}/{str(year)[2:]}": group for year, group in days.groupby(ends_in)}


# --- forecast and reality ---


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.name)
def test_forecast_sheets_show_the_saved_days_and_values(book, study, target):
    shown = book.table(FORECAST_SHEETS[target.name], 7).set_index("Day")
    saved = study.test_year.loc[target.name].dropna(axis="columns", how="all")
    assert list(shown.index) == list(saved.index)
    assert list(shown.columns) == ["Real", *(METHODS[name] for name in saved.columns[1:])]
    assert shown.to_numpy() == pytest.approx(saved.to_numpy())
    # "Real" is the weather of that very day, in the unit of the weather table
    real = study.weather.set_index("date").loc[shown.index, target.column]
    assert shown["Real"].to_numpy() == pytest.approx(real.to_numpy(), abs=1e-4)


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.name)
def test_forecast_sheets_name_their_unit(book, study, target):
    sheet = book.shown[FORECAST_SHEETS[target.name]]
    unit = COLUMNS[target.column][1]
    assert sheet["A5"].value == f"Average error ({unit})"
    assert sheet["A2"].value.endswith(f"All values in {unit}.")
    trained = study.scores["forecasts"][target.name]["trained_on"]
    assert f"from {trained['first_day']} to {trained['last_day']}" in sheet["A2"].value


def test_a_perfect_forecast_has_no_error(study, tmp_path):
    """The 2025 report compared scaled rain with real rain, so a perfect forecast looked wrong."""
    perfect = study.test_year.assign(forest=study.test_year["real"])
    book = write(tmp_path / "perfect.xlsx", study, test_year=perfect)
    for name in FORECAST_SHEETS.values():
        assert book.shown[name]["C4"].value == "Random forest"
        assert book.shown[name]["C5"].value == 0
        assert book.shown[name]["D5"].value > 0  # the simple guess is still wrong


# --- units ---


def test_daily_sheet_repeats_the_weather_table_with_its_units(book, study):
    shown = book.table("Daily data", 3)
    assert list(shown.columns)[4:] == [f"{name} ({unit})" for name, unit, _ in COLUMNS.values()]
    assert list(shown["Date"]) == list(study.weather["date"])
    assert shown.iloc[:, 4:].to_numpy() == pytest.approx(study.weather[list(COLUMNS)].to_numpy())


@pytest.mark.parametrize("sheet", PERIOD_SHEETS)
def test_headings_of_the_yearly_figures_carry_units(book, sheet):
    assert {"Mean temperature (°C)", "Total rain (mm)", "Wind comes from (° from north)"} <= set(
        book.headline(sheet).columns
    )
    named = set(book.variables(sheet).index.get_level_values("Variable"))
    assert named == {weather.label(column) for column in COLUMNS if column != "wind_from_deg"}


def test_rain_totals_are_in_millimetres_and_not_rounded_away(study, tmp_path):
    drizzle = study.weather.assign(rain_mm=0.004)  # 1.46 mm in 365 days, 0.00146 in metres
    book = write(tmp_path / "drizzle.xlsx", study, table=drizzle)
    rain = book.headline("Years")["Total rain (mm)"]
    assert rain["2019"] == pytest.approx(365 * 0.004)
    shown = next(cell for cell in book.shown["Years"][6] if cell.value == rain["2019"])
    assert shown.number_format == "0.0"  # a reader sees 1.5, not 0


# --- years and seasons ---


def test_a_winter_runs_from_december_to_february(study, tmp_path):
    """Mark one winter with a temperature of its own and look where it ends up."""
    in_winter = study.weather["date"].between("2019-12-01", "2020-02-29")
    marked = study.weather.assign(temperature_c=in_winter.map({True: 40.0, False: 10.0}))
    winters = write(tmp_path / "winter.xlsx", study, table=marked).headline("Winter")
    assert winters["Mean temperature (°C)"]["2019/20"] == 40
    assert winters["Days in the data"]["2019/20"] == 91  # 31 + 31 + 29, 2020 is a leap year
    assert set(winters["Mean temperature (°C)"].drop("2019/20")) == {10}


def test_incomplete_years_and_seasons_can_be_seen(book):
    """The data runs from 25 December 2018 to 15 December 2024."""
    have, full = "Days in the data", "Days when complete"
    years = book.headline("Years")
    assert list(years[full]) == [365, 365, 366, 365, 365, 365, 366]
    assert list(years[have]) == [7, 365, 366, 365, 365, 365, 350]
    winters = book.headline("Winter")
    # The charts use these names, so a winter of 15 days cannot pass for a warm one.
    assert list(winters.index) == [
        "2018/19 (66 days)",
        *("2019/20", "2020/21", "2021/22", "2022/23", "2023/24"),
        "2024/25 (15 days)",
    ]
    assert list(years.index)[:2] == ["2018 (7 days)", "2019"]
    assert list(winters[full]) == [90, 91, 90, 90, 90, 91, 90]
    assert list(winters[have]) == [7 + 31 + 28, 91, 90, 90, 90, 91, 15]
    for season, days in (("Spring", 92), ("Summer", 92), ("Autumn", 91)):
        assert set(book.headline(season)[full]) == set(book.headline(season)[have]) == {days}


def test_wind_direction_is_averaged_as_an_arrow(study, tmp_path):
    """The middle of 350° and 20° is 5°. As plain numbers it would be 185°."""
    side = study.weather.index % 2 == 0
    windy = study.weather.assign(wind_speed_m_s=4.0, wind_from_deg=[350.0 if s else 20.0 for s in side])
    book = write(tmp_path / "wind.xlsx", study, table=windy)
    for sheet in PERIOD_SHEETS:
        for direction in book.headline(sheet)["Wind comes from (° from north)"]:
            assert direction == pytest.approx(5, abs=2.5)  # an odd number of days leans to one side


# --- the stored value next to every formula ---


@pytest.mark.parametrize("sheet", PERIOD_SHEETS)
def test_yearly_figures_equal_an_independent_calculation(book, study, sheet):
    shown, expected = book.headline(sheet), periods(study.weather, sheet)
    assert list(shown.index) == list(expected)
    for name, days in expected.items():
        row = shown.loc[name]
        assert row["Days in the data"] == len(days)
        assert row["Mean temperature (°C)"] == pytest.approx(days["temperature_c"].mean())
        assert row["Total rain (mm)"] == pytest.approx(days["rain_mm"].sum())
        assert row["Days with 1 mm of rain or more"] == (days["rain_mm"] >= 1).sum()
        arrows = (
            speed * cmath.exp(1j * math.radians(angle))
            for speed, angle in zip(days["wind_speed_m_s"], days["wind_from_deg"], strict=True)
        )
        direction = math.degrees(cmath.phase(sum(arrows))) % 360
        assert row["Wind comes from (° from north)"] == pytest.approx(direction)


@pytest.mark.parametrize("sheet", PERIOD_SHEETS)
def test_statistics_of_every_variable_equal_an_independent_calculation(book, study, sheet):
    shown = book.variables(sheet)
    groups = periods(study.weather, sheet)
    columns = [column for column in COLUMNS if column != "wind_from_deg"]
    figures = ["mean", "std", "min", "max"]
    expected = [days[column].agg(figures) for days in groups.values() for column in columns]
    assert list(shown.columns) == ["Average", "Standard deviation", "Minimum", "Maximum"]
    assert shown.to_numpy() == pytest.approx(pd.DataFrame(expected).to_numpy())


def test_average_errors_equal_an_independent_calculation(book, study):
    for name, sheet in FORECAST_SHEETS.items():
        saved = study.test_year.loc[name].dropna(axis="columns", how="all")
        heads = [cell.value for cell in book.shown[sheet][4]]
        errors = [cell.value for cell in book.shown[sheet][5]]
        for method in saved.columns[1:]:
            expected = (saved[method] - saved["real"]).abs().mean()
            assert errors[heads.index(METHODS[method])] == pytest.approx(expected)


def test_the_table_of_scores(book, study):
    shown = book.table("Forecast scores", 4).set_index(["Forecast", "Method"])
    assert len(shown) == 4 * len(TARGETS)
    for target in TARGETS:
        saved = study.test_year.loc[target.name].dropna(axis="columns", how="all")
        errors = saved.drop(columns="real").sub(saved["real"], axis=0)
        average = errors.abs().mean()
        for method in errors:
            row = shown.loc[(target.title, METHODS[method])]
            assert row["Average error"] == pytest.approx(average[method], abs=2e-4)
            root = (errors[method] ** 2).mean() ** 0.5
            assert row["Root mean square error"] == pytest.approx(root, abs=2e-4)
            if method == "forest":
                assert pd.isna(row["Error the forest saves"])
                continue
            saved_error = average[method] - average["forest"]
            assert row["Error the forest saves"] == pytest.approx(saved_error, abs=2e-4)
            gain = study.scores["forecasts"][target.name]["forest_against"][method]
            low, high = (f"{gain[end]:.{3 if target.unit == 'mm' else 2}f}" for end in ("low", "high"))
            assert row["Range of that saving (95 %)"] == f"{low} to {high} {target.unit}"
            assert row["In percent"] == pytest.approx(saved_error / average[method], abs=2e-3)


def test_the_scores_point_at_the_method_they_name(book):
    """A formula that points one column too far would show the error of another method."""
    sheet = book.built["Forecast scores"]
    seen = 0
    for row in sheet.iter_rows(min_row=5, max_row=16):
        title, method, formula = (cell.value for cell in row[:3])
        source, cell = re.fullmatch(r"='(.+)'!([A-Z]+)5", formula).groups()
        assert book.built[source]["A1"].value.startswith(title)
        assert book.built[source][f"{cell}4"].value == method
        seen += 1
    assert seen == 12


def test_formulas_work_in_excel_2016(book):
    """Functions that came later are stored as _xlfn.NAME, and an older Excel shows #NAME? for them."""
    formulas = [
        getattr(cell.value, "text", cell.value)  # an array formula is an object with a text
        for sheet in book.built
        for row in sheet.iter_rows()
        for cell in row
        if cell.data_type == "f"
    ]
    assert len(formulas) > 900
    assert [formula for formula in formulas if "_xlfn" in formula] == []


# --- charts ---


def cells_of(book: Book, reference: str) -> list:
    """The values a chart reads through a reference such as 'Years'!$F$5:$F$11, one or several."""
    found = []
    for sheet, place in re.findall(r"'?([^'!(),=]+)'?!([$A-Z0-9:]+)", reference):
        left, top, right, bottom = range_boundaries(place.replace("$", ""))
        for row in book.shown[sheet].iter_rows(top, bottom, left, right, values_only=True):
            found += row
    return found


def series_of(book: Book, sheet: str) -> list[list[dict]]:
    """For each chart on a sheet: what every line or group of columns is called and shows."""
    charts = []
    for chart in book.built[sheet]._charts:
        series = []
        for one in chart.series:
            name = one.tx.strRef
            series.append(
                {
                    "name": cells_of(book, name.f)[0] if name else one.tx.v,
                    "along": cells_of(book, (one.cat.numRef or one.cat.strRef).f),
                    "values": cells_of(book, one.val.numRef.f),
                }
            )
        charts.append(series)
    return charts


@pytest.mark.parametrize("sheet", PERIOD_SHEETS)
def test_year_and_season_charts_show_every_row(book, sheet):
    table = book.headline(sheet)
    warm, rain = series_of(book, sheet)
    for (series,), column in ((warm, "Mean temperature (°C)"), (rain, "Total rain (mm)")):
        assert series["name"] == column
        assert series["along"] == list(table.index)
        assert series["values"] == list(table[column])


@pytest.mark.parametrize("target", TARGETS, ids=lambda target: target.name)
def test_forecast_charts_show_every_day_of_the_test_year(book, study, target):
    (chart,) = series_of(book, FORECAST_SHEETS[target.name])
    saved = study.test_year.loc[target.name]
    assert [series["name"] for series in chart] == ["Real", "Random forest"]
    for series, column in zip(chart, ("real", "forest"), strict=True):
        assert series["along"] == list(saved.index)
        assert series["values"] == pytest.approx(list(saved[column]))


def test_score_chart_compares_the_methods_for_temperature(book, study):
    (chart,) = series_of(book, "Forecast scores")
    first, second = (study.scores["forecasts"][name] for name in ("temperature_1_day", "temperature_7_days"))
    assert [series["name"] for series in chart] == [METHODS[name] for name in first["scores"]]
    for series, method in zip(chart, first["scores"], strict=True):
        assert series["along"] == [first["title"], second["title"]]
        assert series["values"] == [first["scores"][method]["mae"], second["scores"][method]["mae"]]


def test_months_on_the_axis_start_on_the_first_day(book, study):
    """Without a start of its own, the axis put "Jan 24" on 16 January."""
    (chart,) = book.built["Temperature 1 day"]._charts
    first_day = study.test_year.loc["temperature_1_day"].index[0]
    assert chart.x_axis.scaling.min == (first_day.replace(day=1) - pd.Timestamp("1899-12-30")).days
    assert chart.x_axis.majorTimeUnit == "months"


def test_axes_of_the_charts_name_the_unit(book):
    def units(sheet):
        return [chart.y_axis.title.tx.rich.p[0].r[0].t for chart in book.built[sheet]._charts]

    for sheet in PERIOD_SHEETS:
        assert units(sheet) == ["°C", "mm"]
    assert units("Forecast scores") == ["°C"]
    assert [units(sheet) for sheet in FORECAST_SHEETS.values()] == [["°C"], ["°C"], ["mm"]]


# --- the result in words ---


def result(forest, guesses, against):
    """The part of scores.json that `sentence` reads."""
    return {
        "unit": "°C",
        "scores": {"forest": {"mae": forest}} | {name: {"mae": mae} for name, mae in guesses.items()},
        "forest_against": against,
    }


def saving(low, high, percent, clearly_better):
    return {"low": low, "high": high, "percent": percent, "clearly_better": clearly_better}


@pytest.mark.parametrize(
    ("forest", "gain", "verdict", "words"),
    [
        (0.8, saving(0.1, 0.3, 20.0, True), "Yes", "The forest is better: it saves 20 % of the error."),
        (0.95, saving(-0.1, 0.2, 5.0, False), "Not clearly", "small enough to be luck"),
        (1.4, saving(-0.6, -0.2, -40.0, False), "No, it is worse", "The forest is worse than that guess"),
    ],
    ids=["clearly better", "maybe luck", "worse"],
)
def test_the_result_in_words(forest, gain, verdict, words):
    # Only the comparison with the best guess counts. The other one says the opposite on purpose.
    other = saving(-6.0, -5.0, -90.0, False) if gain["clearly_better"] else saving(5.0, 6.0, 90.0, True)
    text = report.sentence(
        result(forest, {"same_as_today": 2.0, "mix": 1.0}, {"same_as_today": other, "mix": gain})
    )
    assert report._verdict(gain) == verdict
    assert text.startswith(f"The forest is wrong by {forest:.2f} °C on average.")
    assert '"mix of both guesses" with 1.00 °C' in text
    assert words in text


def test_the_summary_repeats_the_result_of_every_forecast(book, study):
    shown = dict(book.shown["Summary"].iter_rows(min_row=5, max_row=7, max_col=2, values_only=True))
    assert shown == {r["title"]: report.sentence(r) for r in study.scores["forecasts"].values()}
