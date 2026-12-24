"""The Excel report: figures per year and per season, and the forecast next to what really happened.

The figures per year and season are formulas over the "Daily data" sheet, so a reader can click a
cell and see where it comes from. The value computed here is stored next to each formula, so
programs that do not calculate (previews, Python) show the same numbers. A test recalculates the
file and compares.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import xlsxwriter
from xlsxwriter.utility import xl_col_to_name, xl_rowcol_to_cell

from .config import LATITUDE, LONGITUDE, WET_DAY_MM
from .forecast import METHODS, TARGETS
from .weather import COLUMNS, label, mean_wind_from_deg

DAILY = "Daily data"
SEASONS = {"Winter": (12, 1, 2), "Spring": (3, 4, 5), "Summer": (6, 7, 8), "Autumn": (9, 10, 11)}
FORECAST_SHEETS = {
    "temperature_1_day": "Temperature 1 day",
    "temperature_7_days": "Temperature 7 days",
    "rain_1_day": "Rain 1 day",
}
CREDIT = (
    "Contains modified Copernicus Climate Change Service information (ERA5-Land, read through Google "
    "Earth Engine). Neither the European Commission nor ECMWF is responsible for any use of it."
)

REAL, FORECAST, QUIET, GRID, INK = "#257de0", "#f47230", "#9c9c9c", "#e5e5e5", "#666666"
COLOURS = {"forest": FORECAST, "same_as_today": "#b8b8b8", "usual_value": "#8c8c8c", "mix": "#5f5f5f"}


def add_seasons(weather: pd.DataFrame) -> pd.DataFrame:
    """Add the calendar year, the season, and the year the season belongs to.

    A winter runs over New Year. December counts with the January that follows, so "winter 2020" is
    December 2019 to February 2020.
    """
    month = weather["date"].dt.month
    names = {m: season for season, months in SEASONS.items() for m in months}
    return weather.assign(
        year=weather["date"].dt.year,
        season=month.map(names),
        season_year=weather["date"].dt.year + (month == 12),
    )


def season_name(season: str, year: int) -> str:
    return f"{year - 1}/{year % 100:02d}" if season == "Winter" else str(year)


def full_length(season: str | None, year: int) -> int:
    """Number of days in a complete year or season."""
    if season is None:
        first, last = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
    else:
        month = SEASONS[season][0]
        first = pd.Timestamp(year - (month == 12), month, 1)
        last = first + pd.DateOffset(months=3)
    return (last - first).days


class _Report:
    def __init__(self, path: Path, weather: pd.DataFrame):
        self.book = xlsxwriter.Workbook(path)
        self.weather = add_seasons(weather)
        self.formats: dict = {}
        self.columns = ["date", "year", "season", "season_year", *COLUMNS]
        self.first, self.last = 3, 3 + len(weather) - 1  # rows of the data, counted from 0

    # --- small helpers ---

    def style(self, **options):
        key = tuple(sorted(options.items()))
        if key not in self.formats:
            self.formats[key] = self.book.add_format({"font_name": "Arial", "font_size": 10} | options)
        return self.formats[key]

    def sheet(self, name: str, title: str, note: str, widths: list[int]):
        sheet = self.book.add_worksheet(name)
        sheet.hide_gridlines(2)
        for column, width in enumerate(widths):
            sheet.set_column(column, column, width, self.style())
        sheet.write(0, 0, title, self.style(bold=True, font_size=14))
        sheet.write(1, 0, note, self.style(font_color=INK))
        return sheet

    def heading(self, sheet, row: int, names: list[str], column: int = 0) -> None:
        style = self.style(bold=True, text_wrap=True, valign="bottom", bottom=1, bg_color="#f2f2f2")
        for offset, name in enumerate(names):
            sheet.write(row, column + offset, name, style)

    def daily(self, column: str) -> str:
        """Address of one column of the daily data, for use in a formula."""
        letter = xl_col_to_name(self.columns.index(column))
        return f"'{DAILY}'!${letter}${self.first + 1}:${letter}${self.last + 1}"

    def chart(self, kind: str, title: str, unit: str, series: list[dict], options: dict | None = None):
        chart = self.book.add_chart({"type": kind})
        for one in series:
            chart.add_series(one)
        font = {"name": "Arial", "size": 9, "color": INK}
        chart.set_title({"name": title, "name_font": {"name": "Arial", "size": 11, "bold": True}})
        along = {"num_font": font, "line": {"color": GRID}, "label_position": "low"}
        chart.set_x_axis(along | (options or {}))
        chart.set_y_axis(
            {
                "name": unit,
                "name_font": font | {"bold": False},
                "num_font": font,
                "num_format": "0.0",  # the unit is already next to the axis
                "line": {"none": True},
                "major_gridlines": {"visible": True, "line": {"color": GRID, "width": 0.75}},
            }
        )
        chart.set_legend({"position": "top", "font": font} if len(series) > 1 else {"none": True})
        chart.set_chartarea({"border": {"none": True}})
        return chart

    # --- sheets ---

    def daily_sheet(self) -> None:
        sheet = self.sheet(
            DAILY,
            "Daily data",
            "One row per day (UTC). Every other sheet is calculated from this one.",
            [12, 7, 9, 9, *[13] * len(COLUMNS)],
        )
        self.heading(sheet, 2, ["Date", "Year", "Season", "Season year", *map(label, COLUMNS)])
        table = self.weather[self.columns]
        dates = table["date"].dt.to_pydatetime()
        sheet.write_column(self.first, 0, dates, self.style(num_format="yyyy-mm-dd"))
        for number, column in enumerate(self.columns[1:], start=1):
            digits = 1 if column in COLUMNS else 0
            shown = "0." + "0" * (2 if column == "rain_mm" else digits) if digits else "0"
            sheet.write_column(self.first, number, table[column].tolist(), self.style(num_format=shown))
        sheet.freeze_panes(self.first, 1)
        sheet.autofilter(2, 0, self.last, len(self.columns) - 1)

    def period_sheet(self, name: str, season: str | None) -> None:
        """Figures per year (season=None), or per year of one season."""
        if season is None:
            what, rows, key = "Year", self.weather, "year"
            note = "Calendar years. "
        else:
            months = ", ".join(pd.Timestamp(2000, m, 1).strftime("%B") for m in SEASONS[season])
            what, rows, key = season, self.weather[self.weather["season"] == season], "season_year"
            note = f"{months}. "
            if season == "Winter":
                note += "December counts with the January that follows. "
        period = "season" if season else "year"
        note += f"A {period} with fewer days than usual is not complete: do not compare its totals."
        sheet = self.sheet(name, f"{what}s" if season is None else season, note, [12, 26, *[12] * 8])
        years = sorted(rows[key].unique())
        names = []
        for year in years:
            shown = str(year) if season is None else season_name(season, year)
            days = int((rows[key] == year).sum())
            # The charts use these names, so nobody takes a winter of 15 days for a warm winter.
            names.append(shown if days == full_length(season, year) else f"{shown} ({days} days)")
        with_season = f'{self.daily("season")},"{season}",' if season else ""
        in_season = f'({self.daily("season")}="{season}")*' if season else ""

        # Headline table. The first column holds the year as a number, which the formulas look up.
        top = 3
        self.heading(
            sheet,
            top,
            [
                "Year number",
                what,
                "Days in the data",
                "Days when complete",
                "Mean temperature (°C)",
                "Total rain (mm)",
                f"Days with {WET_DAY_MM:g} mm of rain or more",
                "Wind comes from (° from north)",
            ],
        )
        for offset, (year, shown) in enumerate(zip(years, names, strict=True)):
            row = top + 1 + offset
            group = rows[rows[key] == year]
            here = xl_rowcol_to_cell(row, 0, col_abs=True)
            where = f"{with_season}{self.daily(key)},{here}"
            match = f"{in_season}({self.daily(key)}={here})*{self.daily('wind_speed_m_s')}"
            angle = f"RADIANS({self.daily('wind_from_deg')})"
            north, east = (f"SUMPRODUCT({match}*{part}({angle}))" for part in ("COS", "SIN"))
            wind = f"=MOD(DEGREES(ATAN2({north},{east})),360)"
            sheet.write_number(row, 0, year, self.style(num_format="0"))
            sheet.write_string(row, 1, shown, self.style())
            cells = [
                (f"=COUNTIFS({where})", len(group), "0"),
                (None, full_length(season, year), "0"),
                (f"=AVERAGEIFS({self.daily('temperature_c')},{where})", group["temperature_c"].mean(), "0.0"),
                (f"=SUMIFS({self.daily('rain_mm')},{where})", group["rain_mm"].sum(), "0.0"),
                (
                    f'=COUNTIFS({where},{self.daily("rain_mm")},">={WET_DAY_MM:g}")',
                    int((group["rain_mm"] >= WET_DAY_MM).sum()),
                    "0",
                ),
                (wind, mean_wind_from_deg(group["wind_speed_m_s"], group["wind_from_deg"]), "0"),
            ]
            for number, (formula, value, shape) in enumerate(cells, start=2):
                style = self.style(num_format=shape)
                if formula is None:
                    sheet.write_number(row, number, value, style)
                else:
                    sheet.write_formula(row, number, formula, style, value)

        # All variables: average, standard deviation, minimum, maximum.
        below = top + len(years) + 3
        sheet.write(below - 1, 0, "Every variable, from daily values", self.style(bold=True, font_size=11))
        figures = ["Average", "Standard deviation", "Minimum", "Maximum"]
        self.heading(sheet, below, ["Year number", "Variable", *figures])
        row = below
        for year in years:
            group = rows[rows[key] == year]
            for column in COLUMNS:
                if column == "wind_from_deg":
                    continue  # an angle has no lowest or highest value, see the table above
                row += 1
                values, data = group[column], self.daily(column)
                here = xl_rowcol_to_cell(row, 0, col_abs=True)
                where = f"{with_season}{self.daily(key)},{here}"
                match = f"{in_season}({self.daily(key)}={here})"
                mean = f"AVERAGEIFS({data},{where})"
                days = f"COUNTIFS({where})"
                squares = f"SUMPRODUCT({match}*({data}-{mean})^2)"
                spread = f"=IF({days}>1,SQRT({squares}/({days}-1)),0)"
                sheet.write_number(row, 0, year, self.style(num_format="0"))
                sheet.write_string(row, 1, label(column), self.style())
                shape = self.style(num_format="0.00")
                sheet.write_formula(row, 2, f"={mean}", shape, values.mean())
                sheet.write_formula(row, 3, spread, shape, values.std() if len(values) > 1 else 0)
                # MINIFS and MAXIFS would be shorter, but Excel 2016 shows #NAME? for them.
                for number, function, value in ((4, "MIN", values.min()), (5, "MAX", values.max())):
                    sheet.write_array_formula(
                        row, number, row, number, f"{{={function}(IF({match},{data}))}}", shape, value
                    )

        def series(column: int, colour: str) -> list[dict]:
            cells = (top + 1, top + len(years))
            return [
                {
                    "name": [name, top, column],
                    "categories": [name, cells[0], 1, cells[1], 1],
                    "values": [name, cells[0], column, cells[1], column],
                    "fill": {"color": colour},
                    "gap": 60,
                    "data_labels": {"value": True, "num_format": "0.0", "font": {"name": "Arial", "size": 9}},
                }
            ]

        per = "year" if season is None else season.lower()
        warm = self.chart("column", f"Mean temperature per {per}", "°C", series(4, FORECAST))
        rain = self.chart("column", f"Total rain per {per}", "mm", series(5, REAL))
        sheet.insert_chart(top, 10, warm, {"x_scale": 1.0, "y_scale": 0.9})
        sheet.insert_chart(top + 15, 10, rain, {"x_scale": 1.0, "y_scale": 0.9})
        sheet.freeze_panes(top + 1, 0)

    def forecast_sheet(self, target, days: pd.DataFrame, scores: dict) -> None:
        name = FORECAST_SHEETS[target.name]
        methods = [m for m in METHODS if m in days and days[m].notna().all()]
        train = scores["trained_on"]
        sheet = self.sheet(
            name,
            f"{target.title}: forecast and reality",
            f"The forest learned from {train['first_day']} to {train['last_day']}. "
            f"It never saw the days below. All values in {target.unit}.",
            [14, *[14] * (len(methods) + 1)],
        )
        head, first = 6, 7
        last = first + len(days) - 1
        self.heading(sheet, 3, ["", "", *(METHODS[m] for m in methods)])
        sheet.write(4, 0, f"Average error ({target.unit})", self.style(bold=True))
        self.heading(sheet, head, ["Day", "Real", *(METHODS[m] for m in methods)])
        shape = self.style(num_format="0.00")
        real = f"$B${first + 1}:$B${last + 1}"
        for number, method in enumerate(methods, start=2):
            letter = xl_col_to_name(number)
            said = f"{letter}${first + 1}:{letter}${last + 1}"
            error = float((days[method] - days["real"]).abs().mean())
            sheet.write_formula(4, number, f"=SUMPRODUCT(ABS({said}-{real}))/COUNT({real})", shape, error)
            sheet.write_column(first, number, days[method].tolist(), shape)
        sheet.write_column(first, 0, days.index.to_pydatetime(), self.style(num_format="yyyy-mm-dd"))
        sheet.write_column(first, 1, days["real"].tolist(), shape)
        sheet.freeze_panes(first, 1)

        def line(column: int, colour: str) -> dict:
            return {
                "name": [name, head, column],
                "categories": [name, first, 0, last, 0],
                "values": [name, first, column, last, column],
                "line": {"color": colour, "width": 1.5},
            }

        months = {
            "date_axis": True,
            "num_format": "mmm yy",
            "major_unit": 1,
            "major_unit_type": "months",
            "min": days.index[0].replace(day=1).to_pydatetime(),  # else every mark stands in mid-month
        }
        chart = self.chart("line", target.title, target.unit, [line(1, REAL), line(2, FORECAST)], months)
        sheet.insert_chart(2, len(methods) + 3, chart, {"x_scale": 1.9, "y_scale": 1.4})

    def scores_sheet(self, scores: dict) -> None:
        sheet = self.sheet(
            "Forecast scores",
            "How good are the forecasts?",
            "Scored on the last 12 months, which the forest never saw. A smaller average error is better.",
            [30, 27, 13, 13, 9, 14, 14, 26, 20],
        )
        self.heading(
            sheet,
            3,
            [
                "Forecast",
                "Method",
                "Average error",
                "Root mean square error",
                "R²",
                "Error the forest saves",
                "In percent",
                "Range of that saving (95 %)",
                "Is the forest better?",
            ],
        )
        row, spans = 4, {}
        for target in TARGETS:
            result = scores["forecasts"][target.name]
            spans[target.name] = row
            for number, (method, score) in enumerate(result["scores"].items(), start=2):
                shape = self.style(num_format=f'0.00" {target.unit}"')
                source = f"'{FORECAST_SHEETS[target.name]}'!{xl_col_to_name(number)}5"
                sheet.write(row, 0, target.title, self.style())
                sheet.write(row, 1, METHODS[method], self.style(bold=method == "forest"))
                sheet.write_formula(row, 2, f"={source}", shape, score["mae"])
                sheet.write_number(row, 3, score["rmse"], shape)
                if score["r2"] is not None:
                    sheet.write_number(row, 4, score["r2"], self.style(num_format="0.00"))
                if method != "forest":
                    gain = result["forest_against"][method]
                    top = xl_rowcol_to_cell(spans[target.name], 2)
                    here = xl_rowcol_to_cell(row, 2)
                    sheet.write_formula(row, 5, f"={here}-{top}", shape, gain["error_saved"])
                    share = self.style(num_format="0%")
                    sheet.write_formula(row, 6, f"=({here}-{top})/{here}", share, gain["percent"] / 100)
                    digits = 3 if target.unit == "mm" else 2  # with 2, a limit of -0.004 mm reads as -0.00
                    luck = f"{gain['low']:.{digits}f} to {gain['high']:.{digits}f} {target.unit}"
                    sheet.write(row, 7, luck, self.style())
                    sheet.write(row, 8, _verdict(gain), self.style())
                row += 1
        notes = [
            "Same as today: the value on the day the forecast is made.",
            "Usual value for this date: the average of the earlier years around the same date.",
            "Mix of both guesses: the usual value, moved by a fixed share of how unusual today is.",
            "Range: the test year was drawn again 5,000 times, two weeks at a time. If the range contains 0, "
            "the difference may be luck.",
            "R² looks high for temperature even for a simple guess, because summer and winter differ "
            "so much. Compare the average errors instead.",
        ]
        for offset, note in enumerate(notes):
            sheet.write(row + 1 + offset, 0, note, self.style(font_color=INK))

        series = []
        small = {"name": "Arial", "size": 9}
        for offset, method in enumerate(COLOURS):
            rows = [spans[t.name] + offset for t in TARGETS if t.column == "temperature_c"]
            cells = ",".join(f"'Forecast scores'!$C${r + 1}" for r in rows)
            series.append(
                {
                    "name": METHODS[method],
                    "categories": f"=('Forecast scores'!$A${rows[0] + 1},'Forecast scores'!$A${rows[1] + 1})",
                    "values": f"=({cells})",
                    "fill": {"color": COLOURS[method]},
                    "gap": 80,
                    "data_labels": {"value": True, "num_format": "0.00", "font": small},
                }
            )
        chart = self.chart("column", "Average error of each method", "°C", series)
        sheet.insert_chart(row + 8, 0, chart, {"x_scale": 1.6, "y_scale": 1.1})

    def first_sheet(self, scores: dict) -> None:
        dates = self.weather["date"]
        sheet = self.sheet(
            "Summary",
            "Qattara Depression: weather and forecast test",
            f"{dates.iloc[0]:%d %B %Y} to {dates.iloc[-1]:%d %B %Y}, {len(dates):,} days, "
            f"at {LATITUDE}° N, {LONGITUDE}° E",
            [30, 100],
        )
        lines = [("What we found", "")]
        for result in scores["forecasts"].values():
            lines.append((result["title"], sentence(result)))
        lines += [
            ("", ""),
            ("Sheets", ""),
            ("Years", "Temperature, rain, humidity and wind per calendar year"),
            ("Winter, Spring, Summer, Autumn", "The same figures per season"),
            ("Forecast scores", "Average error of the forest and of the simple guesses"),
            (", ".join(FORECAST_SHEETS.values()), "Forecast and reality for each day of the test year"),
            (DAILY, "The table everything else is calculated from"),
            ("", ""),
            ("Good to know", ""),
            ("Source", "ERA5-Land, a weather model corrected with observations, not a weather station."),
            ("Area", "One grid cell of about 11 km. It does not stand for the whole depression."),
            (
                "Timing",
                "ERA5-Land appears about a week late, so this is a test on past days, not a live forecast.",
            ),
            ("Credit", CREDIT),
        ]
        for offset, (left, right) in enumerate(lines):
            title = bool(left) and not right
            sheet.write(3 + offset, 0, left, self.style(bold=title, text_wrap=True, valign="top"))
            sheet.write(3 + offset, 1, right, self.style(text_wrap=True, valign="top"))


def _verdict(gain: dict) -> str:
    if gain["clearly_better"]:
        return "Yes"
    return "No, it is worse" if gain["high"] < 0 else "Not clearly"


def sentence(result: dict) -> str:
    """The result of one forecast in words, straight from its scores."""
    forest, unit = result["scores"]["forest"]["mae"], result["unit"]
    guesses = {name: score["mae"] for name, score in result["scores"].items() if name != "forest"}
    best = min(guesses, key=guesses.get)
    gain = result["forest_against"][best]
    start = f"The forest is wrong by {forest:.2f} {unit} on average. The best simple guess is"
    start += f' "{METHODS[best].lower()}" with {guesses[best]:.2f} {unit}. '
    if gain["clearly_better"]:
        return start + f"The forest is better: it saves {gain['percent']:.0f} % of the error."
    if gain["high"] < 0:
        return start + "The forest is worse than that guess, so it is of no use here."
    return start + "The difference is small enough to be luck, so the forest adds nothing here."


def write_report(weather: pd.DataFrame, scores: dict, test_year: pd.DataFrame, path: Path) -> None:
    """Write the workbook. `test_year` is the table saved by the model step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    report = _Report(path, weather)
    report.first_sheet(scores)
    report.period_sheet("Years", None)
    for season in SEASONS:
        report.period_sheet(season, season)
    report.scores_sheet(scores)
    for target in TARGETS:
        days = test_year.loc[target.name].dropna(axis="columns", how="all")
        report.forecast_sheet(target, days, scores["forecasts"][target.name])
    report.daily_sheet()
    report.book.close()


def read_test_year(path: Path) -> pd.DataFrame:
    """Read the forecasts of the test year saved by the model step."""
    return pd.read_csv(path, parse_dates=["forecast_day"]).set_index(["forecast", "forecast_day"])
