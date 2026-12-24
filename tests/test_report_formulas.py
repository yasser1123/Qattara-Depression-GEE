"""The formulas in the report really calculate what is stored next to them.

The other report tests read the stored values, which Python wrote. Here those values are thrown away
and LibreOffice has to work out every formula again.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from openpyxl import load_workbook

from qattara import report

SOFFICE = shutil.which("soffice") or shutil.which("libreoffice")


def formula_cells(path: Path) -> list[tuple[str, str]]:
    """Sheet and address of every formula."""
    return [
        (sheet.title, cell.coordinate)
        for sheet in load_workbook(path)
        for row in sheet.iter_rows()
        for cell in row
        if cell.data_type == "f"
    ]


def values(path: Path, cells: list[tuple[str, str]]) -> dict:
    book = load_workbook(path, data_only=True)
    return {(sheet, cell): book[sheet][cell].value for sheet, cell in cells}


def without_stored_values(path: Path, copy: Path) -> Path:
    """openpyxl keeps only the formula of a cell, so a file it saves has no results in it."""
    load_workbook(path).save(copy)
    return copy


def wrong_cells(stored: dict, calculated: dict, tolerance: float = 1e-3) -> list[str]:
    """Cells that hold no number after the calculation, or another number than the stored one."""
    return [
        f"{sheet}!{cell}: stored {stored[sheet, cell]}, calculated {result!r}"
        for (sheet, cell), result in calculated.items()
        if not isinstance(result, int | float) or abs(result - stored[sheet, cell]) > tolerance
    ]


@pytest.fixture(scope="module")
def original(study, tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("formulas") / "report.xlsx"
    report.write_report(study.weather, study.scores, study.test_year, path)
    return path


def test_the_copy_for_the_calculation_holds_no_results(original, tmp_path):
    """Otherwise the test below would compare the stored values with themselves."""
    cells = formula_cells(original)
    assert len(cells) > 900
    assert all(isinstance(value, int | float) for value in values(original, cells).values())
    copy = without_stored_values(original, tmp_path / "copy.xlsx")
    assert set(values(copy, cells).values()) == {None}


def test_wrong_cells_are_found():
    stored = {("A", "A1"): 1.0, ("A", "A2"): 2.0, ("A", "A3"): 3.0, ("A", "A4"): 4.0}
    calculated = {("A", "A1"): 1.0004, ("A", "A2"): 2.01, ("A", "A3"): None, ("A", "A4"): "#NAME?"}
    assert [line.split(":")[0] for line in wrong_cells(stored, calculated)] == ["A!A2", "A!A3", "A!A4"]


@pytest.mark.skipif(SOFFICE is None, reason="LibreOffice (soffice) is not installed")
def test_every_formula_gives_the_stored_value(original, tmp_path):
    copy = without_stored_values(original, tmp_path / "copy.xlsx")
    profile = (tmp_path / "profile").as_uri()  # its own settings, so an open LibreOffice does not matter
    options = f"-env:UserInstallation={profile} --headless --convert-to xlsx --outdir".split()
    done = subprocess.run(
        [SOFFICE, *options, str(tmp_path / "calculated"), str(copy)],
        capture_output=True,
        text=True,
        timeout=300,
        env=os.environ | {"LC_ALL": "C.UTF-8"},
    )
    result = tmp_path / "calculated" / "copy.xlsx"
    assert result.exists(), done.stdout + done.stderr
    cells = formula_cells(original)
    assert wrong_cells(values(original, cells), values(result, cells)) == []
