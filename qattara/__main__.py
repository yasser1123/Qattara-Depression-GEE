"""Command line: python -m qattara <step>"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from datetime import date
from pathlib import Path

from . import forecast, publish, report, weather
from .config import CACHE, DATA_FILE, FIRST_DAY, LAST_DAY, OUTPUTS, PUBLISHED_SCORES, README


def step_model(args) -> None:
    table = weather.read(args.data)
    outcomes = forecast.run_all(table, say=print)
    forecast.save(outcomes, table, args.data, args.out)
    for outcome in outcomes:
        print(f"\n{outcome.target.title}\n  {report.sentence(outcome.summary)}")
    print(f"\nSaved scores.json, test_year.csv and models/ in {args.out}")


def step_report(args) -> None:
    scores = _read_scores(args.out / "scores.json")
    if forecast.file_hash(args.data) != scores["data"]["sha256"]:
        raise SystemExit(
            f"The scores in {args.out} were made from another data file than {args.data}. "
            "Run the model step with this file first."
        )
    path = args.out / "qattara_report.xlsx"
    test_year = report.read_test_year(args.out / "test_year.csv")
    report.write_report(weather.read(args.data), scores, test_year, path)
    print(f"Saved {path}")


def step_all(args) -> None:
    step_model(args)
    step_report(args)


def step_forecast(args) -> None:
    table = weather.read(args.data)
    for target in forecast.TARGETS:
        try:
            saved = forecast.load_model(args.out, target.name)
        except FileNotFoundError:
            raise SystemExit("There is no saved model yet. Run: python -m qattara model") from None
        day, value = forecast.next_forecast(table, saved)
        print(f"{day:%Y-%m-%d}  {target.title}: {value:.1f} {target.unit}")


def step_fetch(args) -> None:
    from .fetch import EarthEngine, download

    with _earth_engine_errors():
        source = EarthEngine(args.project)
        table = download(source, args.first, args.last, args.cache, args.threads, args.refresh, say=print)
    weather.write(table, args.out / "qattara_daily.csv")
    print(f"Saved {len(table)} days in {args.out / 'qattara_daily.csv'}")


def step_maps(args) -> None:
    import ee

    from .fetch import EarthEngine
    from .maps import export_to_drive, make_maps, save_previews

    with _earth_engine_errors():
        EarthEngine(args.project)  # signs in
        maps = make_maps(ee, args.satellite, args.first, args.last)
        if args.export:
            tasks = export_to_drive(ee, maps, f"{args.satellite}_{args.first}_{args.last}", args.pixel)
            print(f"Started {len(tasks)} exports to the folder 'qattara' in your Google Drive.")
        else:
            for path in save_previews(ee, maps, args.out / "maps"):
                print(f"Saved {path}")


@contextlib.contextmanager
def _earth_engine_errors():
    """Earth Engine's own error is a plain Exception. Give it a kind that `main` shows as a message."""
    import ee

    try:
        yield
    except ee.EEException as error:
        raise RuntimeError(f"Earth Engine: {error}") from error


def step_workbook(args) -> None:
    table = weather.from_old_workbook(args.workbook)
    weather.write(table, args.data)
    print(f"Saved {len(table)} days in {args.data}")


def step_publish(args) -> None:
    scores = _read_scores(args.out / "scores.json")
    publish.update_readme(README, scores)  # first, because it stops when the README has no place for them
    forecast.write_json(scores, PUBLISHED_SCORES)
    print(f"Updated {PUBLISHED_SCORES} and the table in {README}")


def step_compare(args) -> None:
    new = _read_scores(args.out / "scores.json")
    differences = publish.differences(new, _read_scores(PUBLISHED_SCORES, made_by="publish"))
    if differences:
        raise SystemExit("The scores differ from the published ones:\n  " + "\n  ".join(differences))
    print("The scores are the same as the published ones.")


def _read_scores(path: Path, made_by: str = "model") -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python -m qattara {made_by}")
    return json.loads(path.read_text(encoding="utf-8"))


def make_parser() -> argparse.ArgumentParser:
    about = "Weather and maps of the Qattara Depression"
    parser = argparse.ArgumentParser(prog="python -m qattara", description=about)
    steps = parser.add_subparsers(dest="step", required=True, metavar="step")

    def add(name, action, text):
        step = steps.add_parser(name, help=text, description=text)
        step.set_defaults(action=action)
        step.add_argument("--data", type=Path, default=DATA_FILE, help="daily weather table")
        step.add_argument("--out", type=Path, default=OUTPUTS, help="folder for the results")
        return step

    add("all", step_all, "Train, score and write the report. Needs no sign-in.")
    add("model", step_model, "Train the forests and score them on the last 12 months.")
    add("report", step_report, "Write the Excel report from the saved scores.")
    add("forecast", step_forecast, "Forecast the first days after the table, with the saved models.")
    add("publish", step_publish, "Copy the scores to results/ and into the README.")
    add("compare", step_compare, "Check that the scores equal the published ones.")
    step = add("import-workbook", step_workbook, "Rebuild the data file from the workbook of 2024.")
    step.add_argument("workbook", type=Path)
    for name, action, text in (
        ("fetch", step_fetch, "Download the weather from Earth Engine. Needs a sign-in."),
        ("maps", step_maps, "Make the NDVI, NDWI and height maps. Needs a sign-in."),
    ):
        step = add(name, action, text)
        step.add_argument("--project", help="your Google Cloud project with Earth Engine")
        first = FIRST_DAY if name == "fetch" else LAST_DAY.replace(year=LAST_DAY.year - 1)
        step.add_argument("--first", type=date.fromisoformat, default=first, help="first day")
        step.add_argument("--last", type=date.fromisoformat, default=LAST_DAY, help="last day")
        if name == "fetch":
            step.add_argument("--threads", type=int, default=4, help="downloads at the same time")
            step.add_argument("--refresh", action="store_true", help="download saved years again")
            step.add_argument("--cache", type=Path, default=CACHE, help="folder for downloaded years")
        else:
            step.add_argument("--satellite", choices=("landsat", "sentinel"), default="landsat")
            step.add_argument("--export", action="store_true", help="write GeoTIFF files to Google Drive")
            step.add_argument("--pixel", type=int, default=30, help="size of an exported pixel in metres")
    return parser


def main(arguments: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")  # so ° and ² survive on every Windows console
    args = make_parser().parse_args(arguments)
    try:
        args.action(args)
    except (weather.WeatherError, OSError, RuntimeError) as error:
        raise SystemExit(f"Stopped: {error}") from error


if __name__ == "__main__":
    main()
