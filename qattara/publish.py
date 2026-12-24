"""Keep the README's numbers equal to the saved scores."""

from __future__ import annotations

from pathlib import Path

from .forecast import METHODS
from .report import sentence

START, END = "<!-- scores: written by `python -m qattara publish` -->", "<!-- end of scores -->"


def scores_as_markdown(scores: dict) -> str:
    """The results table of the README."""
    lines = [
        "| Average error on the test year | " + " | ".join(METHODS.values()) + " |",
        "|---" * (len(METHODS) + 1) + "|",
    ]
    for result in scores["forecasts"].values():
        cells = []
        for method in METHODS:
            score = result["scores"].get(method)
            text = f"{score['mae']:.2f} {result['unit']}" if score else ""
            cells.append(f"**{text}**" if method == "forest" else text)
        lines.append(f"| {result['title']} | " + " | ".join(cells) + " |")
    lines.append("")
    lines += [f"- **{result['title']}.** {sentence(result)}" for result in scores["forecasts"].values()]
    tested = next(iter(scores["forecasts"].values()))["tested_on"]
    lines += ["", f"Test year: {tested['first_day']} to {tested['last_day']}, {tested['days']} days."]
    return "\n".join(lines)


def update_readme(path: Path, scores: dict) -> None:
    """Replace what stands between the two markers, and nothing else."""
    old = path.read_text(encoding="utf-8")
    if old.count(START) != 1 or old.count(END) != 1 or old.index(START) > old.index(END):
        raise RuntimeError(f"{path} needs these two lines once, in this order:\n  {START}\n  {END}")
    before, after = old.split(START)[0], old.split(END)[1]
    text = f"{before}{START}\n\n{scores_as_markdown(scores)}\n\n{END}{after}"
    path.write_text(text, encoding="utf-8", newline="\n")


def differences(new: dict, published: dict, tolerance: float = 0.0005) -> list[str]:
    """Numbers and settings that differ. Computers may round the last of the four digits differently."""
    found = []

    def walk(a, b, place):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in a.keys() | b.keys():
                walk(a.get(key), b.get(key), f"{place}.{key}" if place else key)
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for number, pair in enumerate(zip(a, b, strict=True)):
                walk(*pair, f"{place}[{number}]")
        elif isinstance(a, float) and isinstance(b, float):
            if abs(a - b) > tolerance * (100 if place.endswith("percent") else 1):
                found.append(f"{place}: {a} instead of {b}")
        elif a != b:
            found.append(f"{place}: {a} instead of {b}")

    walk(_without_versions(new), _without_versions(published), "")
    return sorted(found)


def _without_versions(scores: dict) -> dict:
    return {key: value for key, value in scores.items() if key != "made_with"}
