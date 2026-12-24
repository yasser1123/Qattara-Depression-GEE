"""Maps of the whole depression: plants (NDVI), water (NDWI) and height.

NDVI = (near infrared - red) / (near infrared + red)      high where plants grow
NDWI = (green - near infrared) / (green + near infrared)  high over open water (McFeeters, 1996)

Cloudy pixels are removed from every picture first. Then each pixel of the map is the middle value
(median) of all clear days in the period, so one bad day cannot change it.
"""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .config import EAST, NORTH, SOUTH, WEST

HEIGHT_DATASET = "USGS/SRTMGL1_003"
CLOUD_SCORE_DATASET = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CLEAR_FROM = 0.60  # Google's page for Cloud Score+ suggests 0.50 to 0.65

# QA_PIXEL bits of Landsat Collection 2: 0 no data, 1 near a cloud, 2 cirrus, 3 cloud, 4 cloud shadow
LANDSAT_BAD_BITS = 0b11111

GRID = "EPSG:32635"  # UTM zone 35 north, so 30 m on the map is 30 m on the ground


@dataclass(frozen=True)
class Satellite:
    collection: str
    green: str
    red: str
    near_infrared: str
    scale: float  # share of light reflected = stored number * scale + offset
    offset: float


SATELLITES = {
    "landsat": Satellite("LANDSAT/LC08/C02/T1_L2", "SR_B3", "SR_B4", "SR_B5", 2.75e-05, -0.2),
    "sentinel": Satellite("COPERNICUS/S2_SR_HARMONIZED", "B3", "B4", "B8", 0.0001, 0.0),
}

# Colours for the preview pictures. The floor of the depression is 133 m below the sea.
LOOKS = {
    "ndvi": {"min": 0.0, "max": 0.5, "palette": ["#c9b48a", "#f4ecd8", "#7fb069", "#1b5e20"]},
    "ndwi": {"min": -0.4, "max": 0.4, "palette": ["#c9b48a", "#f4ecd8", "#6baed6", "#08306b"]},
    "height": {"min": -133, "max": 250, "palette": ["#08306b", "#6baed6", "#f4ecd8", "#c9a36a", "#6b4226"]},
}


def region(ee):
    """The rectangle around the depression.

    Without geodesic=False its northern side would follow the shortest way over the globe, which
    runs up to 770 m north of the straight line on the map.
    """
    return ee.Geometry.Rectangle([WEST, SOUTH, EAST, NORTH], geodesic=False)


def without_clouds(ee, satellite: Satellite, first: date, last: date):
    """All pictures of the period over the region, with cloudy pixels removed."""
    after_last = last + timedelta(days=1)  # filterDate leaves out its end
    pictures = (
        ee.ImageCollection(satellite.collection)
        .filterBounds(region(ee))
        .filterDate(first.isoformat(), after_last.isoformat())
    )
    if satellite.collection.startswith("LANDSAT"):
        return pictures.map(
            lambda picture: picture.updateMask(picture.select("QA_PIXEL").bitwiseAnd(LANDSAT_BAD_BITS).eq(0))
        )
    # Sentinel-2's own cloud band (QA60) is empty from January 2022 to February 2024, so the clear
    # share of each pixel comes from Google's Cloud Score+ instead.
    return pictures.linkCollection(ee.ImageCollection(CLOUD_SCORE_DATASET), ["cs_cdf"]).map(
        lambda picture: picture.updateMask(picture.select("cs_cdf").gte(CLEAR_FROM))
    )


def index_map(ee, satellite: Satellite, first: date, last: date, high: str, low: str, name: str):
    """(high - low) / (high + low) of each clear picture, then the middle value of every pixel."""

    def one_picture(picture):
        light = picture.select([high, low]).multiply(satellite.scale).add(satellite.offset)
        # Over dark water the correction for the air can leave slightly less than zero light, and
        # normalizedDifference hides every pixel with a negative value: the water would disappear.
        return light.max(0).normalizedDifference([high, low]).rename(name)

    clear = without_clouds(ee, satellite, first, last)
    return clear.map(one_picture).median().clip(region(ee)).toFloat()


def make_maps(ee, satellite_name: str, first: date, last: date) -> dict:
    """The three maps, as Earth Engine pictures that are computed on the server."""
    satellite = SATELLITES[satellite_name]
    near_infrared, red, green = satellite.near_infrared, satellite.red, satellite.green
    return {
        "ndvi": index_map(ee, satellite, first, last, near_infrared, red, "NDVI"),
        "ndwi": index_map(ee, satellite, first, last, green, near_infrared, "NDWI"),
        "height": ee.Image(HEIGHT_DATASET).select("elevation").clip(region(ee)).toFloat(),
    }


def export_to_drive(ee, maps: dict, label: str, pixel_m: int = 30) -> list:
    """Ask the server to write each map of the whole region as a GeoTIFF in the user's Google Drive."""
    tasks = []
    for name, picture in maps.items():
        task = ee.batch.Export.image.toDrive(
            image=picture,
            description=f"qattara_{name}_{label}",
            folder="qattara",
            region=region(ee),
            scale=pixel_m,
            crs=GRID,
            maxPixels=1_000_000_000,
            fileFormat="GeoTIFF",
        )
        task.start()
        tasks.append(task)
    return tasks


def save_previews(
    ee,
    maps: dict,
    folder: Path,
    width: int = 900,
    download: Callable[[str], bytes] = lambda url: urllib.request.urlopen(url, timeout=300).read(),
) -> list[Path]:
    """Save a small coloured picture of each map."""
    folder.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, picture in maps.items():
        url = picture.getThumbURL({"region": region(ee), "dimensions": width, "format": "png", **LOOKS[name]})
        path = folder / f"{name}.png"
        path.write_bytes(download(url))
        saved.append(path)
    return saved
