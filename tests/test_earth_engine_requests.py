"""What is sent to Google Earth Engine, checked without a sign-in and without a network.

The `ee` library can build a request on its own. Two kinds of checks follow: what stands in the
request, and what the request gives for a few invented pixels. For the second kind, `calculate`
follows the request step by step, with the rules from the documentation of each function.
"""

import io
import json
import statistics
from datetime import date

import ee
import pytest
from ee.apitestcase import ApiTestCase

from qattara import maps, weather
from qattara.__main__ import main
from qattara.config import EAST, LATITUDE, LONGITUDE, NORTH, SOUTH, WEST
from qattara.fetch import BANDS, EarthEngine, SignInError, download

FIRST, LAST = date(2024, 1, 1), date(2024, 1, 31)
LANDSAT, SENTINEL = "LANDSAT/LC08/C02/T1_L2", "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
REGION = [WEST, SOUTH, EAST, NORTH]


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """The `ee` library with its own list of functions. Everything is put back after each test."""
    # ApiTestCase replaces this function and forgets to put it back, so pytest does.
    monkeypatch.setattr(ee.data, "_install_cloud_api_resource", lambda: None)
    case = ApiTestCase()
    case.setUp()
    monkeypatch.setattr(ee, "Initialize", lambda **options: None)
    yield
    case.tearDown()


# --- reading a request ---


def steps(thing) -> dict:
    """The request as nested steps: {"function": name, its arguments ...}."""
    graph = json.loads(thing.serialize(for_cloud_api=True))
    values = graph["values"]

    def read(node):
        ((kind, content),) = node.items()
        if kind == "valueReference":
            return read(values[content])
        if kind == "constantValue":
            return content
        if kind == "arrayValue":
            return [read(item) for item in content["values"]]
        if kind == "dictionaryValue":
            return {key: read(item) for key, item in content["values"].items()}
        if kind == "argumentReference":
            return {"variable": content}
        if kind == "functionDefinitionValue":
            return {"names": content["argumentNames"], "body": read(values[content["body"]])}
        assert kind == "functionInvocationValue", kind
        return {"function": content["functionName"]} | {
            name: read(item) for name, item in content["arguments"].items()
        }

    return read(values[graph["result"]])


def find(node, function: str) -> list[dict]:
    """Every use of a function in a request, from the outside to the inside."""
    if isinstance(node, list):
        return [hit for item in node for hit in find(item, function)]
    if not isinstance(node, dict):
        return []
    here = [node] if node.get("function") == function else []
    return here + [hit for item in node.values() for hit in find(item, function)]


def days_asked(request) -> tuple[str, str]:
    (period,) = find(request, "DateRange")
    return period["start"], period["end"]


def rectangle(region) -> list[float]:
    """West, south, east and north of a rectangle with straight sides. Anything else is an error."""
    assert region["function"] == "GeometryConstructors.Rectangle"
    assert region["geodesic"] is False  # else the northern side bends about 770 m to the north
    return region["coordinates"]


# --- calculating a request ---


def calculate(node, collections: dict, variables: dict | None = None):
    """Work out a request for one pixel.

    A picture is {band: value}, and None stands for a masked pixel. A collection is a list of them.
    """
    variables = variables or {}

    def value(name):
        return calculate(node[name], collections, variables)

    def each(picture, change):
        return {band: None if v is None else change(v) for band, v in picture.items()}

    def pair(change):
        left, right = value("image1"), value("image2")
        if set(right) == {"constant"}:
            return each(left, lambda v: change(v, right["constant"]))
        assert len(left) == len(right) == 1
        ((band, a),), (b,) = left.items(), right.values()
        return {band: None if a is None or b is None else change(a, b)}

    if not isinstance(node, dict):
        return node
    if "variable" in node:
        return variables[node["variable"]]
    match node["function"]:
        case "ImageCollection.load":
            return collections[node["id"]]
        case "Collection.filter":
            return value("collection")
        case "Collection.map":
            (name,), body = node["baseAlgorithm"]["names"], node["baseAlgorithm"]["body"]
            return [calculate(body, collections, {name: picture}) for picture in value("collection")]
        case "Image.linkCollection":
            picture = value("input")
            partner = next(p for p in value("imageCollection") if p["index"] == picture["index"])
            return picture | {band: partner[band] for band in node["linkedBands"]}
        case "Image.select":
            picture = value("input")
            return {band: picture[band] for band in node["bandSelectors"]}
        case "Image.constant":
            return {"constant": node["value"]}
        case "Image.multiply":
            return pair(lambda a, b: a * b)
        case "Image.add":
            return pair(lambda a, b: a + b)
        case "Image.max":
            return pair(max)
        case "Image.bitwiseAnd":
            return pair(lambda a, b: a & b)
        case "Image.eq":
            return pair(lambda a, b: int(a == b))
        case "Image.gte":
            return pair(lambda a, b: int(a >= b))
        case "Image.updateMask":
            (mask,) = value("mask").values()
            return {band: v if mask else None for band, v in value("image").items()}
        case "Image.normalizedDifference":
            first, second = (value("input")[band] for band in node["bandNames"])
            # "a negative pixel value in either input band will cause the output pixel to be masked"
            usable = first is not None and second is not None and first >= 0 and second >= 0
            return {"nd": (first - second) / (first + second) if usable else None}
        case "Image.rename":
            return dict(zip(node["names"], value("input").values(), strict=True))
        case "reduce.median":
            pictures = value("collection")
            seen = {band: [p[band] for p in pictures if p[band] is not None] for band in pictures[0]}
            return {band: statistics.median(v) if v else None for band, v in seen.items()}
        case "Image.clip":
            return value("input")
        case "Image.toFloat":
            return value("value")
    raise AssertionError(f"{node['function']} is new here: add its rule from the documentation")


def landsat(green=0.1, red=0.1, near_infrared=0.1, quality=0) -> dict:
    """A pixel as Landsat stores it. Reflectance = stored number * 0.0000275 - 0.2."""
    light = {"SR_B3": green, "SR_B4": red, "SR_B5": near_infrared}
    return {band: (share + 0.2) / 0.0000275 for band, share in light.items()} | {"QA_PIXEL": quality}


def sentinel(green=0.1, red=0.1, near_infrared=0.1, clear=1.0, index="a") -> tuple[dict, dict]:
    """A pixel as Sentinel-2 stores it, and its partner in the collection with the clear share."""
    light = {"B3": green * 10000, "B4": red * 10000, "B8": near_infrared * 10000}
    return light | {"index": index}, {"cs_cdf": clear, "index": index}


def index_of(name: str, satellite: str, pixels: list) -> float | None:
    """The value of the NDVI or NDWI map for one pixel, seen on several days."""
    collections = {LANDSAT: pixels}
    if satellite == "sentinel":
        pictures, scores = zip(*pixels, strict=True)
        collections = {SENTINEL: list(pictures), CLOUD_SCORE: list(scores)}
    request = steps(maps.make_maps(ee, satellite, FIRST, LAST)[name])
    result = calculate(request, collections)
    assert set(result) == {name.upper()}
    return result[name.upper()]


PIXEL = {"landsat": landsat, "sentinel": sentinel}


# --- weather ---


def test_the_weather_request_asks_for_the_right_things():
    request = steps(EarthEngine("any-project").request(FIRST, LAST))
    assert request["function"] == "ImageCollection.getRegion"
    assert request["geometry"]["function"] == "GeometryConstructors.Point"
    assert request["geometry"]["coordinates"] == [LONGITUDE, LATITUDE]  # x before y
    assert request["scale"] < 11_000  # smaller than a cell of ERA5-Land, so one cell answers
    assert [step["id"] for step in find(request, "ImageCollection.load")] == ["ECMWF/ERA5_LAND/DAILY_AGGR"]
    (select,) = find(request, "Image.select")
    assert select["bandSelectors"] == list(BANDS)


def test_the_weather_request_includes_the_last_day():
    """Earth Engine leaves out the end of a period, so the end is the day after."""
    assert days_asked(steps(EarthEngine("any").request(FIRST, LAST))) == ("2024-01-01", "2024-02-01")
    new_year = EarthEngine("any").request(date(2023, 1, 1), date(2023, 12, 31))
    assert days_asked(steps(new_year)) == ("2023-01-01", "2024-01-01")


def region_answer(days: int, **changes) -> list[list]:
    """What getRegion returns: a list of rows, with the headings in the first."""
    values = dict.fromkeys(BANDS, 280.0) | {"surface_pressure": 101000.0, "total_precipitation_sum": 0.002}
    values |= changes
    start = 1704067200000  # 1 January 2024
    rows = [["id", "longitude", "latitude", "time", *BANDS]]
    for day in range(days):
        rows.append([str(day), 27.5, 29.99, start + 86_400_000 * day, *(values[band] for band in BANDS)])
    return rows


def test_the_answer_becomes_the_weather_table(monkeypatch, tmp_path):
    values = {"temperature_2m": 290.15, "u_component_of_wind_10m": 0.0, "v_component_of_wind_10m": -4.0}
    monkeypatch.setattr(ee.data, "computeValue", lambda request: region_answer(31, **values))
    table = download(EarthEngine("any"), FIRST, LAST, tmp_path)
    assert len(table) == 31
    assert set(table["temperature_c"]) == {17.0}
    assert set(table["rain_mm"]) == {2.0}
    assert set(table["wind_from_deg"]) == {0.0}


@pytest.mark.parametrize("missing", [slice(3, 4), slice(1, None)], ids=["one day", "every day"])
def test_an_answer_with_none_is_refused_by_name(monkeypatch, tmp_path, missing):
    rows = region_answer(31)
    column = rows[0].index("temperature_2m")
    for row in rows[missing]:
        row[column] = None
    monkeypatch.setattr(ee.data, "computeValue", lambda request: rows)
    with pytest.raises(weather.WeatherError, match=r"temperature_c on 2024-01-0\d is nan"):
        download(EarthEngine("any"), FIRST, LAST, tmp_path)


def test_a_refused_sign_in_says_what_to_do(monkeypatch):
    def refuse(**options):
        raise ee.EEException("Please authorize access to your Earth Engine account")

    monkeypatch.setattr(ee, "Initialize", refuse)
    with pytest.raises(SignInError, match="earthengine authenticate"):
        EarthEngine("any")


# --- maps ---


@pytest.mark.parametrize("satellite", ["landsat", "sentinel"])
def test_the_indexes_use_the_right_bands(satellite):
    """Each band has another value here, so any mix-up of bands gives another result."""
    pixel = PIXEL[satellite](green=0.08, red=0.05, near_infrared=0.35)
    assert index_of("ndvi", satellite, [pixel]) == pytest.approx((0.35 - 0.05) / (0.35 + 0.05))
    assert index_of("ndwi", satellite, [pixel]) == pytest.approx((0.08 - 0.35) / (0.08 + 0.35))


@pytest.mark.parametrize("bit", range(5), ids=["no data", "near a cloud", "cirrus", "cloud", "shadow"])
def test_landsat_pixels_under_a_cloud_do_not_count(bit):
    clear, cloudy = landsat(red=0.05, near_infrared=0.35), landsat(red=0.6, near_infrared=0.6)
    cloudy["QA_PIXEL"] = 1 << bit
    clear["QA_PIXEL"] = 1 << 6  # the bit that says "clear"
    assert index_of("ndvi", "landsat", [clear, cloudy, cloudy]) == pytest.approx(0.75)
    assert index_of("ndvi", "landsat", [cloudy]) is None


def test_sentinel_pixels_under_a_cloud_do_not_count():
    clear = sentinel(red=0.05, near_infrared=0.35, clear=0.6, index="clear")
    cloudy = [sentinel(red=0.6, near_infrared=0.6, clear=0.59, index=f"cloudy {n}") for n in (1, 2)]
    assert index_of("ndvi", "sentinel", [*cloudy, clear]) == pytest.approx(0.75)


@pytest.mark.parametrize("satellite", ["landsat", "sentinel"])
@pytest.mark.parametrize("name", ["ndvi", "ndwi"])
def test_clouds_are_removed_before_the_index(satellite, name):
    request = steps(maps.make_maps(ee, satellite, FIRST, LAST)[name])
    outer = next(
        step
        for step in find(request, "Collection.map")
        if find(step["baseAlgorithm"]["body"], "Image.rename")
    )
    assert find(outer["collection"], "Image.updateMask")
    assert not find(outer["baseAlgorithm"]["body"], "Image.updateMask")


def test_dark_water_stays_on_the_map():
    """Dark water reflects almost no infrared, and Landsat often stores a little less than zero.

    normalizedDifference hides pixels with a negative value. The water map would lose its water.
    """
    water = landsat(green=0.03, red=0.02, near_infrared=-0.004)
    assert index_of("ndwi", "landsat", [water]) == pytest.approx(1)
    assert index_of("ndvi", "landsat", [water]) == pytest.approx(-1)


@pytest.mark.parametrize(("satellite", "collection"), [("landsat", LANDSAT), ("sentinel", SENTINEL)])
def test_the_pictures_come_from_the_right_place_and_time(satellite, collection):
    for name in ("ndvi", "ndwi"):
        request = steps(maps.make_maps(ee, satellite, FIRST, LAST)[name])
        assert collection in {step["id"] for step in find(request, "ImageCollection.load")}
        assert days_asked(request) == ("2024-01-01", "2024-02-01")
        (place,) = find(request, "Filter.intersects")
        assert rectangle(place["rightValue"]["geometry"]) == REGION


def test_height_comes_from_the_radar_mission():
    request = steps(maps.make_maps(ee, "landsat", FIRST, LAST)["height"])
    assert [step["id"] for step in find(request, "Image.load")] == ["USGS/SRTMGL1_003"]
    assert find(request, "Image.select")[0]["bandSelectors"] == ["elevation"]


# --- what leaves the server ---


@pytest.fixture
def exported(monkeypatch) -> list[dict]:
    """Collects the exports instead of starting them."""
    exports = []

    def export(request_id, config):
        exports.append(config)
        return {"name": "projects/any/operations/1"}

    monkeypatch.setattr(ee.data, "exportImage", export)
    return exports


@pytest.mark.parametrize("satellite", ["landsat", "sentinel"])
def test_the_whole_region_is_exported_and_not_a_point(exported, satellite):
    """The 2025 script exported a single point."""
    maps.export_to_drive(ee, maps.make_maps(ee, satellite, FIRST, LAST), "test", pixel_m=30)
    assert [export["description"] for export in exported] == [
        "qattara_ndvi_test",
        "qattara_ndwi_test",
        "qattara_height_test",
    ]
    for export in exported:
        request = steps(export["expression"])
        assert request["function"] == "Image.clipToBoundsAndScale"
        assert rectangle(request["geometry"]) == REGION
        assert request["scale"] == 30
        assert [step["crs"] for step in find(request, "Projection")] == ["EPSG:32635"]
        assert find(request, "GeometryConstructors.Point") == []
        # 262 km x 204 km at 30 m are 60 million pixels, and the limit has to allow them
        assert int(export["maxPixels"]["value"]) > 60_000_000


def test_previews_are_coloured_pictures_of_the_region(monkeypatch, tmp_path):
    asked = []

    def thumb(params):
        asked.append(params)
        return {"thumbid": f"thumb-{len(asked)}", "token": ""}

    monkeypatch.setattr(ee.data, "getThumbId", thumb)
    three = maps.make_maps(ee, "landsat", FIRST, LAST)
    saved = maps.save_previews(ee, three, tmp_path / "maps", width=700, download=lambda url: url.encode())
    assert [path.name for path in saved] == ["ndvi.png", "ndwi.png", "height.png"]
    assert b"thumb-1" in saved[0].read_bytes()
    for name, params in zip(three, asked, strict=True):
        assert params["format"] == "png"
        (colours,) = find(steps(params["image"]), "Image.visualize")
        assert (colours["min"], colours["max"]) == (maps.LOOKS[name]["min"], maps.LOOKS[name]["max"])
        (cut,) = find(steps(params["image"]), "Image.clipToBoundsAndScale")
        assert cut["maxDimension"] == 700
        assert rectangle(cut["geometry"]) == REGION


def test_the_maps_command(exported, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(ee.data, "getThumbId", lambda params: {"thumbid": "any", "token": ""})
    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: io.BytesIO(b"a picture"))
    main(["maps", "--project", "any", "--out", str(tmp_path)])
    assert sorted(path.name for path in (tmp_path / "maps").iterdir()) == [
        "height.png",
        "ndvi.png",
        "ndwi.png",
    ]
    assert exported == []
    main(["maps", "--project", "any", "--out", str(tmp_path), "--export", "--satellite", "sentinel"])
    assert len(exported) == 3
    assert "Started 3 exports" in capsys.readouterr().out
