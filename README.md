# Qattara Depression GEE Project 🌍

Weather and satellite maps of the **Qattara Depression** in Egypt, one of the lowest places in Africa. The project downloads daily weather from Google Earth Engine, tests how well a random forest can forecast it, and writes an Excel report.

You can rebuild the whole study from this repository without a Google account:

```sh
git clone https://github.com/yasser1123/Qattara-Depression-GEE.git
cd Qattara-Depression-GEE
pip install -r requirements.txt
python -m qattara all
```

It takes about a minute with Python 3.12. The results are in `outputs/`: `qattara_report.xlsx`, `scores.json`, every forecast of the test year in `test_year.csv`, and the trained models.

## Can the weather be forecast from its own past? 📈

One day ahead, a little. A week ahead, or for rain, no.

<!-- scores: written by `python -m qattara publish` -->

| Average error on the test year | Random forest | Same as today | Usual value for this date | Mix of both guesses | Always dry |
|---|---|---|---|---|---|
| Mean temperature, 1 day ahead | **0.87 °C** | 0.96 °C | 1.88 °C | 0.95 °C |  |
| Mean temperature, 7 days ahead | **1.76 °C** | 2.02 °C | 1.89 °C | 1.82 °C |  |
| Rain, 1 day ahead | **0.07 mm** | 0.05 mm | 0.10 mm |  | 0.03 mm |

- **Mean temperature, 1 day ahead.** The forest is wrong by 0.87 °C on average. The best simple guess is "mix of both guesses" with 0.95 °C. The forest is better: it saves 9 % of the error.
- **Mean temperature, 7 days ahead.** The forest is wrong by 1.76 °C on average. The best simple guess is "mix of both guesses" with 1.82 °C. The difference is small enough to be luck, so the forest adds nothing here.
- **Rain, 1 day ahead.** The forest is wrong by 0.07 mm on average. The best simple guess is "always dry" with 0.03 mm. The forest is worse than that guess, so it is of no use here.

Test year: 2023-12-16 to 2024-12-15, 366 days.

<!-- end of scores -->

How the score is made:

- **The last 12 months are never used for training or for choosing settings.** Settings are chosen on the three years before, in time order (`TimeSeriesSplit`). A test replaces the whole test year with nonsense and checks that the model does not notice.
- **A forecast knows only the days up to the day it is made.** A test checks that no later value can reach the inputs.
- **The forest has to beat simple guesses:** the same value as today, the usual value for this date, and a mix of both. For rain, also "always dry".
- **One year is one sample.** The test year is drawn again 5,000 times, two weeks at a time, to see whether a difference may be luck.

What limits it:

- ERA5-Land appears about a week late. This is a test on past days, not a live forecast.
- The data is one grid cell of about 11 km from a weather model corrected with observations. It is not a weather station, and it does not stand for the whole depression.
- Rain is rare here. The test year has only two days with 1 mm or more, too few to judge any rain forecast.

## What it does ✨

| Step | Command | Google sign-in |
|---|---|---|
| Train the forests and score them | `python -m qattara model` | no |
| Write the Excel report | `python -m qattara report` | no |
| Forecast the first days after the table, with the saved models | `python -m qattara forecast` | no |
| Download the weather from Earth Engine | `python -m qattara fetch --project YOUR-CLOUD-PROJECT` | yes |
| Make the NDVI, NDWI and height maps | `python -m qattara maps --project YOUR-CLOUD-PROJECT` | yes |

**Excel report.** Figures per year and per season, and the forecast next to what really happened, on the same dates and in the same unit, with Excel charts. The figures per year and season are formulas over the daily data.

**Download.** Three stages work at the same time, joined by queues: download, convert, save. The period is cut into years and four are asked for at once. Finished years stay in a local cache, passing errors are tried again, and an error in one stage stops the run instead of freezing it.

**Maps.** NDVI (plants), NDWI (water) and height for the whole depression, from Landsat 8 or Sentinel-2. Cloudy pixels are removed first. Add `--export` to write GeoTIFF files to your Google Drive.

> The download and the maps have not been run against Earth Engine since they were rewritten in December 2026. Their requests are built and checked offline with Google's own test tools.

For these two steps, sign in once with `earthengine authenticate`.

## Files 📂

```
qattara/
  weather.py     units, conversions and checks of the daily table
  fetch.py       download from Earth Engine
  features.py    inputs of the forecast, from the past only
  forecast.py    training, simple guesses and scores
  report.py      the Excel report
  maps.py        NDVI, NDWI and height
  publish.py     keeps the table above equal to results/scores.json
data/            the daily weather, with its source and licence
results/         the published scores
scripts/         timing of the download against a pretend server
tests/
```

## Tests ✅

```sh
pip install -r requirements-dev.txt
pytest
```

GitHub runs the tests on Linux and Windows, rebuilds the study from a fresh clone, and compares the new scores with the published ones. On Linux it also recalculates every formula of the report with LibreOffice.

## Data and credit

Contains modified Copernicus Climate Change Service information, 2024 (ERA5-Land). Neither the European Commission nor ECMWF is responsible for any use of it. See [data/README.md](data/README.md) for the columns, the source and the licence.
