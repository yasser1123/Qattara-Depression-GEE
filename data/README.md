# Daily weather of the Qattara Depression

`qattara_daily.csv` holds one row for each of the 2,183 days from 25 December 2018 to 15 December 2024, at 29.9888° N, 27.4997° E. No day is missing. Days run from midnight to midnight UTC.

| Column | Meaning | Unit |
|---|---|---|
| `date` | day | |
| `temperature_c` | mean air temperature 2 m above the ground | °C |
| `soil_temperature_c` | mean soil temperature, 0 to 7 cm deep | °C |
| `relative_humidity_pct` | relative humidity, from mean temperature and mean dew point | % |
| `specific_humidity_g_kg` | water vapour in the air | g/kg |
| `wind_speed_m_s` | speed of the mean wind 10 m above the ground | m/s |
| `wind_from_deg` | direction the wind comes from: 0 is north, 90 is east | ° |
| `rain_mm` | rain of the day | mm |

## Where it comes from

ERA5-Land daily aggregates (`ECMWF/ERA5_LAND/DAILY_AGGR`), downloaded through Google Earth Engine in December 2024. The 2024 scripts saved them in a workbook with rain in metres, humidity from 0 to 1 and the direction the wind goes to. This command turned that workbook into the table:

```sh
python -m qattara import-workbook real_weather_data_seasonal.xlsx
```

ERA5-Land comes from a weather model that is corrected with observations. It is not a weather station, and one value stands for a grid cell of about 11 km.

One check against the outside world: the wettest day in the table is 12 March 2020 with 41.8 mm, the day a storm flooded much of Egypt.

## Credit and licence

Contains modified Copernicus Climate Change Service information, 2024. Neither the European Commission nor ECMWF is responsible for any use of it.

Muñoz Sabater, J. (2019): ERA5-Land hourly data from 1950 to present. Copernicus Climate Change Service (C3S) Climate Data Store (CDS). [doi:10.24381/cds.e2161bac](https://doi.org/10.24381/cds.e2161bac)

The Climate Data Store offers ERA5-Land under a CC-BY licence. If you share this file, keep the credit above.
