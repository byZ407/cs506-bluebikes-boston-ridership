import os
from urllib.request import urlretrieve
from zipfile import ZipFile

for folder in ["data/raw/bluebikes/archives", "data/raw/bluebikes/trips", "data/raw/weather"]:
    os.makedirs(folder, exist_ok=True)

for year in range(2022, 2026):
    for month in range(1, 13):
        name = f"{year}{month:02d}-bluebikes-tripdata"
        name += ".csv.zip" if name == "202511-bluebikes-tripdata" else ".zip"
        archive = f"data/raw/bluebikes/archives/{name}"
        urlretrieve(f"https://s3.amazonaws.com/hubway-data/{name}", archive)
        with ZipFile(archive) as zipped:
            zipped.extractall("data/raw/bluebikes/trips")

url = ("https://archive-api.open-meteo.com/v1/archive?latitude=42.3601&longitude=-71.0589"
       "&start_date=2022-01-01&end_date=2025-12-31&timezone=EST&models=era5"
       "&daily=temperature_2m_mean,temperature_2m_min,temperature_2m_max,precipitation_sum,rain_sum,snowfall_sum,wind_speed_10m_max"
       "&temperature_unit=celsius&wind_speed_unit=kmh&precipitation_unit=mm&format=csv")
urlretrieve(url, "data/raw/weather/boston_weather_2022_2025.csv")
