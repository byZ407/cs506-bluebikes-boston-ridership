from glob import glob
import pandas as pd


def clean_trips(trips):
    trips = trips.drop_duplicates(subset="ride_id" if "ride_id" in trips else None)
    trips = trips.rename(columns={"started_at": "starttime", "ended_at": "stoptime"})
    for column in ["starttime", "stoptime"]:
        trips[column] = pd.to_datetime(trips[column], format="mixed", errors="coerce")
    trips["date"] = trips.starttime.dt.strftime("%Y-%m-%d")
    return trips[trips.stoptime > trips.starttime]


def main():
    parts = []
    for path in sorted(glob("data/raw/bluebikes/trips/*.csv")):
        trips = clean_trips(pd.read_csv(path, dtype=str))
        parts.append(trips.groupby("date").size())
    daily = pd.concat(parts).groupby(level=0).sum().rename_axis("date").reset_index(name="ride_count")
    daily.to_csv("data/processed/processed_ridership.csv", index=False)
    weather = pd.read_csv("data/raw/weather/boston_weather_2022_2025.csv", skiprows=3)
    weather.columns = ["date", "temp_mean", "temp_min", "temp_max", "precip_mm", "rain_mm", "snow_cm", "wind_kmh"]
    merged = weather.merge(daily, on="date").dropna()
    merged["ride_count"] = merged.ride_count.astype(int)
    merged.to_csv("data/processed/ridership_weather.csv", index=False)


if __name__ == "__main__":
    main()
