"""
01_data_collection.py
---------------------
Collects 10 complete calendar years (2016-01-01 to 2025-12-31) of daily historical
weather data for 20 globally diverse cities using the Open-Meteo Historical Weather API.

API Endpoint : https://archive-api.open-meteo.com/v1/archive
Data Source  : Open-Meteo Historical Weather API (ERA5 / IFS / ERA5-Land reanalysis)
Attribution  : Weather data by Open-Meteo.com (https://open-meteo.com/) under CC BY 4.0.

Outputs:
  - data/city_coordinates.csv          : City-coordinate reference table
  - data/raw_api_responses/<city>.json : Original raw JSON responses from the API
  - data/api_metadata.json             : API parameters, daily units, and collection log
  - data/weather_raw_combined.csv      : Combined daily weather dataset (one city-date per row)
"""

import json
import os
import re
import time
from datetime import datetime, timezone

import pandas as pd
import requests

API_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2016-01-01"
END_DATE = "2025-12-31"

DAILY_VARIABLES = [
    "weather_code",
    "temperature_2m_mean",
    "temperature_2m_max",
    "temperature_2m_min",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "wind_speed_10m_max",
    "wind_gusts_10m_max",
    "wind_direction_10m_dominant",
    "cloud_cover_mean",
    "surface_pressure_mean",
    "sunshine_duration",
    "daylight_duration",
    "shortwave_radiation_sum",
]

CITIES = [
    {"city": "New York", "country": "United States", "continent": "North America", "climate_zone": "Humid Subtropical", "latitude": 40.7128, "longitude": -74.0060},
    {"city": "Los Angeles", "country": "United States", "continent": "North America", "climate_zone": "Mediterranean", "latitude": 34.0522, "longitude": -118.2437},
    {"city": "Toronto", "country": "Canada", "continent": "North America", "climate_zone": "Humid Continental", "latitude": 43.6532, "longitude": -79.3832},
    {"city": "Mexico City", "country": "Mexico", "continent": "North America", "climate_zone": "Subtropical Highland", "latitude": 19.4326, "longitude": -99.1332},
    {"city": "Sao Paulo", "country": "Brazil", "continent": "South America", "climate_zone": "Humid Subtropical", "latitude": -23.5505, "longitude": -46.6333},
    {"city": "Buenos Aires", "country": "Argentina", "continent": "South America", "climate_zone": "Humid Subtropical", "latitude": -34.6037, "longitude": -58.3816},
    {"city": "London", "country": "United Kingdom", "continent": "Europe", "climate_zone": "Temperate Oceanic", "latitude": 51.5074, "longitude": -0.1278},
    {"city": "Madrid", "country": "Spain", "continent": "Europe", "climate_zone": "Mediterranean", "latitude": 40.4168, "longitude": -3.7038},
    {"city": "Reykjavik", "country": "Iceland", "continent": "Europe", "climate_zone": "Subpolar Oceanic", "latitude": 64.1466, "longitude": -21.9426},
    {"city": "Moscow", "country": "Russia", "continent": "Europe", "climate_zone": "Humid Continental", "latitude": 55.7558, "longitude": 37.6173},
    {"city": "Cairo", "country": "Egypt", "continent": "Africa", "climate_zone": "Hot Desert", "latitude": 30.0444, "longitude": 31.2357},
    {"city": "Lagos", "country": "Nigeria", "continent": "Africa", "climate_zone": "Tropical Savanna", "latitude": 6.5244, "longitude": 3.3792},
    {"city": "Cape Town", "country": "South Africa", "continent": "Africa", "climate_zone": "Mediterranean", "latitude": -33.9249, "longitude": 18.4241},
    {"city": "Nairobi", "country": "Kenya", "continent": "Africa", "climate_zone": "Subtropical Highland", "latitude": -1.2921, "longitude": 36.8219},
    {"city": "Dubai", "country": "United Arab Emirates", "continent": "Asia", "climate_zone": "Hot Desert", "latitude": 25.2048, "longitude": 55.2708},
    {"city": "Karachi", "country": "Pakistan", "continent": "Asia", "climate_zone": "Hot Arid", "latitude": 24.8607, "longitude": 67.0011},
    {"city": "Mumbai", "country": "India", "continent": "Asia", "climate_zone": "Tropical Monsoon", "latitude": 19.0760, "longitude": 72.8777},
    {"city": "Tokyo", "country": "Japan", "continent": "Asia", "climate_zone": "Humid Subtropical", "latitude": 35.6762, "longitude": 139.6503},
    {"city": "Singapore", "country": "Singapore", "continent": "Asia", "climate_zone": "Tropical Rainforest", "latitude": 1.3521, "longitude": 103.8198},
    {"city": "Sydney", "country": "Australia", "continent": "Oceania", "climate_zone": "Humid Subtropical", "latitude": -33.8688, "longitude": 151.2093},
]


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def fetch_city_weather(city_info: dict, max_retries: int = 8) -> dict:
    params = {
        "latitude": city_info["latitude"],
        "longitude": city_info["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "auto",
    }
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(API_ENDPOINT, params=params, timeout=60)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 429:
                wait_s = 65
                print(f"  [429 Rate Limit] {city_info['city']}: {resp.text[:160]} — waiting {wait_s}s (attempt {attempt}/{max_retries})", flush=True)
                time.sleep(wait_s)
                continue
            print(f"  [HTTP {resp.status_code}] {city_info['city']}: {resp.text[:200]}", flush=True)
            time.sleep(10 * attempt)
        except requests.RequestException as exc:
            print(f"  [Error] {city_info['city']} attempt {attempt}/{max_retries}: {exc}", flush=True)
            time.sleep(10 * attempt)
    raise RuntimeError(f"Failed to fetch data for {city_info['city']} after {max_retries} attempts.")


def main():
    os.makedirs("data/raw_api_responses", exist_ok=True)
    expected_dates = pd.date_range(START_DATE, END_DATE, freq="D")
    expected_count = len(expected_dates)

    all_dfs = []
    coord_rows = []
    daily_units_ref = None
    collection_issues = []

    print(f"Starting Open-Meteo Historical Weather API collection ({START_DATE} to {END_DATE})")
    print(f"Expected days per city: {expected_count} | Total target: {expected_count * len(CITIES)}\n")

    for idx, city_info in enumerate(CITIES, start=1):
        slug = slugify(city_info["city"])
        raw_path = os.path.join("data", "raw_api_responses", f"{slug}.json")

        if os.path.exists(raw_path):
            with open(raw_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            print(f"[{idx:02d}/20] Loaded cached raw JSON for {city_info['city']} ({city_info['country']})")
        else:
            print(f"[{idx:02d}/20] Fetching {city_info['city']} ({city_info['country']})...", end=" ", flush=True)
            payload = fetch_city_weather(city_info)
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
            print("OK", flush=True)
            time.sleep(8.0)

        if daily_units_ref is None and "daily_units" in payload:
            daily_units_ref = payload["daily_units"]

        daily = payload.get("daily", {})
        dates = daily.get("time", [])

        # Verify array alignment
        for var in DAILY_VARIABLES:
            if var not in daily or len(daily[var]) != len(dates):
                collection_issues.append(f"{city_info['city']}: variable {var} length mismatch or missing")

        city_df = pd.DataFrame(daily)
        city_df.rename(columns={"time": "date"}, inplace=True)
        city_df.insert(0, "longitude", city_info["longitude"])
        city_df.insert(0, "latitude", city_info["latitude"])
        city_df.insert(0, "climate_zone", city_info["climate_zone"])
        city_df.insert(0, "continent", city_info["continent"])
        city_df.insert(0, "country", city_info["country"])
        city_df.insert(0, "city", city_info["city"])

        missing_dates = set(expected_dates.strftime("%Y-%m-%d")) - set(dates)
        if missing_dates:
            collection_issues.append(f"{city_info['city']}: {len(missing_dates)} missing dates")

        coord_rows.append(
            {
                "city": city_info["city"],
                "country": city_info["country"],
                "continent": city_info["continent"],
                "climate_zone": city_info["climate_zone"],
                "latitude": city_info["latitude"],
                "longitude": city_info["longitude"],
                "api_grid_latitude": payload.get("latitude"),
                "api_grid_longitude": payload.get("longitude"),
                "elevation_m": payload.get("elevation"),
                "timezone": payload.get("timezone"),
                "records_returned": len(city_df),
                "missing_dates_count": len(missing_dates),
            }
        )
        all_dfs.append(city_df)

    combined_df = pd.concat(all_dfs, ignore_index=True)
    combined_df.to_csv("data/weather_raw_combined.csv", index=False)

    coord_df = pd.DataFrame(coord_rows)
    coord_df.to_csv("data/city_coordinates.csv", index=False)

    metadata = {
        "api_endpoint": API_ENDPOINT,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "timezone_param": "auto",
        "daily_variables": DAILY_VARIABLES,
        "daily_units": daily_units_ref,
        "cities_count": len(CITIES),
        "expected_days_per_city": expected_count,
        "total_records_returned": int(len(combined_df)),
        "collection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "issues_reported": collection_issues,
        "attribution": "Weather data by Open-Meteo.com (Historical Weather API, ERA5/IFS reanalysis) under CC BY 4.0.",
    }
    with open("data/api_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("\n=== Collection Complete ===")
    print(f"Total records returned : {len(combined_df):,}")
    print(f"Total columns          : {combined_df.shape[1]}")
    print(f"Issues reported        : {len(collection_issues)}")
    if collection_issues:
        for issue in collection_issues:
            print("  -", issue)
    print("Saved:")
    print("  - data/city_coordinates.csv")
    print("  - data/weather_raw_combined.csv")
    print("  - data/api_metadata.json")
    print("  - data/raw_api_responses/*.json")


if __name__ == "__main__":
    main()
