"""Погода и модельные оценки загрязнения для Астаны из Open-Meteo.

1. Архив погоды (реанализ ERA5): температура, давление, точка росы, влажность,
   осадки, скорость и направление ветра - с июня 2018 года по вчерашний день.
2. Модельные концентрации CAMS (PM2.5, PM10, CO, NO2, SO2, O3) - с августа 2022
   года. Это расчёт атмосферной модели, а не измерения датчика.

Время в файлах - UTC, как и в архиве AirNow. Ключ API не нужен.

Запуск:  python download_openmeteo_astana.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "data" / "raw"
# Район посольства США в Астане, где стоял монитор PM2.5.
LATITUDE, LONGITUDE = 51.128, 71.428

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_VARS = ["temperature_2m", "surface_pressure", "dew_point_2m", "relative_humidity_2m",
                "precipitation", "wind_speed_10m", "wind_direction_10m"]
CAMS_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
CAMS_VARS = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone"]


def fetch(url: str, variables: list[str], start: str, end: str, extra: dict | None = None) -> pd.DataFrame:
    params = {"latitude": LATITUDE, "longitude": LONGITUDE, "start_date": start, "end_date": end,
              "hourly": ",".join(variables), "timezone": "UTC", **(extra or {})}
    full = url + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(full, timeout=120) as response:
                payload = json.load(response)
            frame = pd.DataFrame(payload["hourly"]).rename(columns={"time": "time_utc"})
            frame["time_utc"] = pd.to_datetime(frame["time_utc"])
            return frame
        except Exception as exc:  # noqa: BLE001 - сеть, повторяем
            print(f"Повтор {attempt + 1}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise SystemExit(f"Не удалось получить данные: {url}")


def by_years(url, variables, first, last, extra=None):
    parts = []
    for year in range(first.year, last.year + 1):
        start = max(first, pd.Timestamp(year, 1, 1))
        end = min(last, pd.Timestamp(year, 12, 31))
        parts.append(fetch(url, variables, str(start.date()), str(end.date()), extra))
        print(f"{variables[0]}: {year} - {len(parts[-1])} часов", flush=True)
    return pd.concat(parts, ignore_index=True).drop_duplicates("time_utc")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    yesterday = pd.Timestamp.now("UTC").tz_localize(None).normalize() - pd.Timedelta(days=1)
    weather = by_years(WEATHER_URL, WEATHER_VARS, pd.Timestamp("2018-06-01"), yesterday, {"wind_speed_unit": "ms"})
    weather.to_csv(OUT / "openmeteo_weather_astana.csv", index=False)
    cams = by_years(CAMS_URL, CAMS_VARS, pd.Timestamp("2022-08-04"), yesterday)
    cams.to_csv(OUT / "openmeteo_cams_astana.csv", index=False)
    print(f"Погода: {len(weather)} часов, CAMS: {len(cams)} часов. Папка: {OUT}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
