"""Сборка единого почасового датасета Астаны.

Объединяет:
* измеренный PM2.5 монитора посольства США (архив AirNow, data/raw/airnow);
* погоду ERA5 из Open-Meteo (data/raw/openmeteo_weather_astana.csv);
* модельные оценки CAMS (data/raw/openmeteo_cams_astana.csv), доступные с 08.2022.

Результат: data/astana_hourly.csv (одна строка = один час, время UTC и местное)
и data/dataset_summary.json с описанием покрытия и пропусков.

Запуск:  python build_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
OUT = BASE / "data"
LOCAL_ZONE = "Asia/Almaty"  # Астана: UTC+6 до 01.03.2024, затем UTC+5

WEATHER_NAMES = {"temperature_2m": "TEMP", "surface_pressure": "PRES", "dew_point_2m": "DEWP",
                 "relative_humidity_2m": "RH", "precipitation": "RAIN", "wind_speed_10m": "WSPM",
                 "wind_direction_10m": "WDIR"}
CAMS_NAMES = {"pm2_5": "CAMS_PM2.5", "pm10": "CAMS_PM10", "carbon_monoxide": "CAMS_CO",
              "nitrogen_dioxide": "CAMS_NO2", "sulphur_dioxide": "CAMS_SO2", "ozone": "CAMS_O3"}


def read_airnow() -> pd.Series:
    columns = ["date", "time", "aqsid", "site", "gmt_offset", "parameter", "units", "value", "source"]
    frames = []
    for path in sorted((RAW / "airnow").glob("astana_*.psv")):
        if path.stat().st_size == 0:
            continue
        frames.append(pd.read_csv(path, sep="|", names=columns, dtype=str, encoding="utf-8"))
    if not frames:
        raise SystemExit("Нет файлов AirNow. Сначала запустите download_airnow_astana.py")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[raw["parameter"] == "PM2.5"]
    stamp = pd.to_datetime(raw["date"] + " " + raw["time"], format="%m/%d/%y %H:%M")
    values = pd.to_numeric(raw["value"], errors="coerce")
    series = pd.Series(values.to_numpy(), index=stamp, name="PM2.5")
    series = series[~series.index.duplicated(keep="last")].sort_index()
    # Прибор допускает небольшие отрицательные показания около нуля: их обнуляем.
    # Коды ошибок (-999 и подобные) и неправдоподобные выбросы считаем пропусками.
    series = series.where((series > -15) & (series < 1500))
    return series.clip(lower=0)


def main() -> None:
    pm = read_airnow()
    weather = pd.read_csv(RAW / "openmeteo_weather_astana.csv", parse_dates=["time_utc"]).set_index("time_utc")
    weather = weather.rename(columns=WEATHER_NAMES)
    cams = pd.read_csv(RAW / "openmeteo_cams_astana.csv", parse_dates=["time_utc"]).set_index("time_utc")
    cams = cams.rename(columns=CAMS_NAMES)

    index = pd.date_range(weather.index.min(), weather.index.max(), freq="h", name="time_utc")
    data = pd.DataFrame(index=index).join(pm).join(weather).join(cams)
    local = data.index.tz_localize("UTC").tz_convert(LOCAL_ZONE).tz_localize(None)
    data.insert(0, "time_local", local)
    data.to_csv(OUT / "astana_hourly.csv", encoding="utf-8-sig")

    measured = data["PM2.5"].dropna()
    span = data.loc[measured.index.min():measured.index.max(), "PM2.5"]
    by_year = span.groupby(span.index.year).agg(hours="size", observed="count", mean="mean", median="median",
                                                p95=lambda s: s.quantile(.95), max="max")
    by_year["coverage_pct"] = (by_year["observed"] / by_year["hours"] * 100).round(1)
    gaps = span.isna()
    runs = gaps.ne(gaps.shift()).cumsum()[gaps]
    longest = runs.groupby(runs).agg(start=lambda s: s.index[0], hours="size").sort_values("hours", ascending=False)
    both = data[["PM2.5", "CAMS_PM2.5"]].dropna()
    summary = {
        "rows": int(len(data)),
        "period_utc": [str(data.index.min()), str(data.index.max())],
        "measured_pm25": {
            "source": "AirNow, монитор посольства США в Астане (KAZ010001)",
            "first": str(measured.index.min()), "last": str(measured.index.max()),
            "observed_hours": int(len(measured)),
            "coverage_inside_period_pct": round(float(span.notna().mean() * 100), 1),
            "mean": round(float(measured.mean()), 2), "median": float(measured.median()),
            "p95": float(measured.quantile(.95)), "max": float(measured.max()),
        },
        "by_year": json.loads(by_year.round(2).to_json(orient="index")),
        "longest_gaps": [{"start": str(r.start), "hours": int(r.hours)} for r in longest.head(8).itertuples()],
        "cams_vs_measured": {
            "common_hours": int(len(both)),
            "correlation": round(float(both.corr().iloc[0, 1]), 3) if len(both) > 10 else None,
            "measured_mean": round(float(both["PM2.5"].mean()), 2) if len(both) else None,
            "cams_mean": round(float(both["CAMS_PM2.5"].mean()), 2) if len(both) else None,
            "rmse": round(float(np.sqrt(((both["CAMS_PM2.5"] - both["PM2.5"]) ** 2).mean())), 2) if len(both) else None,
        },
        "columns": list(data.columns),
    }
    (OUT / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
