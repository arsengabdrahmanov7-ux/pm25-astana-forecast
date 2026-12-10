"""Движок сайта: проверка входных данных, признаки и прогноз двух моделей.

Модели (LSTM и Transformer) обучены в 10_Астана_модели. Здесь они считаются
на NumPy по сохранённым весам из model_assets, TensorFlow сайту не нужен.
"""
from __future__ import annotations

import io
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ASSETS = BASE / "model_assets"
sys.path.insert(0, str(BASE.parent / "10_Астана_модели"))

import features as ft  # noqa: E402
import numpy_models  # noqa: E402

LATITUDE, LONGITUDE, ZONE = 51.128, 71.428, "Asia/Almaty"
FIELDS = ["time", "pm25", "temp", "pres", "dewp", "rain", "wspm", "wdir"]
TO_MODEL = {"pm25": "PM2.5", "temp": "TEMP", "pres": "PRES", "dewp": "DEWP", "rain": "RAIN",
            "wspm": "WSPM", "wdir": "WDIR"}
WEATHER = ["temp", "pres", "dewp", "rain", "wspm", "wdir"]
WEATHER_API = {"temp": "temperature_2m", "pres": "surface_pressure", "dewp": "dew_point_2m",
               "rain": "precipitation", "wspm": "wind_speed_10m", "wdir": "wind_direction_10m"}
MODEL_LABELS = {"lstm": "LSTM", "transformer": "Transformer"}

# Названия столбцов, которые понимает загрузка файла (в нижнем регистре).
ALIASES = {
    "time": ["time", "datetime", "date", "дата", "время", "дата и час", "дата и время", "time_local", "timestamp"],
    "pm25": ["pm25", "pm2.5", "pm2_5", "pm 2.5", "рм2.5", "рм2,5", "pm2,5"],
    "temp": ["temp", "temperature", "температура", "t", "temperature_2m"],
    "pres": ["pres", "pressure", "давление", "surface_pressure"],
    "dewp": ["dewp", "dew point", "dew_point", "точка росы", "dew_point_2m"],
    "rain": ["rain", "precipitation", "осадки"],
    "wspm": ["wspm", "wind speed", "wind_speed", "скорость ветра", "ветер", "wind_speed_10m"],
    "wdir": ["wdir", "wd", "wind direction", "wind_direction", "направление ветра", "wind_direction_10m"],
}
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
COMPASS_RU = ["С", "ССВ", "СВ", "ВСВ", "В", "ВЮВ", "ЮВ", "ЮЮВ", "Ю", "ЮЮЗ", "ЮЗ", "ЗЮЗ", "З", "ЗСЗ", "СЗ", "ССЗ"]
WIND_DEGREES = {name: 22.5 * i for names in (COMPASS, COMPASS_RU) for i, name in enumerate(names)}


class InputError(ValueError):
    """Ошибка во входных данных, которую нужно показать пользователю."""


class Engine:
    def __init__(self, assets: Path = ASSETS):
        manifest_file = assets / "manifest.json"
        if not manifest_file.is_file():
            raise SystemExit("Нет файлов моделей. Запустите 10_Астана_модели/evaluate_astana.py")
        self.manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        self.scaler = self.manifest["scaler"]
        self.models = {}
        for name, info in self.manifest["models"].items():
            members = []
            for file in info["files"]:
                with np.load(assets / file) as f:
                    members.append({k: f[k].astype(np.float64) for k in f.files})
            self.models[name] = members
        quality_file = assets / "quality.json"
        self.quality = json.loads(quality_file.read_text(encoding="utf-8")) if quality_file.is_file() else {}

    # ------------------------------------------------------------ прогноз

    def forecast(self, rows: list[dict], fill_weather: bool = True) -> dict:
        frame, notes = clean_rows(rows)
        if fill_weather and frame[WEATHER].isna().all().all():
            try:
                weather = fetch_weather(frame["time"].iloc[0], frame["time"].iloc[-1])
                frame = frame.drop(columns=WEATHER).merge(weather, on="time", how="left")
                notes.append("Погода за эти часы подставлена автоматически (Open-Meteo, Астана).")
            except Exception:  # noqa: BLE001 - нет сети: работаем на типичных значениях
                notes.append("Погода не указана и не загрузилась из сети - использованы типичные значения.")
        notes.extend(self.range_notes(frame))
        model_frame = frame.rename(columns=TO_MODEL).set_index("time")[ft.NUMERIC + ["WDIR"]]
        x = ft.build_features(model_frame, self.scaler)[None]
        last_pm = float(frame["pm25"].ffill().iloc[-1])
        last_time = frame["time"].iloc[-1]
        result_models = {}
        for name, members in self.models.items():
            raw = np.concatenate([numpy_models.FORWARD[name](w, x) for w in members])
            values = np.maximum(0.0, last_pm + raw * self.scaler["target_std"])
            result_models[name] = {
                "label": MODEL_LABELS[name],
                "horizons": [{"hours": h, "time": (last_time + pd.Timedelta(hours=h)).isoformat(),
                              "value": round(float(values[:, i].mean()), 1),
                              "min": round(float(values[:, i].min()), 1),
                              "max": round(float(values[:, i].max()), 1)}
                             for i, h in enumerate(ft.HORIZONS)],
            }
        history = [{"time": t.isoformat(), "pm25": None if pd.isna(v) else round(float(v), 1)}
                   for t, v in zip(frame["time"], frame["pm25"])]
        # Те же 24 строки, но уже с подставленной погодой - сайт показывает их в таблице данных
        filled = frame[FIELDS].assign(time=frame["time"].dt.strftime("%Y-%m-%dT%H:%M")).round(2)
        return {"last": {"time": last_time.isoformat(), "pm25": round(last_pm, 1)}, "history": history,
                "models": result_models, "primary": self.manifest["primary"], "warnings": notes,
                "rows": json.loads(filled.to_json(orient="records"))}

    def range_notes(self, frame: pd.DataFrame) -> list[str]:
        notes = []
        observed = int(frame["pm25"].notna().sum())
        if observed < ft.MIN_OBSERVED_PM25:
            notes.append(f"PM2.5 известно только для {observed} из 24 часов. Модели обучались на окнах, "
                         "где известно не меньше 18 часов, поэтому прогноз менее надёжен.")
        if pd.isna(frame["pm25"].iloc[-1]):
            notes.append("В последнем часе нет PM2.5 - за основу взято последнее известное значение.")
        names = {"pm25": "PM2.5", "temp": "Температура", "pres": "Давление", "dewp": "Точка росы",
                 "rain": "Осадки", "wspm": "Скорость ветра"}
        for field, limits in self.manifest.get("training_ranges", {}).items():
            values = frame[field].dropna()
            outside = int(((values < limits["min"]) | (values > limits["max"])).sum())
            if outside:
                notes.append(f"{names[field]}: {outside} знач. вне диапазона обучающих данных "
                             f"({limits['min']:g} … {limits['max']:g}).")
        return notes

    # ------------------------------------------------- свежие данные Астаны

    def live(self) -> dict:
        """Последние 24 часа; результат хранится 15 минут, чтобы не запрашивать Open-Meteo на каждое открытие."""
        now = time.time()
        cached = getattr(self, "_live_cache", None)
        if cached and now - cached[0] < 900:
            return cached[1]
        try:
            result = self._live_fetch()
        except Exception:
            if cached:  # сервис временно недоступен: показываем последние полученные данные
                return cached[1]
            raise
        self._live_cache = (now, result)
        return result

    def _live_fetch(self) -> dict:
        """Последние 24 часа: погода и оценка PM2.5 по модели CAMS, приведённая к шкале измерений."""
        weather = fetch_weather(None, None, past_days=2)
        url = "https://air-quality-api.open-meteo.com/v1/air-quality?" + urllib.parse.urlencode({
            "latitude": LATITUDE, "longitude": LONGITUDE, "hourly": "pm2_5", "past_days": 2,
            "forecast_days": 1, "timezone": ZONE})
        payload = _get_json(url)
        cams = pd.DataFrame({"time": pd.to_datetime(payload["hourly"]["time"]), "cams": payload["hourly"]["pm2_5"]})
        now = pd.Timestamp.now(tz=ZONE).tz_localize(None).floor("h")
        frame = weather.merge(cams, on="time", how="left")
        frame = frame[frame["time"] <= now].tail(24).reset_index(drop=True)
        calibration = self.manifest.get("cams_calibration") or {"slope": 1.0, "intercept": 0.0}
        frame["pm25"] = (frame["cams"] * calibration["slope"] + calibration["intercept"]).clip(lower=0).round(1)
        rows = json.loads(frame[FIELDS].assign(time=frame["time"].dt.strftime("%Y-%m-%dT%H:%M")).to_json(orient="records"))
        return {"rows": rows, "calibration": calibration,
                "note": "PM2.5 - оценка атмосферной модели CAMS (Open-Meteo), приведённая к шкале измерений "
                        "монитора в Астане; это не показания датчика. Погода - Open-Meteo."}


# ---------------------------------------------------------------- данные

def wind_to_degrees(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().upper().replace("Ё", "Е")
    if not text or text in {"NAN", "NONE", "-"}:
        return np.nan
    if text in WIND_DEGREES:
        return WIND_DEGREES[text]
    try:
        degrees = float(text.replace(",", "."))
    except ValueError:
        raise InputError(f"Не удалось распознать направление ветра «{value}». "
                         "Используйте градусы 0-360 или румбы (С, СВ, В … / N, NE, E …).") from None
    if not 0 <= degrees <= 360:
        raise InputError(f"Направление ветра {degrees:g}° вне диапазона 0-360.")
    return degrees % 360


def clean_rows(rows: list[dict]) -> tuple[pd.DataFrame, list[str]]:
    """Проверяет строки и возвращает последние 24 часа подряд."""
    if not rows:
        raise InputError("Нет данных. Нужно 24 часа измерений.")
    frame = pd.DataFrame(rows)
    for field in FIELDS:
        if field not in frame:
            frame[field] = np.nan
    frame = frame[FIELDS].copy()
    frame["time"] = pd.to_datetime(frame["time"], errors="coerce", format="mixed", dayfirst=False)
    if frame["time"].isna().any():
        raise InputError("Есть строки с некорректной датой. Формат: 2026-11-10 14:00.")
    frame["time"] = frame["time"].dt.floor("h")
    if frame["time"].duplicated().any():
        raise InputError("Есть повторяющиеся часы. Каждый час должен встречаться один раз.")
    frame = frame.sort_values("time").reset_index(drop=True)
    frame["wdir"] = frame["wdir"].map(wind_to_degrees).astype(float)
    for field in FIELDS[1:-1]:
        if frame[field].dtype == object:
            frame[field] = frame[field].astype(str).str.replace(",", ".").str.strip()
        frame[field] = pd.to_numeric(frame[field], errors="coerce")
    notes = []
    if len(frame) > 24:
        notes.append(f"Получено {len(frame)} часов - использованы последние 24.")
    if len(frame) < 24:
        raise InputError(f"Нужно 24 часа подряд, сейчас строк: {len(frame)}.")
    frame = frame.tail(24).reset_index(drop=True)
    if (frame["time"].diff().dropna() != pd.Timedelta(hours=1)).any():
        raise InputError("Последние 24 строки должны идти подряд с шагом 1 час. Если измерения за час нет, "
                         "оставьте строку с этим часом и пустым значением.")
    if frame["pm25"].isna().all():
        raise InputError("Нет ни одного значения PM2.5 - прогноз невозможен.")
    if (frame[["pm25", "pres", "rain", "wspm"]] < 0).any().any():
        raise InputError("PM2.5, давление, осадки и скорость ветра не могут быть отрицательными.")
    return frame, notes


def parse_table(name: str, content: bytes) -> list[dict]:
    """Читает CSV или Excel пользователя и приводит столбцы к полям сайта."""
    if name.lower().endswith((".xlsx", ".xls")):
        table = pd.read_excel(io.BytesIO(content))
    else:
        text = None
        for encoding in ("utf-8-sig", "cp1251"):
            try:
                text = content.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise InputError("Не удалось прочитать файл: неизвестная кодировка.")
        header = text.splitlines()[0] if text.strip() else ""
        separator = max(";\t,", key=header.count)
        table = pd.read_csv(io.StringIO(text), sep=separator, decimal="," if separator == ";" else ".")
    lookup = {}
    for column in table.columns:
        key = str(column).split(",")[0].strip().lower()
        full = str(column).strip().lower()
        for field, names in ALIASES.items():
            if (full in names or key in names) and field not in lookup:
                lookup[field] = column
    if "time" not in lookup:
        raise InputError("В файле нет столбца с датой и часом (time / datetime / «Дата и час»).")
    if "pm25" not in lookup:
        raise InputError("В файле нет столбца PM2.5.")
    frame = pd.DataFrame({field: table[column] for field, column in lookup.items()})
    frame["time"] = parse_times(frame["time"])
    if frame["time"].isna().any():
        raise InputError("В столбце даты есть значения, которые не удалось распознать.")
    frame = frame.sort_values("time").tail(24)
    frame["time"] = frame["time"].dt.strftime("%Y-%m-%dT%H:%M")
    return json.loads(frame.to_json(orient="records"))


def parse_times(column: pd.Series) -> pd.Series:
    """Даты из файла: 2026-11-12 14:00 читается как год-месяц-день, 12.11.2026 14:00 - как день.месяц.год."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return column
    text = column.astype(str).str.strip()
    year_first = text.str.match(r"^\d{4}\D")
    result = pd.Series(pd.NaT, index=column.index, dtype="datetime64[ns]")
    for mask, dayfirst in ((year_first, False), (~year_first, True)):
        if mask.any():
            result[mask] = pd.to_datetime(text[mask], errors="coerce", format="mixed", dayfirst=dayfirst)
    return result


def _get_json(url: str, attempts: int = 3) -> dict:
    """Запрос к Open-Meteo с понятной подписью клиента и повтором при сбое сети."""
    request = urllib.request.Request(url, headers={"User-Agent": "aua-astana/1.0 (coursework PM2.5 forecast)"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except Exception as exc:  # noqa: BLE001 - повторяем и сообщаем причину в журнал
            print(f"Open-Meteo: попытка {attempt + 1} не удалась: {exc!r}", file=sys.stderr, flush=True)
            if attempt + 1 == attempts:
                raise
            time.sleep(1.5 * (attempt + 1))


def fetch_weather(start, end, past_days: int | None = None) -> pd.DataFrame:
    """Почасовая погода Астаны из Open-Meteo в местном времени."""
    params = {"latitude": LATITUDE, "longitude": LONGITUDE, "hourly": ",".join(WEATHER_API.values()),
              "timezone": ZONE, "wind_speed_unit": "ms"}
    base = "https://api.open-meteo.com/v1/forecast"
    if past_days is not None:
        params.update(past_days=past_days, forecast_days=1)
    else:
        params.update(start_date=str(pd.Timestamp(start).date()), end_date=str(pd.Timestamp(end).date()))
        if pd.Timestamp(end) < pd.Timestamp.now() - pd.Timedelta(days=80):
            base = "https://archive-api.open-meteo.com/v1/archive"
    payload = _get_json(base + "?" + urllib.parse.urlencode(params))["hourly"]
    frame = pd.DataFrame({field: payload[api] for field, api in WEATHER_API.items()})
    frame.insert(0, "time", pd.to_datetime(payload["time"]))
    return frame
