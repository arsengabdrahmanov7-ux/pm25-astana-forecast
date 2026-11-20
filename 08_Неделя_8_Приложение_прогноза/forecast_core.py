"""Ядро прогноза PM2.5 по пользовательским данным.

Использует обученный на неделе 4 Transformer (d_model=32, 1 блок Encoder),
выбранный на неделе 5 по validation. Вычисления выполняются на numpy, поэтому
приложению не нужен TensorFlow. Файлы модели готовит prepare_model_assets.py.

Как строится прогноз для новой точки (например, Астаны):
1. Пользователь даёт 24 последовательных часа измерений.
2. Признаки строятся точно так же, как при обучении: заполнение пропусков
   (вперёд не более 3 часов, затем медиана), признаки пропусков, нормировка,
   направление ветра в виде sin/cos, час суток и день года.
3. Модель обучалась на 12 станциях Пекина и получает код станции. Для новой
   точки своего кода нет, поэтому прогноз считается 12 раз: с кодом и
   нормировкой каждой пекинской станции. Это повторяется для трёх моделей
   (seed 17, 42, 73), и итог усредняется по 36 вариантам.
4. Модель предсказывает изменение относительно последнего измерения PM2.5;
   оно переводится обратно в мкг/м³.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ASSETS_DIR = Path(__file__).resolve().parent / "model_assets"

NUMERIC = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
INPUT_COLUMNS = ["datetime", *NUMERIC, "wd"]

COLUMN_LABELS = {
    "datetime": "Дата и час",
    "PM2.5": "PM2.5, мкг/м³",
    "PM10": "PM10, мкг/м³",
    "SO2": "SO2, мкг/м³",
    "NO2": "NO2, мкг/м³",
    "CO": "CO, мкг/м³",
    "O3": "O3, мкг/м³",
    "TEMP": "Температура, °C",
    "PRES": "Давление, гПа",
    "DEWP": "Точка росы, °C",
    "RAIN": "Осадки, мм/ч",
    "WSPM": "Скорость ветра, м/с",
    "wd": "Направление ветра",
}

COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
COMPASS_RU = ["С", "ССВ", "СВ", "ВСВ", "В", "ВЮВ", "ЮВ", "ЮЮВ", "Ю", "ЮЮЗ", "ЮЗ", "ЗЮЗ", "З", "ЗСЗ", "СЗ", "ССЗ"]
_WIND_ANGLE = {name: 2 * np.pi * i / 16 for names in (COMPASS, COMPASS_RU) for i, name in enumerate(names)}

# Учебные пороги из недели 7 (не официальные нормы и не категории AQI).
LEVELS = [
    (35, "Низкий", "good", "🟢"),
    (75, "Умеренный", "warning", "🟡"),
    (150, "Высокий", "serious", "🟠"),
    (float("inf"), "Очень высокий", "critical", "🔴"),
]


def pollution_level(value: float):
    for upper, name, status, icon in LEVELS:
        if value < upper:
            return name, status, icon
    return LEVELS[-1][1:]


# ---------------------------------------------------------------- модель ----

@dataclass
class ModelSet:
    models: list
    config: dict

    @property
    def stations(self):
        return self.config["stations"]


def load_models(assets_dir: Path = ASSETS_DIR) -> ModelSet:
    config = json.loads((assets_dir / "normalization.json").read_text(encoding="utf-8"))
    models = []
    for seed in config["seeds"]:
        with np.load(assets_dir / f"transformer_d32_seed{seed}.npz") as f:
            models.append({k: f[k].astype(np.float64) for k in f.files})
    return ModelSet(models=models, config=config)


def _erf(x):
    # Приближение Абрамовица-Стиган 7.1.26, погрешность < 1.5e-7.
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * np.exp(-x * x))


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _layer_norm(x, gamma, beta, eps=1e-6):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def transformer_forward(w: dict, x: np.ndarray) -> np.ndarray:
    """Прямой проход Transformer; x: (примеры, 24, 41) -> (примеры, 3)."""
    x = np.asarray(x, dtype=np.float64)
    h = x @ w["in_w"] + w["in_b"] + w["position"][None]
    key_dim = w["q_w"].shape[-1]
    q = (np.einsum("btd,dhk->bthk", h, w["q_w"]) + w["q_b"]) / np.sqrt(key_dim)
    k = np.einsum("btd,dhk->bthk", h, w["k_w"]) + w["k_b"]
    v = np.einsum("btd,dhk->bthk", h, w["v_w"]) + w["v_b"]
    scores = np.einsum("bshk,bthk->bhts", k, q)
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attn = scores / scores.sum(axis=-1, keepdims=True)
    ctx = np.einsum("bhts,bshk->bthk", attn, v)
    att_out = np.einsum("bthk,hkd->btd", ctx, w["o_w"]) + w["o_b"]
    h = _layer_norm(h + att_out, w["ln1_g"], w["ln1_b"])
    ff = _gelu(h @ w["ff1_w"] + w["ff1_b"]) @ w["ff2_w"] + w["ff2_b"]
    h = _layer_norm(h + ff, w["ln2_g"], w["ln2_b"])
    return h.mean(axis=1) @ w["out_w"] + w["out_b"]


# -------------------------------------------------------- входные данные ----

def wind_to_angle(value):
    """Направление ветра: румб (N, NNE... или С, ССВ...) или градусы 0-360."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    text = str(value).strip().upper().replace("Ё", "Е")
    if not text or text in {"NAN", "NONE", "-"}:
        return np.nan
    if text in _WIND_ANGLE:
        return _WIND_ANGLE[text]
    try:
        degrees = float(text.replace(",", "."))
    except ValueError:
        raise ValueError(f"Не удалось распознать направление ветра «{value}». "
                         "Используйте румбы (С, СВ, В, ... или N, NE, E, ...) или градусы 0-360.")
    if not 0 <= degrees <= 360:
        raise ValueError(f"Направление ветра {degrees}° вне диапазона 0-360.")
    return np.deg2rad(degrees % 360)


def clean_input(raw: pd.DataFrame) -> pd.DataFrame:
    """Проверяет таблицу пользователя и возвращает последние 24 часа."""
    df = raw.copy()
    # Разрешаем как английские коды столбцов, так и русские подписи.
    reverse = {label: code for code, label in COLUMN_LABELS.items()}
    df = df.rename(columns=lambda c: reverse.get(str(c).strip(), str(c).strip()))
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if "datetime" in missing:
        raise ValueError("В таблице нет столбца с датой и часом (datetime).")
    for col in missing:
        df[col] = np.nan
    df = df[INPUT_COLUMNS]
    df = df[~df[NUMERIC + ["wd"]].isna().all(axis=1) | df["datetime"].notna()]
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", dayfirst=True)
    if df["datetime"].isna().any():
        raise ValueError("Есть строки с некорректной датой. Формат: 2026-11-10 14:00 или 10.11.2026 14:00.")
    df["datetime"] = df["datetime"].dt.floor("h")
    if df["datetime"].duplicated().any():
        raise ValueError("Есть повторяющиеся часы. Каждый час должен встречаться один раз.")
    df = df.sort_values("datetime").reset_index(drop=True)
    for col in NUMERIC:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(",", ".").str.strip().replace({"": np.nan, "nan": np.nan, "None": np.nan})
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if len(df) < 24:
        raise ValueError(f"Нужно 24 часа подряд, сейчас строк: {len(df)}.")
    df = df.tail(24).reset_index(drop=True)
    steps = df["datetime"].diff().dropna()
    if (steps != pd.Timedelta(hours=1)).any():
        raise ValueError("Последние 24 строки должны идти подряд с шагом 1 час, без пропущенных часов. "
                         "Если измерения за какой-то час нет, оставьте строку с этим часом и пустыми значениями.")
    if df["PM2.5"].isna().all():
        raise ValueError("Нет ни одного значения PM2.5 - прогноз невозможен.")
    if (df[NUMERIC].drop(columns=["TEMP", "DEWP"]) < 0).any().any():
        raise ValueError("Концентрации, давление, осадки и скорость ветра не могут быть отрицательными.")
    return df


def check_quality(df: pd.DataFrame, config: dict) -> list[str]:
    """Предупреждения о том, насколько данные похожи на обучающие."""
    notes = []
    pm_observed = int(df["PM2.5"].notna().sum())
    if pm_observed < 18:
        notes.append(f"PM2.5 известно только для {pm_observed} из 24 часов. При обучении модель видела "
                     "окна, где известно не меньше 18 часов, поэтому прогноз менее надёжен.")
    share = df[NUMERIC].notna().to_numpy().mean()
    if share < .75:
        notes.append(f"Заполнено {share:.0%} числовых значений (при обучении было не меньше 75%). "
                     "Пропуски модель заменяет типичными значениями Пекина.")
    empty = [COLUMN_LABELS[c] for c in NUMERIC if df[c].isna().all()]
    if empty:
        notes.append("Нет данных совсем: " + ", ".join(empty) + ". Использованы типичные значения из обучения.")
    if pd.isna(df["PM2.5"].iloc[-1]):
        notes.append("В последнем часе нет PM2.5 - за основу взято последнее известное значение.")
    for col in NUMERIC:
        limits = config["training_ranges"][col]
        values = df[col].dropna()
        outside = values[(values < limits["min"]) | (values > limits["max"])]
        if len(outside):
            notes.append(f"{COLUMN_LABELS[col]}: {len(outside)} знач. вне диапазона обучающих данных "
                         f"({limits['min']:g} … {limits['max']:g}). Модель такие условия не видела.")
    return notes


def build_features(df: pd.DataFrame, config: dict) -> np.ndarray:
    """Окна признаков (12 вариантов кода станции, 24, 41) - как в week4_long_experiment.py."""
    stations = config["stations"]
    timestamps = pd.DatetimeIndex(df["datetime"])
    angle = df["wd"].map(wind_to_angle).astype(float)
    wind_missing = angle.isna().astype(np.float32).to_numpy()
    angle = angle.ffill(limit=3)
    hour_angle = 2 * np.pi * timestamps.hour / 24
    year_days = np.where(timestamps.is_leap_year, 366, 365)
    year_angle = 2 * np.pi * (timestamps.dayofyear - 1) / year_days
    shared = np.column_stack([
        np.sin(angle).fillna(0.0), np.cos(angle).fillna(0.0), wind_missing,
        np.sin(hour_angle), np.cos(hour_angle), np.sin(year_angle), np.cos(year_angle),
    ])
    missing_flags = df[NUMERIC].isna().astype(np.float32).to_numpy()
    windows = []
    for index, name in enumerate(stations):
        norm = config["station_normalization"][name]
        medians, means, stds = (pd.Series(norm[k])[NUMERIC] for k in ("median", "mean", "std"))
        filled = df[NUMERIC].ffill(limit=3).fillna(medians)
        scaled = ((filled - means) / stds).to_numpy()
        identity = np.zeros((len(df), len(stations)))
        identity[:, index] = 1.0
        windows.append(np.concatenate([scaled, missing_flags, shared, identity], axis=1))
    return np.stack(windows).astype(np.float32)


@dataclass
class Forecast:
    history: pd.DataFrame
    last_time: pd.Timestamp
    last_pm25: float
    table: pd.DataFrame
    warnings: list = field(default_factory=list)


def forecast(raw: pd.DataFrame, model_set: ModelSet) -> Forecast:
    df = clean_input(raw)
    notes = check_quality(df, model_set.config)
    x = build_features(df, model_set.config)
    last_pm = float(df["PM2.5"].ffill().iloc[-1])
    std = model_set.config["target_std_from_train"]
    members = np.concatenate([transformer_forward(w, x) for w in model_set.models])  # (36, 3)
    values = np.maximum(0.0, last_pm + members * std)
    horizons = model_set.config["horizons_hours"]
    last_time = df["datetime"].iloc[-1]
    rows = []
    for i, h in enumerate(horizons):
        mean = float(values[:, i].mean())
        level, status, icon = pollution_level(mean)
        rows.append({
            "Горизонт, ч": h,
            "Время прогноза": last_time + pd.Timedelta(hours=h),
            "Прогноз PM2.5, мкг/м³": round(mean, 1),
            "Мин. среди 36 вариантов": round(float(values[:, i].min()), 1),
            "Макс. среди 36 вариантов": round(float(values[:, i].max()), 1),
            "Последнее измерение (baseline)": round(last_pm, 1),
            "Уровень": f"{icon} {level}",
            "_status": status,
        })
    return Forecast(history=df, last_time=last_time, last_pm25=last_pm,
                    table=pd.DataFrame(rows), warnings=notes)


def empty_template(end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Пустая таблица на 24 часа, заканчивающаяся указанным часом."""
    end = (end or pd.Timestamp.now()).floor("h")
    frame = pd.DataFrame({"datetime": pd.date_range(end=end, periods=24, freq="h")})
    for col in NUMERIC:
        frame[col] = np.nan
    frame["wd"] = None
    return frame
