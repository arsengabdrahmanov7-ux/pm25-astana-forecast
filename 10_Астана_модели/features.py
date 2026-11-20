"""Общие правила подготовки признаков для моделей Астаны.

Один и тот же код используется при обучении (train_astana.py) и на сайте,
чтобы входные данные модели всегда строились одинаково.

На каждый час 13 признаков:
PM2.5, признак пропуска PM2.5, температура, давление, точка росы, осадки,
скорость ветра, sin/cos направления ветра, sin/cos часа суток, sin/cos дня года.
Газовые примеси (SO2, NO2, CO, O3) не используются: измерений по Астане нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
FEATURE_NAMES = ["PM2.5", "PM2.5_missing", "TEMP", "PRES", "DEWP", "RAIN", "WSPM",
                 "wind_sin", "wind_cos", "hour_sin", "hour_cos", "year_sin", "year_cos"]
LOOKBACK = 24
HORIZONS = (1, 6, 24)
MIN_OBSERVED_PM25 = 18
FFILL_LIMIT = 3


def fit_scaler(frame: pd.DataFrame, train_mask: np.ndarray) -> dict:
    """Медианы, средние и стандартные отклонения только по обучающему периоду."""
    medians = frame.loc[train_mask, NUMERIC].median()
    filled = frame[NUMERIC].ffill(limit=FFILL_LIMIT).fillna(medians)
    means = filled.loc[train_mask].mean()
    stds = filled.loc[train_mask].std(ddof=0).replace(0, 1.0)
    target = frame.loc[train_mask, "PM2.5"].dropna()
    return {"median": medians.to_dict(), "mean": means.to_dict(), "std": stds.to_dict(),
            "target_std": float(target.std(ddof=0))}


def build_features(frame: pd.DataFrame, scaler: dict) -> np.ndarray:
    """frame: индекс - местное время по часам; столбцы NUMERIC и WDIR (градусы, откуда дует)."""
    medians, means, stds = (pd.Series(scaler[k])[NUMERIC] for k in ("median", "mean", "std"))
    filled = frame[NUMERIC].ffill(limit=FFILL_LIMIT).fillna(medians)
    scaled = (filled - means) / stds
    angle = np.deg2rad(frame["WDIR"].astype(float)).ffill(limit=FFILL_LIMIT)
    index = pd.DatetimeIndex(frame.index)
    hour_angle = 2 * np.pi * index.hour / 24
    year_days = np.where(index.is_leap_year, 366, 365)
    year_angle = 2 * np.pi * (index.dayofyear - 1) / year_days
    columns = [
        scaled["PM2.5"].to_numpy(), frame["PM2.5"].isna().to_numpy(dtype=float),
        scaled["TEMP"].to_numpy(), scaled["PRES"].to_numpy(), scaled["DEWP"].to_numpy(),
        scaled["RAIN"].to_numpy(), scaled["WSPM"].to_numpy(),
        np.sin(angle).fillna(0.0).to_numpy(), np.cos(angle).fillna(0.0).to_numpy(),
        np.sin(hour_angle), np.cos(hour_angle), np.sin(year_angle), np.cos(year_angle),
    ]
    return np.column_stack(columns).astype(np.float32)


def make_windows(frame: pd.DataFrame, scaler: dict, train_end, validation_end) -> dict:
    """Окна по 24 часа и цели на 1, 6 и 24 часа вперёд, разбитые по времени.

    Цель - изменение PM2.5 относительно последнего известного измерения,
    делённое на стандартное отклонение обучающей выборки. Нулевой ответ модели
    соответствует простому прогнозу «останется как сейчас».
    """
    features = build_features(frame, scaler)
    target = frame["PM2.5"].to_numpy(dtype=np.float32)
    stamps = pd.DatetimeIndex(frame.index)
    observed = frame["PM2.5"].notna().astype(int).rolling(LOOKBACK).sum().shift(1).to_numpy()
    last_observed = frame["PM2.5"].ffill().to_numpy(dtype=np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(features, LOOKBACK, axis=0).transpose(0, 2, 1)
    ends = np.arange(LOOKBACK, len(target) - max(HORIZONS) + 1)
    positions = np.stack([ends + h - 1 for h in HORIZONS], axis=1)
    eligible = (observed[ends] >= MIN_OBSERVED_PM25) & np.isfinite(target[positions]).all(axis=1)
    first_target, last_target = stamps[positions[:, 0]], stamps[positions[:, -1]]
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    masks = {
        "train": last_target < train_end,
        "validation": (first_target >= train_end) & (last_target < validation_end),
        "test": first_target >= validation_end,
    }
    result = {}
    for split, mask in masks.items():
        chosen = ends[eligible & np.asarray(mask)]
        last = last_observed[chosen - 1]
        actual = target[np.stack([chosen + h - 1 for h in HORIZONS], axis=1)]
        result[split] = {
            "X": np.ascontiguousarray(windows[chosen - LOOKBACK], dtype=np.float32),
            "y": ((actual - last[:, None]) / scaler["target_std"]).astype(np.float32),
            "actual": actual, "last": last, "position": chosen,
            "time": stamps[chosen].to_numpy(dtype="datetime64[ns]"),
        }
    return result
