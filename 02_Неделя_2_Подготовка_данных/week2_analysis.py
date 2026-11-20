"""Неделя 2: анализ и подготовка данных для прогноза PM2.5 на час вперед.

Запуск без параметров: python week2_analysis.py
Источник находится в data/Aotizhongxin_raw.csv рядом со скриптом.
Результаты сохраняются в results рядом со скриптом.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


BASE = Path(__file__).resolve().parent
NUMERIC = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
LOOKBACK = 24
MIN_OBSERVED_PM25 = 18
MIN_NUMERIC_FRACTION = 0.75
TRAIN_END = pd.Timestamp("2016-01-01")
VALIDATION_END = pd.Timestamp("2016-09-01")
SPLITS = ["train", "validation", "test"]
COLORS = ["#2364AA", "#DD902C", "#3B8C64"]
SPLIT_LABELS = ["Обучение", "Проверка", "Тест"]


def load_data(path):
    df = pd.read_csv(path)
    required = NUMERIC + ["year", "month", "day", "hour", "wd", "station"]
    missing_columns = set(required) - set(df.columns)
    if missing_columns:
        raise ValueError(f"Отсутствуют колонки: {sorted(missing_columns)}")
    if set(df["station"].dropna()) != {"Aotizhongxin"}:
        raise ValueError("Ожидаются данные только станции Aotizhongxin")
    df.index = pd.DatetimeIndex(pd.to_datetime(df[["year", "month", "day", "hour"]]), name="timestamp")
    df = df.sort_index()
    if df.index.has_duplicates:
        raise ValueError("В данных есть повторяющиеся часы")
    expected = pd.date_range(df.index.min(), df.index.max(), freq="h")
    if not df.index.equals(expected):
        raise ValueError("Временная шкала содержит пропущенные часы")
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="raise")
    unknown = set(df["wd"].dropna()) - set(COMPASS)
    if unknown:
        raise ValueError(f"Неизвестные направления ветра: {unknown}")
    return df


def split_names(index):
    return np.where(index < TRAIN_END, "train", np.where(index < VALIDATION_END, "validation", "test"))


def missing_runs(series):
    flag = series.isna()
    groups = flag.ne(flag.shift()).cumsum()
    records = []
    for _, block in flag[flag].groupby(groups[flag]):
        records.append({"start": str(block.index[0]), "end": str(block.index[-1]), "hours": len(block)})
    return records


def prepare_features(df):
    """Все обучаемые параметры вычисляются только по обучающему периоду."""
    train = df.index < TRAIN_END
    medians = df.loc[train, NUMERIC].median()
    if medians.isna().any():
        raise ValueError("В обучающей части отсутствуют значения одного из признаков")
    original_missing = df[NUMERIC].isna()
    # ffill использует только предыдущие часы. После трех часов подряд - train median.
    short_fill = df[NUMERIC].ffill(limit=3)
    filled = short_fill.fillna(medians)
    means = filled.loc[train].mean()
    stds = filled.loc[train].std(ddof=0).replace(0, 1.0)
    features = (filled - means) / stds
    for column in NUMERIC:
        features[column + "_missing"] = original_missing[column].astype(np.float32)
    wind = df["wd"].ffill(limit=3)
    angle = wind.map({direction: 2 * np.pi * i / len(COMPASS) for i, direction in enumerate(COMPASS)})
    features["wind_sin"] = np.sin(angle).fillna(0.0)
    features["wind_cos"] = np.cos(angle).fillna(0.0)
    features["wind_missing"] = df["wd"].isna().astype(np.float32)
    hour_angle = 2 * np.pi * df.index.hour / 24
    year_days = np.where(df.index.is_leap_year, 366, 365)
    year_angle = 2 * np.pi * (df.index.dayofyear - 1) / year_days
    features["hour_sin"], features["hour_cos"] = np.sin(hour_angle), np.cos(hour_angle)
    features["year_sin"], features["year_cos"] = np.sin(year_angle), np.cos(year_angle)
    observed_train_target = df.loc[train, "PM2.5"].dropna()
    params = {
        "station": "Aotizhongxin", "lookback_hours": LOOKBACK, "horizon_hours": 1,
        "train_end_exclusive": str(TRAIN_END), "validation_end_exclusive": str(VALIDATION_END),
        "forward_fill_limit_hours": 3, "numeric_columns": NUMERIC,
        "window_min_observed_pm25_hours": MIN_OBSERVED_PM25,
        "window_min_observed_numeric_fraction": MIN_NUMERIC_FRACTION,
        "feature_names": list(features.columns), "compass_order": COMPASS,
        "training_medians": medians.to_dict(), "input_means": means.to_dict(), "input_stds": stds.to_dict(),
        "target_mean": float(observed_train_target.mean()), "target_std": float(observed_train_target.std(ddof=0)),
        "numeric_fill_counts": {col: {"observed": int(df[col].notna().sum()),
            "past_value": int((original_missing[col] & short_fill[col].notna()).sum()),
            "training_median": int(short_fill[col].isna().sum())} for col in NUMERIC},
    }
    return features.astype(np.float32), filled, params


def save_windows(df, features, params, output_dir):
    x = features.to_numpy(dtype=np.float32)
    target = df["PM2.5"].to_numpy(dtype=np.float32)
    names = split_names(df.index)
    available = np.arange(LOOKBACK, len(df))
    # Цель - час j. Вход - часы j-24 ... j-1. Неизвестная цель исключается.
    available = available[np.isfinite(target[available])]
    pm25_history_count = df["PM2.5"].notna().astype(int).rolling(LOOKBACK).sum().shift(1)
    numeric_history_count = df[NUMERIC].notna().sum(axis=1).rolling(LOOKBACK).sum().shift(1)
    quality = ((pm25_history_count >= MIN_OBSERVED_PM25) &
               (numeric_history_count >= LOOKBACK * len(NUMERIC) * MIN_NUMERIC_FRACTION)).to_numpy()
    all_windows = np.lib.stride_tricks.sliding_window_view(x, LOOKBACK, axis=0).transpose(0, 2, 1)
    summary = []
    for split in SPLITS:
        candidates = available[names[available] == split]
        positions = candidates[quality[candidates]]
        block = np.ascontiguousarray(all_windows[positions - LOOKBACK])
        y_raw = target[positions]
        y = ((y_raw - params["target_mean"]) / params["target_std"]).astype(np.float32)
        timestamps = df.index[positions].to_numpy(dtype="datetime64[ns]")
        assert block.shape == (len(positions), LOOKBACK, len(features.columns))
        assert np.isfinite(block).all() and np.isfinite(y).all()
        assert ((df.index[positions] - df.index[positions - 1]) == pd.Timedelta(hours=1)).all()
        # Контроль содержимого: последнее измерение окна предшествует цели на час.
        np.testing.assert_array_equal(block[:, -1], x[positions - 1])
        np.savez_compressed(output_dir / f"windows_{split}.npz", X=block, y=y, y_raw=y_raw,
                            target_timestamp=timestamps, feature_names=np.array(features.columns, dtype=str))
        split_mask = names == split
        raw_part = df.loc[split_mask, NUMERIC + ["wd"]].copy()
        raw_part.to_csv(output_dir / f"raw_{split}.csv", encoding="utf-8-sig")
        part = features.loc[split_mask].copy()
        part.insert(0, "PM2.5_target_raw", df.loc[split_mask, "PM2.5"])
        part.to_csv(output_dir / f"features_{split}.csv", encoding="utf-8-sig")
        summary.append({"split": split, "first": str(df.index[split_mask][0]), "last": str(df.index[split_mask][-1]),
            "hours": int(split_mask.sum()), "missing_targets": int(df.loc[split_mask, "PM2.5"].isna().sum()),
            "windows_before_quality_filter": len(candidates), "excluded_for_quality": len(candidates) - len(positions),
            "windows": len(positions), "first_target": str(timestamps[0]), "last_target": str(timestamps[-1])})
    return summary


def verify_no_future_influence(df, features, params):
    changed = df.copy()
    future = df.index >= TRAIN_END
    changed.loc[future, NUMERIC] = changed.loc[future, NUMERIC] + 1000.0
    changed.loc[future, "wd"] = "N"
    altered_features, _, altered_params = prepare_features(changed)
    for key in ("training_medians", "input_means", "input_stds", "target_mean", "target_std"):
        assert params[key] == altered_params[key], f"Утечка через {key}"
    np.testing.assert_array_equal(features.loc[~future].to_numpy(), altered_features.loc[~future].to_numpy())
    # Проверяем причинность заполнения и на внутренней границе обучения.
    cutoff = pd.Timestamp("2015-06-01")
    edited = df.copy()
    later = df.index >= cutoff
    edited.loc[later, NUMERIC] = 12345.0
    fixed_median = pd.Series(params["training_medians"])
    initial = df[NUMERIC].ffill(limit=3).fillna(fixed_median)
    modified = edited[NUMERIC].ffill(limit=3).fillna(fixed_median)
    np.testing.assert_array_equal(initial.loc[~later].to_numpy(), modified.loc[~later].to_numpy())


def make_plots(df, output_dir):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 180, "axes.titlesize": 12})
    def save(fig, name):
        fig.savefig(output_dir / name, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    daily = df["PM2.5"].resample("D").mean()
    fig, ax = plt.subplots(figsize=(11, 3.9), layout="constrained")
    boundaries = [df.index[0], TRAIN_END, VALIDATION_END, df.index[-1] + pd.Timedelta(hours=1)]
    for i, label in enumerate(SPLIT_LABELS):
        ax.axvspan(boundaries[i], boundaries[i + 1], color=COLORS[i], alpha=0.12, label=label)
    ax.plot(daily.index, daily, color="#243746", lw=0.7)
    ax.set(title="PM2.5 на станции Aotizhongxin и временное разбиение", ylabel="Среднее за сутки, мкг/м³")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper right", ncol=3, frameon=False)
    save(fig, "01_time_series.png")

    series = df["PM2.5"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    axes[0].hist(series, bins=60, color=COLORS[0], edgecolor="white", linewidth=0.3)
    axes[0].axvline(series.median(), color="#A14536", ls="--", label=f"Медиана {series.median():.0f}")
    axes[0].set(title="Распределение всех измерений", xlabel="PM2.5, мкг/м³", ylabel="Число измерений")
    axes[0].legend(frameon=False)
    axes[1].boxplot([df.loc[split_names(df.index) == s, "PM2.5"].dropna() for s in SPLITS],
                    tick_labels=SPLIT_LABELS, showfliers=True, flierprops={"markersize": 2, "alpha": 0.25})
    axes[1].set(title="Распределения по периодам", ylabel="PM2.5, мкг/м³")
    axes[1].grid(axis="y", alpha=0.2)
    save(fig, "02_distribution.png")

    columns = NUMERIC + ["wd"]
    missing_monthly = df[columns].isna().resample("MS").mean() * 100
    missing_monthly.to_csv(output_dir / "missing_by_month.csv", encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(11, 4.4), layout="constrained")
    heat = ax.imshow(missing_monthly.T, aspect="auto", cmap="YlOrRd", vmin=0)
    ticks = np.arange(0, len(missing_monthly), 4)
    ax.set_xticks(ticks, [missing_monthly.index[i].strftime("%m.%Y") for i in ticks], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(columns)), columns)
    ax.set_title("Доля пропусков по признакам и месяцам")
    fig.colorbar(heat, ax=ax, label="Пропуски, %", pad=0.02)
    save(fig, "03_missing_heatmap.png")

    peak_time = df["PM2.5"].idxmax()
    episode = df.loc[peak_time - pd.Timedelta(hours=72):peak_time + pd.Timedelta(hours=72)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 4.8), sharex=True, layout="constrained")
    axes[0].plot(episode.index, episode["PM2.5"], lw=1.2, color=COLORS[0])
    axes[0].scatter([peak_time], [df.loc[peak_time, "PM2.5"]], color="#A14536", zorder=5)
    axes[0].set(title=f"Эпизод вокруг максимума PM2.5 ({peak_time:%d.%m.%Y %H:%M})", ylabel="PM2.5, мкг/м³")
    axes[1].plot(episode.index, episode["WSPM"], color=COLORS[2], lw=1)
    axes[1].set(ylabel="Ветер, м/с")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m %H:%M"))
    for ax in axes:
        ax.grid(alpha=0.2)
    save(fig, "04_peak_episode.png")


def main(source, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(source)
    df[NUMERIC + ["wd"]].to_csv(output_dir / "station_raw.csv", encoding="utf-8-sig")
    missing_stats = []
    gaps = []
    for column in NUMERIC + ["wd"]:
        runs = missing_runs(df[column])
        gaps.extend({"feature": column, **run} for run in runs)
        missing_stats.append({"feature": column, "missing_count": int(df[column].isna().sum()),
            "missing_pct": round(float(df[column].isna().mean() * 100), 3), "gap_count": len(runs),
            "longest_gap_hours": max((r["hours"] for r in runs), default=0)})
    pd.DataFrame(missing_stats).to_csv(output_dir / "missing_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(gaps).sort_values("hours", ascending=False).to_csv(output_dir / "missing_intervals.csv", index=False, encoding="utf-8-sig")
    # Разность только соседних наблюдаемых часов; через NA скачок не рассчитывается.
    difference = df["PM2.5"].diff()
    spikes = pd.DataFrame({"PM2.5_previous": df["PM2.5"].shift(), "PM2.5_current": df["PM2.5"],
                           "change": difference, "absolute_change": difference.abs()})
    spikes.dropna().nlargest(10, "absolute_change").to_csv(output_dir / "largest_changes.csv", encoding="utf-8-sig")
    features, filled, params = prepare_features(df)
    verify_no_future_influence(df, features, params)
    summary = save_windows(df, features, params, output_dir)
    filled.to_csv(output_dir / "station_filled_numeric.csv", encoding="utf-8-sig")
    make_plots(df, output_dir)
    observed = df["PM2.5"].dropna()
    report = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "station": "Aotizhongxin",
        "rows": len(df), "first": str(df.index.min()), "last": str(df.index.max()),
        "missing_pm25": int(df["PM2.5"].isna().sum()), "observed_pm25": len(observed),
        "pm25_stats": {"mean": float(observed.mean()), "median": float(observed.median()),
            "std": float(observed.std()), "min": float(observed.min()), "max": float(observed.max()),
            "p95": float(observed.quantile(0.95)), "p99": float(observed.quantile(0.99))},
        "peak_time": str(df["PM2.5"].idxmax()), "largest_hourly_change": float(difference.abs().max()),
        "largest_change_time": str(difference.abs().idxmax()), "missing_summary": missing_stats,
        "split_summary": summary, "feature_count": len(features.columns),
        "checks": {"hourly_grid_complete": True, "duplicate_timestamps": 0,
                   "no_future_influence_verified": True, "windows_finite_and_aligned": True},
    }
    for filename, content in (("analysis_summary.json", report), ("preprocessing_parameters.json", params)):
        (output_dir / filename).write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Неделя 2 выполнена. Станция Aotizhongxin.")
    print(f"Часов: {len(df):,}. Пропусков PM2.5: {report['missing_pm25']}.")
    print(f"Средняя PM2.5: {observed.mean():.2f}; медиана: {observed.median():.2f} мкг/м³.")
    for part in summary:
        print(f"{part['split']}: {part['hours']} часов, {part['windows']} окон по {LOOKBACK} часа.")
    print(f"Признаков на каждый час: {len(features.columns)}. Проверки пройдены.")
    print(f"Графики, таблицы и подготовленные данные: {output_dir}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE / "data" / "Aotizhongxin_raw.csv")
    parser.add_argument("--output", type=Path, default=BASE / "results")
    args = parser.parse_args()
    if not args.source.is_file():
        raise SystemExit(f"Не найден источник {args.source}. Распакуйте весь проект вместе с папкой data.")
    main(args.source, args.output)
