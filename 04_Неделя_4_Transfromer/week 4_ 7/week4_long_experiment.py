"""Multi-station, multi-horizon Transformer experiment for PM2.5 forecasting.

Prepares data from all 12 Beijing stations and runs a predeclared architecture/seed
grid. Validation selects weights; the test period is used only for final reporting.
"""
from __future__ import annotations

import argparse
import atexit
import ctypes
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

BASE = Path(__file__).resolve().parent
RAW_DIR = BASE / "data" / "stations"
DATA_DIR = BASE / "data" / "multi_station_windows"
RESULTS_DIR = BASE / "results" / "long_experiment"
NUMERIC = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
HORIZONS = (1, 6, 24)
LOOKBACK = 24
TRAIN_END = pd.Timestamp("2016-01-01")
VALIDATION_END = pd.Timestamp("2016-09-01")
_AWAKE_REQUESTED = False


def request_awake_during_training():
    """Temporarily keep Windows awake; the request clears when the process exits."""
    global _AWAKE_REQUESTED
    if os.name != "nt":
        return
    es_continuous = 0x80000000
    es_system_required = 0x00000001
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint]
    kernel32.SetThreadExecutionState.restype = ctypes.c_uint
    result = kernel32.SetThreadExecutionState(es_continuous | es_system_required)
    if result == 0:
        raise ctypes.WinError(ctypes.get_last_error())
    _AWAKE_REQUESTED = True
    atexit.register(allow_sleep_after_training)
    print("Windows остается бодрствующим во время обучения; запрос снимется при завершении скрипта.", flush=True)


def allow_sleep_after_training():
    global _AWAKE_REQUESTED
    if not _AWAKE_REQUESTED or os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint]
    kernel32.SetThreadExecutionState.restype = ctypes.c_uint
    kernel32.SetThreadExecutionState(0x80000000)
    _AWAKE_REQUESTED = False


def station_features(path: Path, station_index: int, station_count: int):
    df = pd.read_csv(path)
    required = NUMERIC + ["year", "month", "day", "hour", "wd", "station"]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
    df.index = pd.DatetimeIndex(pd.to_datetime(df[["year", "month", "day", "hour"]]), name="timestamp")
    df = df.sort_index()
    if df.index.has_duplicates or len(df) != 35064:
        raise ValueError(f"{path.name}: expected 35064 unique hourly rows, got {len(df)}")
    df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric, errors="raise")
    train = df.index < TRAIN_END
    medians = df.loc[train, NUMERIC].median()
    original_missing = df[NUMERIC].isna()
    filled = df[NUMERIC].ffill(limit=3).fillna(medians)
    means = filled.loc[train].mean()
    stds = filled.loc[train].std(ddof=0).replace(0, 1.0)
    features = (filled - means) / stds
    for col in NUMERIC:
        features[col + "_missing"] = original_missing[col].astype(np.float32)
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
    # Station identity is supplied as a one-hot feature at every time step.
    identity = np.zeros(station_count, dtype=np.float32)
    identity[station_index] = 1.0
    identity_frame = np.tile(identity, (len(df), 1))
    values = np.concatenate([features.to_numpy(dtype=np.float32), identity_frame], axis=1)
    target = df["PM2.5"].to_numpy(dtype=np.float32)
    observed_pm = df["PM2.5"].notna().astype(int).rolling(LOOKBACK).sum().shift(1).to_numpy()
    observed_numeric = df[NUMERIC].notna().sum(axis=1).rolling(LOOKBACK).sum().shift(1).to_numpy()
    quality = (observed_pm >= 18) & (observed_numeric >= LOOKBACK * len(NUMERIC) * .75)
    last_observed_pm25 = df["PM2.5"].ffill().to_numpy(dtype=np.float32)
    return df.index, values, target, quality, last_observed_pm25


def prepare_data(raw_dir: Path, data_dir: Path, force: bool = False) -> dict:
    data_dir.mkdir(parents=True, exist_ok=True)
    names_path = data_dir / "metadata.json"
    split_paths = [data_dir / f"multi_{split}.npz" for split in ("train", "validation", "test")]
    if not force and names_path.is_file() and all(path.is_file() for path in split_paths):
        cached = json.loads(names_path.read_text(encoding="utf-8"))
        if cached.get("target_encoding") == "residual_from_last_observation":
            return cached
    files = sorted(raw_dir.glob("PRSA_Data_*.csv"))
    if len(files) != 12:
        raise SystemExit(f"Expected 12 station CSVs in {raw_dir}, found {len(files)}")
    station_names = [path.stem.split("_")[2] for path in files]
    # Global target scaling is learned from observed training targets only.
    train_targets = []
    for path in files:
        df = pd.read_csv(path, usecols=["year", "month", "day", "hour", "PM2.5"])
        ts = pd.to_datetime(df[["year", "month", "day", "hour"]])
        vals = pd.to_numeric(df["PM2.5"], errors="raise").to_numpy()
        train_targets.append(vals[(ts < TRAIN_END) & np.isfinite(vals)])
    joined = np.concatenate(train_targets)
    target_mean, target_std = float(joined.mean()), float(joined.std())
    if not np.isfinite(target_std) or target_std == 0:
        raise ValueError("Invalid target scaling statistics")

    x_by_split = {name: [] for name in ("train", "validation", "test")}
    y_by_split = {name: [] for name in ("train", "validation", "test")}
    time_by_split = {name: [] for name in ("train", "validation", "test")}
    station_by_split = {name: [] for name in ("train", "validation", "test")}
    last_by_split = {name: [] for name in ("train", "validation", "test")}
    for station_id, path in enumerate(files):
        timestamps, values, target, quality, last_observed = station_features(path, station_id, len(files))
        windows = np.lib.stride_tricks.sliding_window_view(values, LOOKBACK, axis=0).transpose(0, 2, 1)
        # Window rows end immediately before the first forecast target.
        ends = np.arange(LOOKBACK, len(target) - max(HORIZONS) + 1)
        target_positions = np.stack([ends + h - 1 for h in HORIZONS], axis=1)
        eligible = quality[ends] & np.isfinite(target[target_positions]).all(axis=1)
        split_by_target = np.where(
            timestamps[target_positions[:, -1]] < TRAIN_END, "train",
            np.where(timestamps[target_positions[:, -1]] < VALIDATION_END, "validation", "test"),
        )
        # Keep all three horizons in one chronological split.
        same_split = np.array([
            np.all(timestamps[row] < TRAIN_END) if split == "train" else
            np.all((timestamps[row] >= TRAIN_END) & (timestamps[row] < VALIDATION_END)) if split == "validation" else
            np.all(timestamps[row] >= VALIDATION_END)
            for row, split in zip(target_positions, split_by_target)
        ])
        for split in x_by_split:
            selected = ends[eligible & same_split & (split_by_target == split)]
            if len(selected) == 0:
                continue
            x_by_split[split].append(np.ascontiguousarray(windows[selected - LOOKBACK], dtype=np.float32))
            positions = np.stack([selected + h - 1 for h in HORIZONS], axis=1)
            y = target[positions]
            last_values = last_observed[selected - 1]
            # Predict a correction to the last reading. Zero correction is the
            # persistence baseline, so the model has a useful starting point.
            y_by_split[split].append(((y - last_values[:, None]) / target_std).astype(np.float32))
            time_by_split[split].append(timestamps[positions[:, 0]].to_numpy(dtype="datetime64[ns]"))
            station_by_split[split].append(np.full(len(selected), station_names[station_id], dtype="U20"))
            last_by_split[split].append(last_values)
        print(f"Подготовлена станция {station_names[station_id]}", flush=True)

    sizes = {}
    for split in x_by_split:
        x = np.concatenate(x_by_split[split], axis=0)
        y = np.concatenate(y_by_split[split], axis=0)
        order = np.argsort(np.concatenate(time_by_split[split]))
        timestamps = np.concatenate(time_by_split[split])[order]
        stations = np.concatenate(station_by_split[split])[order]
        last_values = np.concatenate(last_by_split[split])[order]
        x, y = x[order], y[order]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Non-finite values in {split} windows")
        np.savez_compressed(split_paths[("train", "validation", "test").index(split)],
                            X=x, y=y, target_timestamp=timestamps, station=stations,
                            last_observed_pm25=last_values)
        sizes[split] = int(len(y))
    metadata = {
        "dataset": "UCI Beijing Multi-Site Air Quality",
        "stations": station_names,
        "station_count": len(station_names),
        "raw_hourly_rows": 420768,
        "lookback_hours": LOOKBACK,
        "horizons_hours": list(HORIZONS),
        "target_encoding": "residual_from_last_observation",
        "input_numeric_and_time_features": 29,
        "station_one_hot_features": len(station_names),
        "input_features": 29 + len(station_names),
        "target_mean_from_train": target_mean,
        "target_std_from_train": target_std,
        "train_end_exclusive": str(TRAIN_END),
        "validation_end_exclusive": str(VALIDATION_END),
        "minimum_observed_pm25_in_lookback": 18,
        "minimum_numeric_observation_fraction_in_lookback": 0.75,
        "split_sizes": sizes,
    }
    names_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def build_model(input_shape: tuple[int, int], d_model: int, heads: int,
                blocks: int, ffn_dim: int, dropout: float, learning_rate: float):
    inputs = tf.keras.Input(shape=input_shape, name="past_24_hours")
    x = tf.keras.layers.Dense(d_model, name="input_projection")(inputs)
    pos = tf.keras.layers.Embedding(input_shape[0], d_model, name="position_embedding")(tf.range(input_shape[0]))
    x = x + tf.expand_dims(pos, 0)
    for i in range(blocks):
        attention = tf.keras.layers.MultiHeadAttention(
            num_heads=heads, key_dim=d_model // heads, dropout=dropout, name=f"attention_{i + 1}",
        )(x, x)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + attention)
        ff = tf.keras.layers.Dense(ffn_dim, activation="gelu")(x)
        ff = tf.keras.layers.Dropout(dropout)(ff)
        ff = tf.keras.layers.Dense(d_model)(ff)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + ff)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(
        len(HORIZONS), kernel_initializer="zeros", bias_initializer="zeros",
        name="pm25_residual_1_6_24_hours",
    )(x)
    model = tf.keras.Model(inputs, outputs, name="multi_station_pm25_transformer")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


def metrics(actual: np.ndarray, predicted: np.ndarray):
    err = predicted - actual
    denom = np.sum((actual - np.mean(actual, axis=0, keepdims=True)) ** 2, axis=0)
    return [{"MAE": float(np.mean(np.abs(err[:, i]))),
             "RMSE": float(np.sqrt(np.mean(err[:, i] ** 2))),
             "R2": float(1.0 - np.sum(err[:, i] ** 2) / denom[i])} for i in range(actual.shape[1])]


class EpochClock(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.seconds = []
    def on_epoch_begin(self, epoch, logs=None): self.start = time.perf_counter()
    def on_epoch_end(self, epoch, logs=None):
        elapsed = time.perf_counter() - self.start
        self.seconds.append(elapsed)
        if logs is not None:
            logs["epoch_seconds"] = elapsed


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def main(args):
    request_awake_during_training()
    started = time.perf_counter()
    metadata = prepare_data(args.raw_dir, args.data_dir, force=args.prepare_only or args.force_prepare)
    if args.prepare_only:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return
    tf.keras.utils.set_random_seed(args.seed_offset)
    train = load_npz(args.data_dir / "multi_train.npz")
    validation = load_npz(args.data_dir / "multi_validation.npz")
    test = load_npz(args.data_dir / "multi_test.npz")
    args.output.mkdir(parents=True, exist_ok=True)
    # Epoch caps differ by model size so the campaign stays within a planned
    # overnight CPU budget while still giving the larger models room to learn.
    grid = [(32, 1, 64, 80), (64, 2, 128, 40), (96, 3, 192, 28)]
    if args.grid_index >= 0:
        grid = [grid[args.grid_index]]
    seeds = args.seeds
    all_rows = []
    campaign_start = time.perf_counter()
    run_counter = 0
    for d_model, blocks, ffn, epoch_cap in grid:
        for seed in seeds:
            run_name = f"d{d_model}_b{blocks}_seed{seed}"
            run_dir = args.output / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            history_path = run_dir / "training_history.csv"
            weights_path = run_dir / "best_weights.npz"
            result_path = run_dir / "metrics.json"
            latest_checkpoint = run_dir / "last_epoch.weights.h5"
            best_checkpoint = run_dir / "best_model.weights.h5"
            if result_path.is_file() and weights_path.is_file() and not args.rerun:
                rows = json.loads(result_path.read_text(encoding="utf-8"))
                all_rows.extend(rows)
                print(f"Пропущен уже готовый запуск {run_name}", flush=True)
                continue
            if args.max_runs and run_counter >= args.max_runs:
                break
            run_counter += 1
            run_epochs = args.epochs if args.epochs > 0 else epoch_cap
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(seed)
            model = build_model((LOOKBACK, int(train["X"].shape[2])), d_model, 4, blocks, ffn, .15, .001)
            resume = False
            history_before_run = pd.DataFrame()
            if latest_checkpoint.is_file() and history_path.is_file() and history_path.stat().st_size > 0 and not args.rerun:
                try:
                    history_before_run = pd.read_csv(history_path)
                    if not history_before_run.empty:
                        model.load_weights(latest_checkpoint)
                        resume = True
                except Exception as exc:
                    print(f"Checkpoint {run_name} поврежден, запуск начнется заново: {exc}", flush=True)
                    history_before_run = pd.DataFrame()
            if resume:
                initial_epoch = len(history_before_run)
                if not best_checkpoint.is_file():
                    model.save_weights(best_checkpoint)
                print(f"Продолжение {run_name} с эпохи {initial_epoch + 1}/{run_epochs}", flush=True)
            else:
                initial_epoch = 0
                for stale_path in (latest_checkpoint, best_checkpoint, history_path):
                    if stale_path.exists():
                        stale_path.unlink()
            clock = EpochClock()
            stop = tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=args.patience, min_delta=1e-5,
                restore_best_weights=False, verbose=1,
            )
            history_before_run = pd.read_csv(history_path) if resume else pd.DataFrame()
            old_best = float(history_before_run["val_loss"].min()) if resume else None
            checkpoint_callbacks = [
                tf.keras.callbacks.ModelCheckpoint(
                    str(latest_checkpoint), save_best_only=False, save_weights_only=True,
                    save_freq="epoch", verbose=0,
                ),
                tf.keras.callbacks.ModelCheckpoint(
                    str(best_checkpoint), monitor="val_loss", mode="min", save_best_only=True,
                    save_weights_only=True, initial_value_threshold=old_best, verbose=0,
                ),
                tf.keras.callbacks.CSVLogger(str(history_path), append=resume),
            ]
            print(f"\nЗапуск {run_name}: {d_model=}, блоки={blocks}, эпохи до {run_epochs}, seed={seed}", flush=True)
            run_start = time.perf_counter()
            model.fit(
                train["X"], train["y"], validation_data=(validation["X"], validation["y"]),
                epochs=run_epochs, batch_size=args.batch_size, shuffle=True,
                initial_epoch=initial_epoch,
                callbacks=[clock, stop, *checkpoint_callbacks], verbose=2,
            )
            history = pd.read_csv(history_path)
            elapsed = float(history["epoch_seconds"].sum()) if "epoch_seconds" in history else time.perf_counter() - run_start
            model.load_weights(best_checkpoint)
            weights = {f"w{i:03d}": w for i, w in enumerate(model.get_weights())}
            np.savez_compressed(weights_path, **weights)
            pred_scaled = model.predict(test["X"], batch_size=max(args.batch_size, 512), verbose=0)
            last = test["last_observed_pm25"][:, None]
            pred = np.maximum(0, pred_scaled * metadata["target_std_from_train"] + last)
            actual = test["y"] * metadata["target_std_from_train"] + last
            summary = metrics(actual, pred)
            rows = []
            baseline = np.repeat(test["last_observed_pm25"][:, None], len(HORIZONS), axis=1)
            baseline_summary = metrics(actual, baseline)
            for h, score, baseline_score in zip(HORIZONS, summary, baseline_summary):
                rows.append({
                    "run": run_name, "d_model": d_model, "encoder_blocks": blocks,
                    "ffn_dim": ffn, "heads": 4, "seed": seed, "horizon_hours": h,
                    "epochs_completed": len(history), "best_epoch": int(history["val_loss"].idxmin() + 1),
                    "training_seconds": round(elapsed, 2), "examples": int(len(actual)), **score,
                    "last_observation_MAE": baseline_score["MAE"],
                    "last_observation_RMSE": baseline_score["RMSE"],
                })
            result_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
            pd.DataFrame({
                "timestamp": test["target_timestamp"], "station": test["station"],
                **{f"actual_{h}h": actual[:, i] for i, h in enumerate(HORIZONS)},
                **{f"prediction_{h}h": pred[:, i] for i, h in enumerate(HORIZONS)},
                "last_observation_baseline": test["last_observed_pm25"],
            }).to_csv(run_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(args.output / "experiment_results.csv", index=False, encoding="utf-8-sig")
            print(f"Завершен {run_name}: {elapsed/60:.1f} мин; эпох {len(history)}; всего серия { (time.perf_counter()-campaign_start)/3600:.2f} ч", flush=True)
        if args.max_runs and run_counter >= args.max_runs:
            break
    # Rebuild the overview from every saved run, including runs completed in earlier
    # sessions. This keeps the summary complete after a one-run pilot or a resume.
    consolidated_rows = []
    for metrics_path in sorted(args.output.glob("d*_b*_seed*/metrics.json")):
        consolidated_rows.extend(json.loads(metrics_path.read_text(encoding="utf-8")))
    if consolidated_rows:
        all_rows = consolidated_rows
    pd.DataFrame(all_rows).to_csv(args.output / "experiment_results.csv", index=False, encoding="utf-8-sig")
    print(f"\nИтого запусков: {len(set(r['run'] for r in all_rows))}; суммарное время серии: {(time.perf_counter()-campaign_start)/3600:.2f} ч")
    print(f"Время полного процесса: {(time.perf_counter()-started)/60:.1f} мин")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=0, help="Переопределить лимит эпох для пилота; 0 использует лимиты по модели")
    parser.add_argument("--patience", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed-offset", type=int, default=101)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73], help="Случайные начальные настройки для повторов")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--force-prepare", action="store_true")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--max-runs", type=int, default=0, help="Ограничить число запусков, 0 означает всю серию")
    parser.add_argument("--grid-index", type=int, default=-1, help="Пилот одной архитектуры: 0, 1 или 2; по умолчанию вся сетка")
    main(parser.parse_args())
