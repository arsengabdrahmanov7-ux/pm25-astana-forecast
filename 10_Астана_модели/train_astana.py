"""Обучение LSTM и Transformer для прогноза PM2.5 в Астане на 1, 6 и 24 часа.

Для каждой архитектуры и каждого seed сравниваются три варианта:

* astana     - обучение только на измерениях Астаны;
* beijing    - обучение только на 12 станциях Пекина и проверка в Астане
               без дообучения (перенос «как есть»);
* finetune   - модель, обученная на Пекине, дообучается на Астане.

Веса выбираются по validation (ранняя остановка), test используется только
для итоговой оценки. Каждый запуск сохраняется в results/runs и при повторном
запуске пропускается, поэтому обучение можно прерывать и продолжать.

Запуск:  python train_astana.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent
sys.path.insert(0, str(BASE))

import features as ft  # noqa: E402
import numpy_models  # noqa: E402

ASTANA_FILE = PROJECT / "09_Астана_данные" / "data" / "astana_hourly.csv"
BEIJING_DIR = PROJECT / "04_Неделя_4_Transfromer" / "week 4_ 7" / "data" / "stations"
RUNS = BASE / "results" / "runs"
CACHE = BASE / "data"

# Разбиение Астаны по времени целевого часа (местное время).
ASTANA_TRAIN_END = "2023-07-01"
ASTANA_VALIDATION_END = "2024-05-01"
# Разбиение Пекина - как в неделях 2-4.
BEIJING_TRAIN_END = "2016-01-01"
BEIJING_VALIDATION_END = "2016-09-01"
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
SEEDS = (17, 42, 73)
ARCHITECTURES = ("lstm", "transformer")


# ------------------------------------------------------------------ данные

def load_astana() -> pd.DataFrame:
    data = pd.read_csv(ASTANA_FILE, parse_dates=["time_utc", "time_local"])
    measured = data["PM2.5"].notna()
    data = data.loc[measured.idxmax():measured[::-1].idxmax()]
    return data.set_index("time_local")[ft.NUMERIC + ["WDIR"]]


def astana_windows() -> tuple[dict, dict]:
    frame = load_astana()
    scaler = ft.fit_scaler(frame, np.asarray(frame.index < pd.Timestamp(ASTANA_TRAIN_END)))
    return ft.make_windows(frame, scaler, ASTANA_TRAIN_END, ASTANA_VALIDATION_END), scaler


def beijing_windows() -> dict:
    """Окна 12 станций Пекина с тем же набором признаков, что у Астаны."""
    cache = CACHE / "beijing_windows.npz"
    if cache.is_file():
        with np.load(cache) as f:
            return {s: {"X": f[f"{s}_X"], "y": f[f"{s}_y"]} for s in ("train", "validation")}
    parts = {"train": {"X": [], "y": []}, "validation": {"X": [], "y": []}}
    angles = {name: 360.0 * i / len(COMPASS) for i, name in enumerate(COMPASS)}
    for path in sorted(BEIJING_DIR.glob("PRSA_Data_*.csv")):
        raw = pd.read_csv(path)
        raw.index = pd.DatetimeIndex(pd.to_datetime(raw[["year", "month", "day", "hour"]]))
        frame = raw.sort_index()[ft.NUMERIC].apply(pd.to_numeric, errors="coerce")
        frame["WDIR"] = raw.sort_index()["wd"].map(angles)
        scaler = ft.fit_scaler(frame, np.asarray(frame.index < pd.Timestamp(BEIJING_TRAIN_END)))
        windows = ft.make_windows(frame, scaler, BEIJING_TRAIN_END, BEIJING_VALIDATION_END)
        for split in parts:
            parts[split]["X"].append(windows[split]["X"])
            parts[split]["y"].append(windows[split]["y"])
        print(f"Пекин: подготовлена станция {path.stem.split('_')[2]}", flush=True)
    result = {s: {k: np.concatenate(v) for k, v in d.items()} for s, d in parts.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"{s}_{k}": v for s, d in result.items() for k, v in d.items()})
    return result


# ------------------------------------------------------------------ модели

class AddPosition(tf.keras.layers.Layer):
    """Обучаемое позиционное представление для 24 часов истории."""

    def build(self, input_shape):
        self.position = self.add_weight(name="position", shape=(input_shape[1], input_shape[2]),
                                        initializer=tf.keras.initializers.RandomNormal(stddev=0.02))

    def call(self, inputs):
        return inputs + self.position


def build_model(architecture: str, feature_count: int, learning_rate: float) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(ft.LOOKBACK, feature_count), name="past_24_hours")
    if architecture == "lstm":
        x = tf.keras.layers.LSTM(32, name="lstm")(inputs)
        x = tf.keras.layers.Dropout(0.1)(x)
    elif architecture == "transformer":
        d_model, heads, ffn, dropout = 32, 4, 64, 0.1
        x = tf.keras.layers.Dense(d_model, name="in_proj")(inputs)
        x = AddPosition(name="position")(x)
        attention = tf.keras.layers.MultiHeadAttention(num_heads=heads, key_dim=d_model // heads,
                                                       dropout=dropout, name="attention")(x, x)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="ln1")(x + attention)
        ff = tf.keras.layers.Dense(ffn, activation="gelu", name="ff1")(x)
        ff = tf.keras.layers.Dropout(dropout)(ff)
        ff = tf.keras.layers.Dense(d_model, name="ff2")(ff)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6, name="ln2")(x + ff)
        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        x = tf.keras.layers.Dropout(dropout)(x)
    else:
        raise ValueError(architecture)
    # Нулевая инициализация выхода: до обучения модель совпадает с прогнозом «как сейчас».
    outputs = tf.keras.layers.Dense(len(ft.HORIZONS), kernel_initializer="zeros", name="out")(x)
    model = tf.keras.Model(inputs, outputs, name=architecture)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate, clipnorm=1.0), loss="mse")
    return model


def export_weights(model: tf.keras.Model, architecture: str) -> dict:
    out_w, out_b = model.get_layer("out").get_weights()
    if architecture == "lstm":
        kernel, recurrent, bias = model.get_layer("lstm").get_weights()
        return {"kernel": kernel, "recurrent": recurrent, "bias": bias, "out_w": out_w, "out_b": out_b}
    att = model.get_layer("attention").get_weights()
    names = ["q_w", "q_b", "k_w", "k_b", "v_w", "v_b", "o_w", "o_b"]
    weights = dict(zip(names, att))
    weights["in_w"], weights["in_b"] = model.get_layer("in_proj").get_weights()
    weights["position"] = model.get_layer("position").get_weights()[0]
    weights["ln1_g"], weights["ln1_b"] = model.get_layer("ln1").get_weights()
    weights["ff1_w"], weights["ff1_b"] = model.get_layer("ff1").get_weights()
    weights["ff2_w"], weights["ff2_b"] = model.get_layer("ff2").get_weights()
    weights["ln2_g"], weights["ln2_b"] = model.get_layer("ln2").get_weights()
    weights["out_w"], weights["out_b"] = out_w, out_b
    return weights


def fit(model, train, validation, epochs, patience, batch_size, log_path):
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, min_delta=1e-5,
                                            restore_best_weights=True)
    started = time.perf_counter()
    history = model.fit(train["X"], train["y"], validation_data=(validation["X"], validation["y"]),
                        epochs=epochs, batch_size=batch_size, shuffle=True, callbacks=[stop], verbose=0)
    table = pd.DataFrame(history.history)
    table.insert(0, "epoch", np.arange(1, len(table) + 1))
    table.to_csv(log_path, index=False)
    return {"epochs_completed": int(len(table)), "best_epoch": int(table["val_loss"].idxmin() + 1),
            "best_val_loss": float(table["val_loss"].min()), "training_seconds": round(time.perf_counter() - started, 1)}


# ------------------------------------------------------------------ оценка

def score(actual, predicted):
    error = predicted - actual
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    return {"MAE": float(np.mean(np.abs(error))), "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "R2": float(1 - np.sum(error ** 2) / denominator), "bias": float(np.mean(error))}


def evaluate(weights, architecture, split, target_std):
    raw = numpy_models.FORWARD[architecture](weights, split["X"])
    predicted = np.maximum(0.0, split["last"][:, None] + raw * target_std)
    rows = []
    for i, horizon in enumerate(ft.HORIZONS):
        rows.append({"horizon_hours": horizon, **score(split["actual"][:, i], predicted[:, i]),
                     "baseline_RMSE": score(split["actual"][:, i], split["last"])["RMSE"],
                     "baseline_MAE": score(split["actual"][:, i], split["last"])["MAE"]})
    return predicted, rows


def save_run(run_dir, model, architecture, regime, seed, info, astana, target_std):
    weights = export_weights(model, architecture)
    # Проверка: расчёт на NumPy должен совпадать с Keras.
    sample = astana["test"]["X"][:512]
    difference = float(np.abs(model.predict(sample, verbose=0) - numpy_models.FORWARD[architecture](weights, sample)).max())
    if difference > 1e-3:
        raise SystemExit(f"NumPy-версия {architecture} расходится с Keras: {difference}")
    np.savez_compressed(run_dir / "weights.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in weights.items()})
    metrics = {"architecture": architecture, "regime": regime, "seed": seed, **info,
               "numpy_vs_keras_max_difference": difference}
    for split in ("validation", "test"):
        predicted, rows = evaluate(weights, architecture, astana[split], target_std)
        metrics[split] = rows
        np.save(run_dir / f"{split}_predictions.npy", predicted.astype(np.float32))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    test = {row["horizon_hours"]: row for row in metrics["test"]}
    print(f"  {architecture:11s} {regime:8s} seed {seed}: эпох {info['epochs_completed']}, лучшая {info['best_epoch']}, "
          + ", ".join(f"{h} ч RMSE {test[h]['RMSE']:.2f} (baseline {test[h]['baseline_RMSE']:.2f})" for h in ft.HORIZONS)
          + f", {info['training_seconds']:.0f} с", flush=True)


def main(args):
    astana, scaler = astana_windows()
    target_std = scaler["target_std"]
    sizes = {split: int(len(part["y"])) for split, part in astana.items()}
    print(f"Астана: окна {sizes}, признаков {astana['train']['X'].shape[2]}, target_std {target_std:.2f}", flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    (BASE / "results" / "astana_scaler.json").write_text(json.dumps({
        **scaler, "feature_names": ft.FEATURE_NAMES, "horizons_hours": list(ft.HORIZONS),
        "lookback_hours": ft.LOOKBACK, "train_end": ASTANA_TRAIN_END, "validation_end": ASTANA_VALIDATION_END,
        "split_sizes": sizes}, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez_compressed(BASE / "results" / "astana_test_reference.npz", actual=astana["test"]["actual"],
                        last=astana["test"]["last"], time=astana["test"]["time"])
    np.savez_compressed(BASE / "results" / "astana_validation_reference.npz", actual=astana["validation"]["actual"],
                        last=astana["validation"]["last"], time=astana["validation"]["time"])
    beijing = None
    feature_count = astana["train"]["X"].shape[2]
    for architecture in args.architectures:
        for seed in args.seeds:
            folders = {regime: RUNS / f"{architecture}_{regime}_seed{seed}" for regime in ("astana", "beijing", "finetune")}
            # 1. Только Астана.
            if not (folders["astana"] / "metrics.json").is_file():
                folders["astana"].mkdir(parents=True, exist_ok=True)
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model = build_model(architecture, feature_count, 5e-4)
                info = fit(model, astana["train"], astana["validation"], 60, 8, 128, folders["astana"] / "history.csv")
                save_run(folders["astana"], model, architecture, "astana", seed, info, astana, target_std)
            # 2. Только Пекин (перенос без дообучения).
            keras_file = folders["beijing"] / "model.weights.h5"
            if not (folders["beijing"] / "metrics.json").is_file() or not keras_file.is_file():
                beijing = beijing or beijing_windows()
                folders["beijing"].mkdir(parents=True, exist_ok=True)
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model = build_model(architecture, feature_count, 5e-4)
                info = fit(model, beijing["train"], beijing["validation"], 20, 4, 256, folders["beijing"] / "history.csv")
                model.save_weights(keras_file)
                save_run(folders["beijing"], model, architecture, "beijing", seed, info, astana, target_std)
            # 3. Пекин + дообучение на Астане.
            if not (folders["finetune"] / "metrics.json").is_file():
                folders["finetune"].mkdir(parents=True, exist_ok=True)
                tf.keras.backend.clear_session()
                tf.keras.utils.set_random_seed(seed)
                model = build_model(architecture, feature_count, 1e-4)
                model.load_weights(keras_file)
                info = fit(model, astana["train"], astana["validation"], 60, 8, 128, folders["finetune"] / "history.csv")
                save_run(folders["finetune"], model, architecture, "finetune", seed, info, astana, target_std)
    print("Обучение завершено. Запустите evaluate_astana.py для сводки.")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architectures", nargs="+", default=list(ARCHITECTURES), choices=ARCHITECTURES)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    main(parser.parse_args())
