"""Однократная подготовка файлов модели для приложения прогноза.

Скрипт берёт выбранную на неделе 5 архитектуру Transformer (d_model=32, 1 блок
Encoder, seed 17/42/73), восстанавливает её в TensorFlow точно так же, как при
обучении, и сохраняет в папку model_assets:

* веса трёх моделей в формате numpy (включая фиксированное позиционное
  представление, которое в коде обучения создавалось как константа);
* параметры нормировки каждой из 12 станций (медианы, средние, стандартные
  отклонения по train-периоду), как в week4_long_experiment.py;
* диапазоны значений обучающих данных - для предупреждений в приложении.

Затем проверяет, что numpy-версия модели (forecast_core.py) даёт те же прогнозы,
что и TensorFlow, и что они совпадают с сохранёнными test_predictions.csv.

Запускать нужно один раз (требуется TensorFlow). Само приложение TensorFlow
не использует.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
WEEK4 = BASE.parent / "04_Неделя_4_Transfromer" / "week 4_ 7"
RUNS_DIR = WEEK4 / "results" / "long_experiment"
ASSETS = BASE / "model_assets"
SEEDS = (17, 42, 73)

sys.path.insert(0, str(WEEK4))
sys.path.insert(0, str(BASE))


def export_weights(w4, tf, metadata):
    exported = []
    for seed in SEEDS:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model = w4.build_model((w4.LOOKBACK, metadata["input_features"]), 32, 4, 1, 64, .15, .001)
        model.load_weights(RUNS_DIR / f"d32_b1_seed{seed}" / "best_model.weights.h5")
        # Вход attention = Dense(X) + позиционная константа. При нулевом X Dense
        # выдаёт свой bias, поэтому константа = выход - bias.
        probe = tf.keras.Model(model.input, model.get_layer("attention_1").input[0])
        zeros = np.zeros((1, w4.LOOKBACK, metadata["input_features"]), dtype=np.float32)
        proj_bias = model.get_layer("input_projection").get_weights()[1]
        position = probe.predict(zeros, verbose=0)[0] - proj_bias

        att = model.get_layer("attention_1").get_weights()
        ln1, ln2 = [l for l in model.layers if l.name.startswith("layer_normalization")]
        ffn1, ffn2 = model.get_layer("dense"), model.get_layer("dense_1")
        weights = {
            "in_w": model.get_layer("input_projection").get_weights()[0], "in_b": proj_bias,
            "position": position,
            "q_w": att[0], "q_b": att[1], "k_w": att[2], "k_b": att[3],
            "v_w": att[4], "v_b": att[5], "o_w": att[6], "o_b": att[7],
            "ln1_g": ln1.get_weights()[0], "ln1_b": ln1.get_weights()[1],
            "ff1_w": ffn1.get_weights()[0], "ff1_b": ffn1.get_weights()[1],
            "ff2_w": ffn2.get_weights()[0], "ff2_b": ffn2.get_weights()[1],
            "ln2_g": ln2.get_weights()[0], "ln2_b": ln2.get_weights()[1],
            "out_w": model.get_layer("pm25_residual_1_6_24_hours").get_weights()[0],
            "out_b": model.get_layer("pm25_residual_1_6_24_hours").get_weights()[1],
        }
        np.savez_compressed(ASSETS / f"transformer_d32_seed{seed}.npz",
                            **{k: np.asarray(v, dtype=np.float32) for k, v in weights.items()})
        exported.append((seed, model))
        print(f"Сохранены веса seed {seed}")
    return exported


def export_normalization(w4, metadata):
    stations = {}
    raw_frames = []
    for name in metadata["stations"]:
        path = next((WEEK4 / "data" / "stations").glob(f"PRSA_Data_{name}_*.csv"))
        df = pd.read_csv(path)
        df.index = pd.to_datetime(df[["year", "month", "day", "hour"]])
        train = df.index < w4.TRAIN_END
        medians = df.loc[train, w4.NUMERIC].median()
        filled = df[w4.NUMERIC].ffill(limit=3).fillna(medians)
        means = filled.loc[train].mean()
        stds = filled.loc[train].std(ddof=0).replace(0, 1.0)
        stations[name] = {"median": medians.to_dict(), "mean": means.to_dict(), "std": stds.to_dict()}
        raw_frames.append(df.loc[train, w4.NUMERIC])
    raw = pd.concat(raw_frames)
    ranges = {col: {"p01": float(raw[col].quantile(.001)), "p99": float(raw[col].quantile(.999)),
                    "min": float(raw[col].min()), "max": float(raw[col].max())} for col in w4.NUMERIC}
    payload = {
        "stations": metadata["stations"],
        "numeric_columns": w4.NUMERIC,
        "compass": w4.COMPASS,
        "lookback_hours": w4.LOOKBACK,
        "horizons_hours": list(w4.HORIZONS),
        "target_std_from_train": metadata["target_std_from_train"],
        "station_normalization": stations,
        "training_ranges": ranges,
        "seeds": list(SEEDS),
        "source": "UCI Beijing Multi-Site Air Quality, train-период до 2016-01-01",
    }
    (ASSETS / "normalization.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Сохранены параметры нормировки")


def verify(exported, metadata):
    import forecast_core as core
    test = np.load(WEEK4 / "data" / "multi_station_windows" / "multi_test.npz")
    n = 3000
    x, last = test["X"][:n], test["last_observed_pm25"][:n]
    model_set = core.load_models(ASSETS)
    for (seed, tf_model), np_model in zip(exported, model_set.models):
        tf_res = tf_model.predict(x, verbose=0)
        np_res = core.transformer_forward(np_model, x)
        diff_tf = float(np.abs(tf_res - np_res).max() * metadata["target_std_from_train"])
        ref = pd.read_csv(RUNS_DIR / f"d32_b1_seed{seed}" / "test_predictions.csv", nrows=n)
        pred = np.maximum(0, np_res * metadata["target_std_from_train"] + last[:, None])
        diff_ref = float(np.abs(pred - ref[["prediction_1h", "prediction_6h", "prediction_24h"]].to_numpy()).max())
        print(f"seed {seed}: расхождение numpy vs TensorFlow {diff_tf:.5f} мкг/м³, "
              f"vs test_predictions.csv {diff_ref:.5f} мкг/м³")
        if diff_tf > 0.01 or diff_ref > 0.01:
            raise SystemExit("Проверка не пройдена: numpy-модель не совпадает с обученной")
    print("Проверка пройдена: прогнозы приложения совпадают с обученной моделью")


def main():
    import tensorflow as tf
    import week4_long_experiment as w4
    ASSETS.mkdir(exist_ok=True)
    metadata = json.loads((WEEK4 / "data" / "multi_station_windows" / "metadata.json").read_text(encoding="utf-8"))
    export_normalization(w4, metadata)
    exported = export_weights(w4, tf, metadata)
    verify(exported, metadata)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
