"""Неделя 3: базовые прогнозы и обучение LSTM для PM2.5 на час вперед.

По умолчанию скрипт читает окна из data и сохраняет лучший запуск на 60 эпох
с ранней остановкой в results/experiment_60_epochs_hidden16.
Реализация LSTM использует только NumPy, без PyTorch и TensorFlow.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
BASELINE_NAMES = ("Медиана обучения", "Последнее измерение", "Тот же час вчера")
LSTM_NAME = "LSTM"


class NumpyLSTM:
    """Однослойная LSTM с полносвязным выходом и ручным BPTT."""

    def __init__(self, input_size: int, hidden_size: int, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.hidden_size = hidden_size
        self.wx = rng.normal(0, 1 / np.sqrt(input_size), (input_size, 4 * hidden_size))
        self.wh = rng.normal(0, 1 / np.sqrt(hidden_size), (hidden_size, 4 * hidden_size))
        self.b = np.zeros(4 * hidden_size, dtype=np.float64)
        self.b[hidden_size:2 * hidden_size] = 1.0
        self.wo = rng.normal(0, 1 / np.sqrt(hidden_size), (hidden_size, 1))
        self.bo = np.zeros(1, dtype=np.float64)
        self.parameters = {"wx": self.wx, "wh": self.wh, "b": self.b,
                           "wo": self.wo, "bo": self.bo}
        self.first_moment = {key: np.zeros_like(value) for key, value in self.parameters.items()}
        self.second_moment = {key: np.zeros_like(value) for key, value in self.parameters.items()}
        self.step = 0

    def forward(self, x: np.ndarray, keep_cache: bool = False):
        batch, steps, _ = x.shape
        h = np.zeros((batch, self.hidden_size), dtype=np.float64)
        c = np.zeros_like(h)
        cache = []
        for t in range(steps):
            h_prev, c_prev = h, c
            z = x[:, t, :] @ self.wx + h_prev @ self.wh + self.b
            i_raw, f_raw, g_raw, o_raw = np.split(z, 4, axis=1)
            i = 1.0 / (1.0 + np.exp(-np.clip(i_raw, -40, 40)))
            f = 1.0 / (1.0 + np.exp(-np.clip(f_raw, -40, 40)))
            g = np.tanh(g_raw)
            o = 1.0 / (1.0 + np.exp(-np.clip(o_raw, -40, 40)))
            c = f * c_prev + i * g
            h = o * np.tanh(c)
            if keep_cache:
                cache.append((x[:, t, :], h_prev, c_prev, i, f, g, o, c))
        prediction = (h @ self.wo + self.bo).ravel()
        return prediction, (cache, h) if keep_cache else None

    def predict(self, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
        outputs = []
        for start in range(0, len(x), batch_size):
            prediction, _ = self.forward(x[start:start + batch_size].astype(np.float64))
            outputs.append(prediction)
        return np.concatenate(outputs)

    def train_batch(self, x: np.ndarray, y: np.ndarray, learning_rate: float,
                    clip_norm: float = 5.0) -> float:
        prediction, (cache, final_h) = self.forward(x, keep_cache=True)
        batch = len(y)
        error = prediction - y
        gradients = {key: np.zeros_like(value) for key, value in self.parameters.items()}
        dy = (2.0 / batch) * error[:, None]
        gradients["wo"] = final_h.T @ dy
        gradients["bo"] = dy.sum(axis=0)
        dh = dy @ self.wo.T
        dc_future = np.zeros_like(dh)

        for x_t, h_prev, c_prev, i, f, g, o, c in reversed(cache):
            tanh_c = np.tanh(c)
            do = dh * tanh_c
            dc = dc_future + dh * o * (1.0 - tanh_c * tanh_c)
            df = dc * c_prev
            di = dc * g
            dg = dc * i
            dz = np.concatenate((
                di * i * (1.0 - i),
                df * f * (1.0 - f),
                dg * (1.0 - g * g),
                do * o * (1.0 - o),
            ), axis=1)
            gradients["wx"] += x_t.T @ dz
            gradients["wh"] += h_prev.T @ dz
            gradients["b"] += dz.sum(axis=0)
            dh = dz @ self.wh.T
            dc_future = dc * f

        norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
        if norm > clip_norm:
            factor = clip_norm / (norm + 1e-12)
            gradients = {key: value * factor for key, value in gradients.items()}

        self.step += 1
        beta1, beta2, epsilon = 0.9, 0.999, 1e-8
        for key, parameter in self.parameters.items():
            grad = gradients[key]
            m, v = self.first_moment[key], self.second_moment[key]
            m *= beta1
            m += (1.0 - beta1) * grad
            v *= beta2
            v += (1.0 - beta2) * grad * grad
            m_hat = m / (1.0 - beta1 ** self.step)
            v_hat = v / (1.0 - beta2 ** self.step)
            parameter -= learning_rate * m_hat / (np.sqrt(v_hat) + epsilon)
        return float(np.mean(error * error))

    def state(self) -> dict[str, np.ndarray]:
        return {key: value.copy() for key, value in self.parameters.items()}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        for key, value in state.items():
            self.parameters[key][...] = value


def read_split(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    required = {"X", "y", "y_raw", "target_timestamp", "feature_names"}
    absent = required - data.keys()
    if absent:
        raise ValueError(f"В {path.name} нет полей {sorted(absent)}")
    if data["X"].ndim != 3 or data["X"].shape[1] != 24:
        raise ValueError(f"Ожидались окна вида (примеры, 24 часа, признаки): {data['X'].shape}")
    if not (len(data["X"]) == len(data["y"]) == len(data["y_raw"]) == len(data["target_timestamp"])):
        raise ValueError(f"Размеры массивов в {path.name} не совпадают")
    if not np.isfinite(data["X"]).all() or not np.isfinite(data["y"]).all():
        raise ValueError(f"В {path.name} есть NaN или бесконечные значения")
    return data


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error * error))),
        "R2": float(1.0 - np.sum(error * error) / denominator) if denominator else float("nan"),
    }


def to_raw(scale_values: np.ndarray, params: dict) -> np.ndarray:
    return np.maximum(0.0, scale_values * params["target_std"] + params["target_mean"])


def baselines(data: dict[str, np.ndarray], params: dict, median: float) -> dict[str, np.ndarray]:
    x = data["X"]
    names = data["feature_names"].tolist()
    pm_index = names.index("PM2.5")
    missing_index = names.index("PM2.5_missing")
    observed = x[:, :, missing_index] < 0.5
    steps = np.broadcast_to(np.arange(x.shape[1]), observed.shape)
    last_pos = np.where(observed, steps, -1).max(axis=1)
    if np.any(last_pos < 0):
        raise ValueError("В окне отсутствует наблюдение PM2.5 для базового прогноза")
    row = np.arange(len(x))
    pm_mean = float(params["input_means"]["PM2.5"])
    pm_std = float(params["input_stds"]["PM2.5"])
    last = x[row, last_pos, pm_index] * pm_std + pm_mean
    yesterday_observed = observed[:, 0]
    yesterday = x[:, 0, pm_index] * pm_std + pm_mean
    yesterday = np.where(yesterday_observed, yesterday, last)
    return {
        BASELINE_NAMES[0]: np.full(len(x), median, dtype=np.float64),
        BASELINE_NAMES[1]: np.maximum(0.0, last.astype(np.float64)),
        BASELINE_NAMES[2]: np.maximum(0.0, yesterday.astype(np.float64)),
    }


def train_model(train: dict, validation: dict, params: dict, output_dir: Path,
                epochs: int, patience: int, batch_size: int, hidden_size: int,
                learning_rate: float, seed: int) -> tuple[NumpyLSTM, list[dict]]:
    model = NumpyLSTM(train["X"].shape[2], hidden_size, seed)
    rng = np.random.default_rng(seed)
    best_rmse = float("inf")
    best_epoch = 0
    best_state = model.state()
    stale_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        order = rng.permutation(len(train["y"]))
        losses = []
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch_x = train["X"][indices].astype(np.float64, copy=False)
            batch_y = train["y"][indices].astype(np.float64, copy=False)
            losses.append(model.train_batch(batch_x, batch_y, learning_rate))
        val_scaled = model.predict(validation["X"])
        val_raw = to_raw(val_scaled, params)
        val_rmse = metrics(validation["y_raw"], val_raw)["RMSE"]
        record = {
            "epoch": epoch,
            "train_mse_scaled": float(np.mean(losses)),
            "validation_RMSE_ug_m3": val_rmse,
            "seconds": time.perf_counter() - started,
        }
        history.append(record)
        print(f"Эпоха {epoch:02d}/{epochs}: train MSE={record['train_mse_scaled']:.4f}, "
              f"проверка RMSE={val_rmse:.3f} мкг/м³, {record['seconds']:.1f} с")
        if val_rmse < best_rmse - 1e-4:
            best_rmse = val_rmse
            best_epoch = epoch
            best_state = model.state()
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                print(f"Остановка без улучшения после {patience} эпох.")
                break

    model.load_state(best_state)
    print(f"Выбраны веса эпохи {best_epoch}, проверочная RMSE={best_rmse:.3f} мкг/м³.")
    np.savez_compressed(output_dir / "lstm_weights.npz", **model.state())
    return model, history


def save_metrics(splits: dict, model: NumpyLSTM, params: dict, output_dir: Path,
                 train_median: float, save_predictions: bool = True) -> list[dict]:
    rows = []
    predictions_for_test = None
    for split, data in splits.items():
        predictions = baselines(data, params, train_median)
        predictions[LSTM_NAME] = to_raw(model.predict(data["X"]), params)
        for model_name, predicted in predictions.items():
            row = {"split": split, "model": model_name, "examples": len(data["y_raw"])}
            row.update(metrics(data["y_raw"], predicted))
            rows.append(row)
        if split == "test":
            predictions_for_test = predictions

    pd.DataFrame(rows).to_csv(output_dir / "metrics_by_split.csv", index=False, encoding="utf-8-sig")
    if save_predictions and predictions_for_test is not None:
        test = splits["test"]
        frame = pd.DataFrame({
            "target_timestamp": pd.to_datetime(test["target_timestamp"]),
            "PM2.5_actual": test["y_raw"],
            "prediction_LSTM": predictions_for_test[LSTM_NAME],
            "prediction_last_observation": predictions_for_test[BASELINE_NAMES[1]],
            "prediction_same_hour_yesterday": predictions_for_test[BASELINE_NAMES[2]],
        })
        frame.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    return rows


def make_plots(history: list[dict], rows: list[dict], predictions_path: Path, output_dir: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 180})

    hist = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), layout="constrained")
    axes[0].plot(hist["epoch"], hist["train_mse_scaled"], marker="o", ms=3, color="#2364AA")
    axes[0].set(title="Ошибка на обучении", xlabel="Эпоха", ylabel="MSE, стандартизированная цель")
    axes[1].plot(hist["epoch"], hist["validation_RMSE_ug_m3"], marker="o", ms=3, color="#DD902C")
    axes[1].set(title="Ошибка на проверке", xlabel="Эпоха", ylabel="RMSE, мкг/м³")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(output_dir / "01_training_history.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    frame = pd.read_csv(predictions_path, parse_dates=["target_timestamp"])
    daily = frame.set_index("target_timestamp").resample("D").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.0), layout="constrained")
    ax.plot(daily.index, daily["PM2.5_actual"], label="Факт", color="#243746", lw=1.1)
    ax.plot(daily.index, daily["prediction_LSTM"], label="LSTM", color="#2364AA", lw=1.0)
    ax.plot(daily.index, daily["prediction_last_observation"], label="Последнее измерение",
            color="#DD902C", lw=0.8, alpha=0.8)
    ax.set(title="Средняя PM2.5 за день на тестовом периоде", ylabel="мкг/м³")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, ncol=3)
    fig.savefig(output_dir / "02_test_forecast.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)

    test_rows = [row for row in rows if row["split"] == "test"]
    labels = [row["model"] for row in test_rows]
    values = [row["RMSE"] for row in test_rows]
    colors = ["#8493A0" if label != LSTM_NAME else "#2364AA" for label in labels]
    fig, ax = plt.subplots(figsize=(9.0, 3.6), layout="constrained")
    bars = ax.barh(labels, values, color=colors)
    ax.invert_yaxis()
    ax.set(title="Сравнение моделей на тесте", xlabel="RMSE, мкг/м³")
    ax.grid(axis="x", alpha=0.2)
    for bar, value in zip(bars, values):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f"  {value:.2f}", va="center", fontsize=9)
    fig.savefig(output_dir / "03_test_rmse.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(data_dir: Path, output_dir: Path, epochs: int, patience: int, batch_size: int,
         hidden_size: int, learning_rate: float, seed: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    params_path = data_dir / "preprocessing_parameters.json"
    if not params_path.is_file():
        raise SystemExit(f"Не найдены параметры подготовки данных: {params_path}")
    params = json.loads(params_path.read_text(encoding="utf-8"))
    splits = {name: read_split(data_dir / f"windows_{name}.npz") for name in SPLITS}
    feature_count = len(params["feature_names"])
    for split, data in splits.items():
        if data["X"].shape[2] != feature_count or data["feature_names"].tolist() != params["feature_names"]:
            raise ValueError(f"Список входов в {split} не совпадает с preprocessing_parameters.json")

    train_median = float(np.median(splits["train"]["y_raw"]))
    model, history = train_model(
        splits["train"], splits["validation"], params, output_dir,
        epochs=epochs, patience=patience, batch_size=batch_size,
        hidden_size=hidden_size, learning_rate=learning_rate, seed=seed,
    )
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False, encoding="utf-8-sig")
    rows = save_metrics(splits, model, params, output_dir, train_median)
    make_plots(history, rows, output_dir / "test_predictions.csv", output_dir)

    configuration = {
        "model": "Однослойная LSTM на NumPy, 24 шага истории, один выход",
        "implementation": "NumPy, ручное распространение ошибки по времени и Adam",
        "lookback_hours": 24, "horizon_hours": 1, "input_features": feature_count,
        "hidden_size": hidden_size, "epochs_requested": epochs,
        "epochs_completed": len(history), "best_epoch": int(np.argmin(
            [item["validation_RMSE_ug_m3"] for item in history]) + 1),
        "batch_size": batch_size, "learning_rate": learning_rate,
        "early_stopping_patience": patience, "seed": seed,
        "target_mean": params["target_mean"], "target_std": params["target_std"],
        "training_median_ug_m3": train_median,
        "target_period": "следующий час",
        "split_sizes": {name: len(data["y_raw"]) for name, data in splits.items()},
        "prediction_postprocessing": "прогноз ограничен снизу нулем, единицы мкг/м³",
    }
    (output_dir / "model_configuration.json").write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nМетрики на тестовом периоде:")
    table = pd.DataFrame([row for row in rows if row["split"] == "test"])
    print(table[["model", "MAE", "RMSE", "R2"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Результаты записаны в {output_dir}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "data")
    parser.add_argument("--output", type=Path, default=BASE / "results" / "experiment_60_epochs_hidden16")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for split in SPLITS:
        required_file = args.data / f"windows_{split}.npz"
        if not required_file.is_file():
            raise SystemExit(f"Не найден файл {required_file}. Нужна папка data недели 2.")
    main(args.data, args.output, args.epochs, args.patience, args.batch_size,
         args.hidden_size, args.learning_rate, args.seed)
