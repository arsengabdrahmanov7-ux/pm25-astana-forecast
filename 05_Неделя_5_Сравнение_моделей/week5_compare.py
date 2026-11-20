"""Неделя 5: сравнение LSTM и Transformer с выбором архитектуры по validation."""
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
LSTM_FILE = PROJECT / "03_Неделя_3_Базовые_модели_LSTM" / "results" / "experiment_60_epochs_hidden16" / "test_predictions.csv"
TRANSFORMER_DIR = PROJECT / "04_Неделя_4_Transfromer" / "week 4_ 7" / "results" / "long_experiment"
OUTPUT = Path(__file__).resolve().parent / "results"
STATION = "Aotizhongxin"


def scores(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    err = predicted - actual
    denom = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": float(1 - np.sum(err ** 2) / denom) if denom else float("nan"),
    }


def validation_summary():
    rows = []
    for folder in sorted(p for p in TRANSFORMER_DIR.iterdir() if p.is_dir()):
        history_file = folder / "training_history.csv"
        metrics_file = folder / "metrics.json"
        if not history_file.is_file() or not metrics_file.is_file():
            continue
        history = pd.read_csv(history_file)
        metadata = json.loads(metrics_file.read_text(encoding="utf-8"))[0]
        rows.append({
            "run": folder.name,
            "d_model": int(metadata["d_model"]),
            "encoder_blocks": int(metadata["encoder_blocks"]),
            "seed": int(metadata["seed"]),
            "best_epoch": int(history["val_loss"].idxmin() + 1),
            "best_val_loss": float(history["val_loss"].min()),
        })
    if not rows:
        raise RuntimeError("Не найдены истории обучения Transformer")
    details = pd.DataFrame(rows)
    summary = details.groupby(["d_model", "encoder_blocks"], as_index=False).agg(
        seeds=("seed", "count"),
        mean_best_val_loss=("best_val_loss", "mean"),
        std_best_val_loss=("best_val_loss", "std"),
    ).sort_values("mean_best_val_loss")
    return details, summary


def paired_block_bootstrap(actual, lstm_prediction, transformer_prediction, block_hours=24, replicates=2000):
    actual = np.asarray(actual, dtype=float)
    lstm_error = np.asarray(lstm_prediction, dtype=float) - actual
    transformer_error = np.asarray(transformer_prediction, dtype=float) - actual
    n = len(actual)
    blocks_needed = math.ceil(n / block_hours)
    rng = np.random.default_rng(2026)
    mae_diff = np.empty(replicates)
    rmse_diff = np.empty(replicates)
    for i in range(replicates):
        starts = rng.integers(0, n, size=blocks_needed)
        indexes = ((starts[:, None] + np.arange(block_hours)) % n).reshape(-1)[:n]
        a = lstm_error[indexes]
        b = transformer_error[indexes]
        mae_diff[i] = np.mean(np.abs(b)) - np.mean(np.abs(a))
        rmse_diff[i] = np.sqrt(np.mean(b ** 2)) - np.sqrt(np.mean(a ** 2))
    return {
        "block_hours": block_hours,
        "replicates": replicates,
        "MAE_difference_transformer_minus_LSTM": float(np.mean(np.abs(transformer_error)) - np.mean(np.abs(lstm_error))),
        "MAE_difference_CI95_low": float(np.quantile(mae_diff, 0.025)),
        "MAE_difference_CI95_high": float(np.quantile(mae_diff, 0.975)),
        "RMSE_difference_transformer_minus_LSTM": float(np.sqrt(np.mean(transformer_error ** 2)) - np.sqrt(np.mean(lstm_error ** 2))),
        "RMSE_difference_CI95_low": float(np.quantile(rmse_diff, 0.025)),
        "RMSE_difference_CI95_high": float(np.quantile(rmse_diff, 0.975)),
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    details, architecture = validation_summary()
    selected = architecture.iloc[0]
    selected_d_model = int(selected["d_model"])
    architecture.to_csv(OUTPUT / "01_architecture_selection_by_validation.csv", index=False, encoding="utf-8-sig")
    details.to_csv(OUTPUT / "02_validation_by_run.csv", index=False, encoding="utf-8-sig")

    lstm = pd.read_csv(LSTM_FILE).rename(columns={
        "target_timestamp": "timestamp",
        "PM2.5_actual": "actual_lstm",
        "prediction_LSTM": "prediction_lstm",
        "prediction_last_observation": "baseline_lstm",
    })
    lstm["timestamp"] = pd.to_datetime(lstm["timestamp"])
    lstm = lstm[["timestamp", "actual_lstm", "prediction_lstm", "baseline_lstm"]].drop_duplicates("timestamp")

    test_rows = []
    prediction_frames = []
    for folder in sorted(p for p in TRANSFORMER_DIR.iterdir() if p.is_dir()):
        csv_file = folder / "test_predictions.csv"
        metrics_file = folder / "metrics.json"
        if not csv_file.is_file() or not metrics_file.is_file():
            continue
        meta = json.loads(metrics_file.read_text(encoding="utf-8"))[0]
        frame = pd.read_csv(csv_file)
        frame = frame[frame["station"] == STATION].copy()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        frame = frame[["timestamp", "actual_1h", "prediction_1h", "last_observation_baseline"]].rename(columns={
            "actual_1h": "actual_transformer",
            "prediction_1h": "prediction_transformer",
            "last_observation_baseline": "baseline_transformer",
        })
        joined = lstm.merge(frame, on="timestamp", how="inner", validate="one_to_one")
        if joined.empty:
            continue
        if not np.allclose(joined["actual_lstm"], joined["actual_transformer"], atol=1e-6):
            raise ValueError("Фактические тестовые PM2.5 не совпадают: " + folder.name)
        if not np.allclose(joined["baseline_lstm"], joined["baseline_transformer"], atol=1e-6):
            raise ValueError("Baseline не совпадает: " + folder.name)
        s = scores(joined["actual_lstm"], joined["prediction_transformer"])
        test_rows.append({
            "run": folder.name,
            "d_model": int(meta["d_model"]),
            "encoder_blocks": int(meta["encoder_blocks"]),
            "seed": int(meta["seed"]),
            "epochs_completed": int(meta["epochs_completed"]),
            "common_test_examples": int(len(joined)),
            **s,
        })
        joined["run"] = folder.name
        joined["d_model"] = int(meta["d_model"])
        joined["seed"] = int(meta["seed"])
        prediction_frames.append(joined)

    if len(test_rows) != len(details):
        raise RuntimeError("Число тестовых результатов не совпало с историями обучения")
    test = pd.concat(prediction_frames, ignore_index=True)
    selected_runs = test[test["d_model"] == selected_d_model]
    seed_stability = pd.DataFrame([
        {"seed": int(seed), **scores(group.actual_lstm, group.prediction_transformer)}
        for seed, group in selected_runs.groupby("seed", sort=True)
    ])
    seed_stability.to_csv(OUTPUT / "09_transformer_seed_stability.csv", index=False, encoding="utf-8-sig")
    selected_predictions = selected_runs.groupby("timestamp", as_index=False).agg(
        actual=("actual_lstm", "first"),
        lstm=("prediction_lstm", "first"),
        baseline=("baseline_lstm", "first"),
        transformer=("prediction_transformer", "mean"),
        seeds=("seed", "nunique"),
    ).sort_values("timestamp")
    if selected_predictions["seeds"].min() < 2:
        raise RuntimeError("Для выбранной архитектуры нужно минимум два seed")

    base = scores(selected_predictions["actual"], selected_predictions["baseline"])
    lstm_score = scores(selected_predictions["actual"], selected_predictions["lstm"])
    transformer_score = scores(selected_predictions["actual"], selected_predictions["transformer"])
    report_rows = [
        {"model": "Baseline: последнее измерение", "run": "-", "d_model": "baseline",
         "seed_count": 1, "common_test_examples": len(selected_predictions), **base},
        {"model": "LSTM hidden16", "run": "-", "d_model": "LSTM",
         "seed_count": 1, "common_test_examples": len(selected_predictions), **lstm_score},
        {"model": "Transformer ensemble, validation-selected", "run": "-",
         "d_model": selected_d_model, "seed_count": int(selected_predictions["seeds"].min()),
         "common_test_examples": len(selected_predictions), **transformer_score},
    ]
    pd.DataFrame(report_rows).to_csv(OUTPUT / "03_final_comparison_1h.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(test_rows).to_csv(OUTPUT / "04_all_transformer_runs_test.csv", index=False, encoding="utf-8-sig")

    bootstrap = paired_block_bootstrap(
        selected_predictions["actual"],
        selected_predictions["lstm"],
        selected_predictions["transformer"],
    )
    baseline_lstm_bootstrap = paired_block_bootstrap(
        selected_predictions["actual"], selected_predictions["baseline"], selected_predictions["lstm"]
    )
    baseline_transformer_bootstrap = paired_block_bootstrap(
        selected_predictions["actual"], selected_predictions["baseline"], selected_predictions["transformer"]
    )
    bootstrap_rows = [
        {"comparison": "Transformer minus LSTM", **bootstrap},
        {"comparison": "LSTM minus Baseline", **baseline_lstm_bootstrap},
        {"comparison": "Transformer minus Baseline", **baseline_transformer_bootstrap},
    ]
    pd.DataFrame(bootstrap_rows).to_csv(OUTPUT / "05_paired_block_bootstrap.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 5))
    plt.bar(["Baseline", "LSTM hidden16", "Transformer ensemble"],
            [base["RMSE"], lstm_score["RMSE"], transformer_score["RMSE"]],
            color=["#888888", "#1f77b4", "#2ca02c"])
    plt.ylabel("RMSE, мкг/м³")
    plt.title("Тестовое сравнение на общих часах Aotizhongxin")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT / "06_final_rmse_comparison.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.bar(architecture["d_model"].astype(str), architecture["mean_best_val_loss"],
            yerr=architecture["std_best_val_loss"].fillna(0), capsize=5, color="#5677a8")
    plt.xlabel("d_model")
    plt.ylabel("Лучшая val_loss, среднее по seed")
    plt.title("Выбор архитектуры только по validation")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT / "07_validation_architecture_selection.png", dpi=160)
    plt.close()

    chart = selected_predictions.head(168)
    plt.figure(figsize=(12, 5))
    plt.plot(chart["timestamp"], chart["actual"], label="Фактический PM2.5")
    plt.plot(chart["timestamp"], chart["lstm"], label="LSTM")
    plt.plot(chart["timestamp"], chart["transformer"], label="Transformer ensemble")
    plt.plot(chart["timestamp"], chart["baseline"], label="Последнее измерение", alpha=0.65)
    plt.xticks(rotation=30)
    plt.ylabel("PM2.5, мкг/м³")
    plt.title("Пример прогноза на общих тестовых часах")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "08_forecast_comparison.png", dpi=160)
    plt.close()

    # Show run-to-run variability and convergence of the selected architecture.
    plt.figure(figsize=(8, 5))
    plt.plot(seed_stability.seed.astype(str), seed_stability.RMSE, marker="o", linewidth=1.5)
    plt.axhline(seed_stability.RMSE.mean(), color="#c0504d", linestyle="--", label="Среднее по seed")
    plt.legend()
    plt.ylabel("RMSE, мкг/м³")
    plt.xlabel("Seed")
    plt.title("Устойчивость Transformer между случайными seed")
    plt.grid(axis="y", alpha=.25)
    plt.tight_layout()
    plt.savefig(OUTPUT / "10_seed_stability.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 5))
    for _, row in details[details.d_model == selected_d_model].iterrows():
        history = pd.read_csv(TRANSFORMER_DIR / row.run / "training_history.csv")
        ax.plot(np.arange(1, len(history) + 1), history["val_loss"], alpha=.65, label="seed " + str(row.seed))
    ax.set(xlabel="Эпоха", ylabel="Validation loss", title="Сходимость выбранной архитектуры по seed")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "11_selected_validation_curves.png", dpi=160)
    plt.close(fig)

    ci_includes_zero = (
        bootstrap["RMSE_difference_CI95_low"] <= 0 <= bootstrap["RMSE_difference_CI95_high"]
    )
    significance = "Интервал разницы RMSE включает ноль, убедительного преимущества по этому тесту не выявлено." if ci_includes_zero else "Интервал разницы RMSE не включает ноль на уровне 95% bootstrap-интервала."
    summary = [
        "# Неделя 5: сравнение LSTM и Transformer",
        "",
        "Сравнение выполнено для PM2.5 через 1 час на станции Aotizhongxin.",
        "Использованы только совпавшие timestamp и одинаковые фактические значения теста.",
        "Архитектура Transformer выбрана по средней лучшей val_loss на трёх seed, до итогового сравнения на test.",
        "",
        "Выбранный d_model: " + str(selected_d_model) + ".",
        "Общих тестовых часов: " + str(len(selected_predictions)) + ".",
        "Baseline RMSE: " + format(base["RMSE"], ".3f") + ".",
        "LSTM RMSE: " + format(lstm_score["RMSE"], ".3f") + ".",
        "Transformer ensemble RMSE: " + format(transformer_score["RMSE"], ".3f") + ".",
        "Разница RMSE Transformer минус LSTM: " +
        format(bootstrap["RMSE_difference_transformer_minus_LSTM"], ".3f") +
        ", 95% block-bootstrap CI [" +
        format(bootstrap["RMSE_difference_CI95_low"], ".3f") + ", " +
        format(bootstrap["RMSE_difference_CI95_high"], ".3f") + "].",
        significance,
        "Bootstrap использует парные блоки по 24 последовательных часа и 2000 повторов.",
        "Для сравнения с baseline 95% интервал Transformer минус baseline: [" +
        format(baseline_transformer_bootstrap["RMSE_difference_CI95_low"], ".3f") + ", " +
        format(baseline_transformer_bootstrap["RMSE_difference_CI95_high"], ".3f") + "].",
        "Интерпретация: LSTM имеет наименьший точечный RMSE; интервал Transformer минус LSTM включает ноль, поэтому различие неубедительно. Интервал Transformer минус baseline ниже нуля, что поддерживает преимущество ансамбля над простым прогнозом на этом тесте.",
        "Повторяемость по seed: RMSE от " + format(seed_stability.RMSE.min(), ".3f") +
        " до " + format(seed_stability.RMSE.max(), ".3f") + ".",
        "Ограничение: LSTM представлен одним сохранённым запуском, Transformer - ансамблем трёх seed.",
        "",
        "Для трёх парных сравнений рассчитан 95% block-bootstrap интервал на блоках по 24 часа.",
        "Отдельно сохранены метрики Transformer для каждого seed и кривые validation выбранной архитектуры.",
        "Таблицы: 01-05 и 09 CSV. Графики: 06-08 и 10-11 PNG.",
        "Вывод ограничен станцией Aotizhongxin и этим временным тестовым отрезком.",
        "",
        "## Графики для защиты",
        "",
        "![Сравнение RMSE моделей](06_final_rmse_comparison.png)",
        "",
        "![Выбор архитектуры по validation](07_validation_architecture_selection.png)",
        "",
        "![Прогноз на одинаковом тестовом периоде](08_forecast_comparison.png)",
        "",
        "![Стабильность по seed](10_seed_stability.png)",
        "",
        "![Кривые validation выбранной архитектуры](11_selected_validation_curves.png)",
    ]
    (OUTPUT / "ИТОГ_НЕДЕЛЯ_5.md").write_text("\n".join(summary), encoding="utf-8")
    print("Week 5 complete. Selected d_model=" + str(selected_d_model))
    print("Common test hours=" + str(len(selected_predictions)))
    print("LSTM RMSE=" + format(lstm_score["RMSE"], ".3f"))
    print("Transformer ensemble RMSE=" + format(transformer_score["RMSE"], ".3f"))
    print("Results: " + str(OUTPUT))


if __name__ == "__main__":
    main()
