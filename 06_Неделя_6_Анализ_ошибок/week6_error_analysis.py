"""Неделя 6: анализ ошибок лучшей validation-selected архитектуры Transformer."""
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
TRANSFORMER_DIR = PROJECT / "04_Неделя_4_Transfromer" / "week 4_ 7" / "results" / "long_experiment"
WEEK5_OUTPUT = PROJECT / "05_Неделя_5_Сравнение_моделей" / "results"
OUTPUT = Path(__file__).resolve().parent / "results"
HORIZONS = [1, 6, 24]
BOOTSTRAP_REPLICATES = 2000
BLOCK_HOURS = 24


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = predicted - actual
    denom = float(np.sum((actual - actual.mean()) ** 2))
    return {
        "examples": int(len(actual)),
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(np.sqrt(np.mean(error ** 2))),
        "R2": float(1 - np.sum(error ** 2) / denom) if denom else float("nan"),
        "bias": float(np.mean(error)),
    }


def block_bootstrap_skill(actual, prediction, baseline, timestamps, replicates=BOOTSTRAP_REPLICATES):
    """Paired moving-block bootstrap over time, keeping all stations in each time block."""
    frame = pd.DataFrame({
        "timestamp": pd.to_datetime(timestamps),
        "model_error": np.asarray(prediction, dtype=float) - np.asarray(actual, dtype=float),
        "baseline_error": np.asarray(baseline, dtype=float) - np.asarray(actual, dtype=float),
    })
    per_hour = frame.groupby("timestamp", sort=True).agg(
        n=("model_error", "size"),
        model_abs=("model_error", lambda x: np.abs(x).sum()),
        model_sq=("model_error", lambda x: np.square(x).sum()),
        baseline_abs=("baseline_error", lambda x: np.abs(x).sum()),
        baseline_sq=("baseline_error", lambda x: np.square(x).sum()),
    )
    n_hours = len(per_hour)
    blocks = [per_hour.iloc[start:start + BLOCK_HOURS].sum(numeric_only=True).to_numpy()
              for start in range(0, n_hours, BLOCK_HOURS)]
    block_sums = np.asarray(blocks, dtype=float)
    rng = np.random.default_rng(20261026)
    draws = rng.integers(0, len(block_sums), size=(replicates, len(block_sums)))
    totals = block_sums[draws].sum(axis=1)
    model_rmse = np.sqrt(totals[:, 2] / totals[:, 0])
    baseline_rmse = np.sqrt(totals[:, 4] / totals[:, 0])
    diff = model_rmse - baseline_rmse
    point = metrics(actual, prediction)["RMSE"] - metrics(actual, baseline)["RMSE"]
    return {
        "block_hours": BLOCK_HOURS,
        "bootstrap_replicates": replicates,
        "RMSE_difference_model_minus_baseline": point,
        "CI95_low": float(np.quantile(diff, 0.025)),
        "CI95_high": float(np.quantile(diff, 0.975)),
        "interpretation": "Transformer ниже baseline" if np.quantile(diff, 0.975) < 0 else
                          "Baseline ниже Transformer" if np.quantile(diff, 0.025) > 0 else
                          "Интервал включает ноль",
    }


def chosen_architecture():
    summary_file = WEEK5_OUTPUT / "01_architecture_selection_by_validation.csv"
    if summary_file.is_file():
        summary = pd.read_csv(summary_file)
        return int(summary.sort_values("mean_best_val_loss").iloc[0]["d_model"])
    candidates = []
    for folder in TRANSFORMER_DIR.iterdir():
        history_file = folder / "training_history.csv"
        meta_file = folder / "metrics.json"
        if folder.is_dir() and history_file.is_file() and meta_file.is_file():
            history = pd.read_csv(history_file)
            meta = json.loads(meta_file.read_text(encoding="utf-8"))[0]
            candidates.append((int(meta["d_model"]), int(meta["encoder_blocks"]), float(history.val_loss.min())))
    if not candidates:
        raise FileNotFoundError("Не найдены истории validation для выбора архитектуры")
    table = pd.DataFrame(candidates, columns=["d_model", "encoder_blocks", "best_val_loss"])
    return int(table.groupby("d_model").best_val_loss.mean().idxmin())


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selected_d_model = chosen_architecture()
    frames = []
    run_count = 0
    for folder in sorted(p for p in TRANSFORMER_DIR.iterdir() if p.is_dir()):
        prediction_file = folder / "test_predictions.csv"
        meta_file = folder / "metrics.json"
        if not prediction_file.is_file() or not meta_file.is_file():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))[0]
        if int(meta["d_model"]) != selected_d_model:
            continue
        data = pd.read_csv(prediction_file)
        data["timestamp"] = pd.to_datetime(data["timestamp"])
        data["seed"] = int(meta["seed"])
        frames.append(data)
        run_count += 1
    if run_count < 2:
        raise RuntimeError("Для анализа нужна выбранная архитектура минимум с двумя seed")

    all_runs = pd.concat(frames, ignore_index=True)
    aggregations = {
        "actual_1h": ("actual_1h", "first"),
        "actual_6h": ("actual_6h", "first"),
        "actual_24h": ("actual_24h", "first"),
        "baseline": ("last_observation_baseline", "first"),
        "n_seeds": ("seed", "nunique"),
    }
    for horizon in HORIZONS:
        aggregations["prediction_" + str(horizon) + "h"] = ("prediction_" + str(horizon) + "h", "mean")
    keys = ["timestamp", "station"]
    combined = all_runs.groupby(keys, as_index=False).agg(**aggregations)
    if combined["n_seeds"].min() < 2:
        raise RuntimeError("Не для всех строк найдено несколько seed")
    for horizon in HORIZONS:
        values = all_runs.groupby(keys)["actual_" + str(horizon) + "h"].nunique()
        if values.max() > 1:
            raise ValueError("Фактические значения расходятся между seed")
        baseline_values = all_runs.groupby(keys)["last_observation_baseline"].nunique()
        if baseline_values.max() > 1:
            raise ValueError("Baseline расходится между seed")

    overall_rows = []
    for horizon in HORIZONS:
        actual = combined["actual_" + str(horizon) + "h"]
        prediction = combined["prediction_" + str(horizon) + "h"]
        overall_rows.append({
            "d_model": selected_d_model, "horizon_hours": horizon,
            "model": "Transformer ensemble, mean over seeds",
            **metrics(actual, prediction),
        })
        overall_rows.append({
            "d_model": selected_d_model, "horizon_hours": horizon,
            "model": "Baseline: last observation",
            **metrics(actual, combined["baseline"]),
        })
    bootstrap_vs_baseline = pd.DataFrame([
        {"horizon_hours": horizon, **block_bootstrap_skill(
            combined["actual_" + str(horizon) + "h"],
            combined["prediction_" + str(horizon) + "h"],
            combined["baseline"], combined["timestamp"],
        )}
        for horizon in HORIZONS
    ])
    bootstrap_vs_baseline.to_csv(OUTPUT / "12_paired_block_bootstrap_vs_baseline.csv", index=False, encoding="utf-8-sig")
    overall = pd.DataFrame(overall_rows)
    overall.to_csv(OUTPUT / "01_overall_metrics_by_horizon.csv", index=False, encoding="utf-8-sig")

    station_rows = []
    for station in sorted(combined.station.unique()):
        subset = combined[combined.station == station]
        for horizon in HORIZONS:
            actual = subset["actual_" + str(horizon) + "h"]
            station_rows.append({
                "station": station, "horizon_hours": horizon,
                "model": "Transformer ensemble",
                **metrics(actual, subset["prediction_" + str(horizon) + "h"]),
            })
            station_rows.append({
                "station": station, "horizon_hours": horizon,
                "model": "Baseline",
                **metrics(actual, subset["baseline"]),
            })
    by_station = pd.DataFrame(station_rows)
    by_station.to_csv(OUTPUT / "02_metrics_by_station.csv", index=False, encoding="utf-8-sig")

    concentration_rows = []
    for horizon in HORIZONS:
        actual_col = "actual_" + str(horizon) + "h"
        prediction_col = "prediction_" + str(horizon) + "h"
        subset = combined[["station", "timestamp", actual_col, prediction_col]].copy()
        subset["pm25_level"] = pd.qcut(
            subset[actual_col], q=4, labels=["Q1 low", "Q2", "Q3", "Q4 high"], duplicates="drop"
        )
        for level, group in subset.groupby("pm25_level", observed=True):
            score = metrics(group[actual_col], group[prediction_col])
            concentration_rows.append({
                "horizon_hours": horizon, "pm25_level": str(level),
                "actual_mean": float(group[actual_col].mean()),
                **score,
            })
    by_level = pd.DataFrame(concentration_rows)
    by_level.to_csv(OUTPUT / "03_error_by_pm25_level.csv", index=False, encoding="utf-8-sig")

    combined["hour_of_day"] = combined["timestamp"].dt.hour
    hour_rows = []
    for hour, group in combined.groupby("hour_of_day"):
        hour_rows.append({"hour_of_day": int(hour), **metrics(group.actual_1h, group.prediction_1h)})
    by_hour = pd.DataFrame(hour_rows)
    by_hour.to_csv(OUTPUT / "04_one_hour_error_by_hour_of_day.csv", index=False, encoding="utf-8-sig")

    # Test-period drift: monthly metrics expose periods where a single aggregate score hides failures.
    combined["month"] = combined["timestamp"].dt.to_period("M").astype(str)
    monthly_rows = []
    for month, month_data in combined.groupby("month", sort=True):
        for horizon in HORIZONS:
            actual = month_data["actual_" + str(horizon) + "h"]
            prediction = month_data["prediction_" + str(horizon) + "h"]
            monthly_rows.append({"month": month, "horizon_hours": horizon,
                                 "Transformer_RMSE": metrics(actual, prediction)["RMSE"],
                                 "Baseline_RMSE": metrics(actual, month_data["baseline"])["RMSE"],
                                 "examples": len(month_data)})
    monthly = pd.DataFrame(monthly_rows)
    monthly.to_csv(OUTPUT / "13_monthly_performance_drift.csv", index=False, encoding="utf-8-sig")

    # Seed spread is a descriptive uncertainty diagnostic, not a calibrated prediction interval.
    seed_spread_rows = []
    for horizon in HORIZONS:
        col = "prediction_" + str(horizon) + "h"
        spread = all_runs.groupby(keys)[col].agg(seed_min="min", seed_max="max", seed_std="std").reset_index()
        actual_col = "actual_" + str(horizon) + "h"
        spread = spread.merge(combined[keys + [actual_col]], on=keys, how="inner", validate="one_to_one")
        spread["inside_seed_range"] = spread[actual_col].between(spread.seed_min, spread.seed_max)
        seed_spread_rows.append({
            "horizon_hours": horizon,
            "median_seed_std": float(spread.seed_std.median()),
            "p90_seed_std": float(spread.seed_std.quantile(.90)),
            "fraction_actual_inside_min_max_seed_range": float(spread.inside_seed_range.mean()),
            "warning": "Диапазон между тремя seed описательный, не калиброванный доверительный интервал",
        })
    pd.DataFrame(seed_spread_rows).to_csv(OUTPUT / "14_seed_uncertainty_diagnostic.csv", index=False, encoding="utf-8-sig")

    cases = combined.copy()
    cases["abs_error_24h"] = np.abs(cases["prediction_24h"] - cases["actual_24h"])
    cases.sort_values("abs_error_24h", ascending=False).head(100).to_csv(
        OUTPUT / "05_largest_24h_error_cases.csv", index=False, encoding="utf-8-sig"
    )
    demo = combined[combined.station == "Aotizhongxin"].sort_values("timestamp").head(168)
    demo[["timestamp", "station", "actual_24h", "prediction_24h", "baseline"]].to_csv(
        OUTPUT / "06_demo_forecast_Aotizhongxin.csv", index=False, encoding="utf-8-sig"
    )

    model_metrics = overall[overall.model.str.startswith("Transformer")]
    baseline_metrics = overall[overall.model.str.startswith("Baseline")]
    plt.figure(figsize=(8, 5))
    x = np.arange(len(HORIZONS))
    width = 0.36
    plt.bar(x - width / 2, model_metrics.RMSE, width, label="Transformer ensemble")
    plt.bar(x + width / 2, baseline_metrics.RMSE, width, label="Baseline")
    plt.xticks(x, [str(h) + " ч" for h in HORIZONS])
    plt.ylabel("RMSE, мкг/м³")
    plt.title("Качество прогноза на разных горизонтах")
    plt.grid(axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "07_rmse_by_horizon.png", dpi=160)
    plt.close()

    one_hour = by_station[by_station.horizon_hours == 1]
    one_hour = one_hour[one_hour.model == "Transformer ensemble"].sort_values("RMSE")
    plt.figure(figsize=(10, 5))
    plt.bar(one_hour.station, one_hour.RMSE, color="#4472a8")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("RMSE, мкг/м³")
    plt.title("Ошибка прогноза на 1 час по станциям")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT / "08_rmse_by_station_1h.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    for horizon in HORIZONS:
        subset = by_level[by_level.horizon_hours == horizon]
        plt.plot(subset.pm25_level, subset.MAE, marker="o", label=str(horizon) + " ч")
    plt.xlabel("Квартиль фактического PM2.5 на тесте")
    plt.ylabel("MAE, мкг/м³")
    plt.title("Ошибка по уровням загрязнения")
    plt.grid(alpha=0.25)
    plt.legend(title="Горизонт")
    plt.tight_layout()
    plt.savefig(OUTPUT / "09_error_by_concentration.png", dpi=160)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(by_hour.hour_of_day, by_hour.RMSE, marker="o", color="#b45f06")
    plt.xlabel("Час временной метки")
    plt.ylabel("RMSE, мкг/м³")
    plt.title("Ошибка прогноза на 1 час по времени суток")
    plt.xticks(range(0, 24, 2))
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT / "10_error_by_hour.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(demo.timestamp, demo.actual_24h, label="Фактический PM2.5")
    plt.plot(demo.timestamp, demo.prediction_24h, label="Transformer, прогноз 24 ч")
    plt.plot(demo.timestamp, demo.baseline, label="Последнее измерение", alpha=0.65)
    plt.xticks(rotation=30)
    plt.ylabel("PM2.5, мкг/м³")
    plt.title("Пример 24-часового прогноза: Aotizhongxin")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "11_demo_forecast_24h.png", dpi=160)
    plt.close()

    # Actual-versus-predicted and residual diagnostics for a compact, defensible error story.
    sample = combined.sample(min(8000, len(combined)), random_state=2026)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(sample.actual_1h, sample.prediction_1h, s=8, alpha=.22)
    bound = float(max(sample.actual_1h.max(), sample.prediction_1h.max()))
    axes[0].plot([0, bound], [0, bound], "k--", linewidth=1)
    axes[0].set(xlabel="Фактический PM2.5", ylabel="Прогноз PM2.5", title="Прогноз против факта, 1 час")
    residual = combined.prediction_1h - combined.actual_1h
    low, high = residual.quantile([.01, .99])
    central_residual = residual[residual.between(low, high)]
    axes[1].hist(central_residual, bins=60, color="#4472a8", alpha=.85)
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].set(xlabel="Ошибка: прогноз минус факт, мкг/м³", ylabel="Число наблюдений",
                title="Ошибки на центральных 98% данных, 1 час")
    axes[1].text(.03, .96, "Крайние 1% с каждой стороны скрыты только на графике. Метрики рассчитаны по всем строкам.",
                 transform=axes[1].transAxes, va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT / "15_prediction_and_residual_diagnostics.png", dpi=160)
    plt.close(fig)

    transformer_1h = model_metrics[model_metrics.horizon_hours == 1].iloc[0]
    transformer_6h = model_metrics[model_metrics.horizon_hours == 6].iloc[0]
    transformer_24h = model_metrics[model_metrics.horizon_hours == 24].iloc[0]
    baseline_1h = baseline_metrics[baseline_metrics.horizon_hours == 1].iloc[0]
    baseline_6h = baseline_metrics[baseline_metrics.horizon_hours == 6].iloc[0]
    baseline_24h = baseline_metrics[baseline_metrics.horizon_hours == 24].iloc[0]
    best_station = one_hour.iloc[0]
    worst_station = one_hour.iloc[-1]
    summary = [
        "# Неделя 6: анализ ошибок Transformer",
        "",
        "Архитектура d_model=" + str(selected_d_model) + " выбрана по validation из 5-й недели.",
        "Используется средний прогноз трёх seed для 12 станций, без повторного обучения.",
        "Тестовых строк после объединения: " + str(len(combined)) + ".",
        "Проверены горизонты 1, 6 и 24 часа.",
        "",
        "На 1 час: Transformer RMSE " + format(float(transformer_1h.RMSE), ".3f") +
        ", baseline RMSE " + format(float(baseline_1h.RMSE), ".3f") + ".",
        "На 6 часов: Transformer RMSE " + format(float(transformer_6h.RMSE), ".3f") +
        ", baseline RMSE " + format(float(baseline_6h.RMSE), ".3f") + ".",
        "На 24 часа: Transformer RMSE " + format(float(transformer_24h.RMSE), ".3f") +
        ", baseline RMSE " + format(float(baseline_24h.RMSE), ".3f") + ".",
        "Снижение RMSE относительно baseline: " +
        ", ".join(format(100 * (1 - float(m.RMSE) / float(b.RMSE)), ".1f") + "% на " +
                   str(h) + " ч" for h, m, b in [(1, transformer_1h, baseline_1h),
                                                (6, transformer_6h, baseline_6h),
                                                (24, transformer_24h, baseline_24h)]) + ".",
        "Блочный bootstrap (2000 повторов, блок 24 часа), RMSE Transformer минус baseline:",
    ]
    for row in bootstrap_vs_baseline.itertuples():
        summary.append("- " + str(row.horizon_hours) + " ч: " +
                       format(row.RMSE_difference_model_minus_baseline, ".3f") +
                       ", 95% CI [" + format(row.CI95_low, ".3f") + ", " +
                       format(row.CI95_high, ".3f") + "], " + row.interpretation + ".")
    summary.extend([
        "Лучшая станция по RMSE на 1 час: " + str(best_station.station) +
        " (" + format(float(best_station.RMSE), ".3f") + ").",
        "Сложнее всего прогнозировать станцию " + str(worst_station.station) +
        " (" + format(float(worst_station.RMSE), ".3f") + ").",
        "",
        "Таблицы: метрики по горизонту, станциям, уровням PM2.5, времени суток и крупнейшим ошибкам.",
        "06_demo_forecast_Aotizhongxin.csv содержит пример 168 последовательных прогнозов для показа.",
        "Результаты относятся к тестовому периоду датасета, не к текущему качеству воздуха.",
        "Для каждого горизонта добавлен парный блочный bootstrap против baseline: 2000 повторов, блоки по 24 часа.",
        "Месячные метрики показывают изменение качества по времени тестового периода.",
        "Разброс прогнозов трёх seed приведён как диагностическая оценка стабильности, не как калиброванный интервал.",
        "Дополнительно сохранены графики прогноза против факта и распределения остатков.",
        "",
        "## Графики для защиты",
        "",
        "![Качество по горизонтам](07_rmse_by_horizon.png)",
        "",
        "![Сравнение станций](08_rmse_by_station_1h.png)",
        "",
        "![Пример 24-часового прогноза](11_demo_forecast_24h.png)",
        "",
        "![Прогноз-факт и остатки](15_prediction_and_residual_diagnostics.png)",
    ])
    (OUTPUT / "ИТОГ_НЕДЕЛЯ_6.md").write_text("\n".join(summary), encoding="utf-8")
    print("Week 6 analysis complete; d_model=" + str(selected_d_model))
    print("Rows=" + str(len(combined)) + "; stations=" + str(combined.station.nunique()))
    print("Results: " + str(OUTPUT))


if __name__ == "__main__":
    main()
