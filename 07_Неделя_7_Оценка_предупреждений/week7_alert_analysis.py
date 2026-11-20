"""Неделя 7: оценка полезности прогнозов для пороговых предупреждений.

Используются готовые прогнозы недели 4 и validation-выбор модели недели 5.
Модель не переобучается. Пороговые значения -- сценарии анализа, а не
официальные санитарные нормы или категории AQI.
"""
from pathlib import Path
import json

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
DEFAULT_THRESHOLDS = [35.0, 75.0, 150.0]
BOOTSTRAP_REPLICATES = 2000
BLOCK_HOURS = 24


def selected_architecture():
    file = WEEK5_OUTPUT / "01_architecture_selection_by_validation.csv"
    if not file.is_file():
        raise FileNotFoundError(f"Не найдена таблица выбора архитектуры недели 5: {file}")
    table = pd.read_csv(file)
    if not {"d_model", "mean_best_val_loss"}.issubset(table.columns):
        raise ValueError("В таблице недели 5 отсутствуют d_model или mean_best_val_loss")
    return int(table.sort_values("mean_best_val_loss").iloc[0]["d_model"])


def load_ensemble(d_model):
    frames = []
    for folder in sorted(p for p in TRANSFORMER_DIR.iterdir() if p.is_dir()):
        prediction_file, meta_file = folder / "test_predictions.csv", folder / "metrics.json"
        if not prediction_file.is_file() or not meta_file.is_file():
            continue
        meta = json.loads(meta_file.read_text(encoding="utf-8"))[0]
        if int(meta["d_model"]) != d_model:
            continue
        frame = pd.read_csv(prediction_file)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="raise")
        frame["seed"] = int(meta["seed"])
        frames.append(frame)
    if len(frames) < 2:
        raise RuntimeError("Для ансамбля нужны прогнозы выбранной архитектуры минимум для двух seed")
    runs = pd.concat(frames, ignore_index=True)
    keys = ["timestamp", "station"]
    aggregations = {"baseline": ("last_observation_baseline", "first"),
                    "n_seeds": ("seed", "nunique")}
    for horizon in HORIZONS:
        aggregations[f"actual_{horizon}h"] = (f"actual_{horizon}h", "first")
        aggregations[f"prediction_{horizon}h"] = (f"prediction_{horizon}h", "mean")
        if runs.groupby(keys)[f"actual_{horizon}h"].nunique().max() > 1:
            raise ValueError(f"Фактические значения расходятся между seed для {horizon} ч")
    if runs.groupby(keys)["last_observation_baseline"].nunique().max() > 1:
        raise ValueError("Baseline расходится между seed")
    combined = runs.groupby(keys, as_index=False).agg(**aggregations)
    if combined["n_seeds"].min() < 2:
        raise ValueError("Для части строк отсутствуют прогнозы нескольких seed")
    return combined, len(frames)


def scores(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "specificity": specificity,
            "false_alarm_rate": 1 - specificity, "F1": f1,
            "balanced_accuracy": (recall + specificity) / 2,
            "accuracy": (tp + tn) / (tp + fp + fn + tn) if tp + fp + fn + tn else float("nan")}


def count_events(actual, forecast, threshold):
    observed = np.asarray(actual, dtype=float) >= threshold
    predicted = np.asarray(forecast, dtype=float) >= threshold
    return (int(np.sum(predicted & observed)), int(np.sum(predicted & ~observed)),
            int(np.sum(~predicted & observed)), int(np.sum(~predicted & ~observed)))


def metric_row(actual, forecast, threshold):
    tp, fp, fn, tn = count_events(actual, forecast, threshold)
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "event_support": tp + fn,
            "n": tp + fp + fn + tn, **scores(tp, fp, fn, tn)}


def block_bootstrap_delta(frame, threshold, horizon, replicates=BOOTSTRAP_REPLICATES):
    """Paired non-overlapping 24-hour block bootstrap; all stations stay together."""
    actual_col = f"actual_{horizon}h"
    model_col, baseline_col = f"prediction_{horizon}h", "baseline"
    rows = frame[["timestamp", actual_col, model_col, baseline_col]].copy()
    rows["event"] = rows[actual_col] >= threshold
    for name, col in (("m", model_col), ("b", baseline_col)):
        rows[name + "_alert"] = rows[col] >= threshold
        rows[name + "_tp"] = (rows[name + "_alert"] & rows.event).astype(int)
        rows[name + "_fp"] = (rows[name + "_alert"] & ~rows.event).astype(int)
        rows[name + "_fn"] = (~rows[name + "_alert"] & rows.event).astype(int)
        rows[name + "_tn"] = (~rows[name + "_alert"] & ~rows.event).astype(int)
    by_time = rows.groupby("timestamp", sort=True)[
        [f"{m}_{c}" for m in ("m", "b") for c in ("tp", "fp", "fn", "tn")]
    ].sum()
    # Give every contiguous 24-hour run one paired resampling unit.
    block_ids = np.arange(len(by_time)) // BLOCK_HOURS
    blocks = by_time.groupby(block_ids).sum().to_numpy(dtype=float)
    rng = np.random.default_rng(20261107 + int(threshold) * 10 + horizon)
    draws = rng.integers(0, len(blocks), size=(replicates, len(blocks)))
    totals = blocks[draws].sum(axis=1)

    def vectorized_skill(tp, fp, fn, tn):
        recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) != 0)
        specificity = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) != 0)
        return (recall + specificity) / 2

    model_skill = vectorized_skill(totals[:, 0], totals[:, 1], totals[:, 2], totals[:, 3])
    base_skill = vectorized_skill(totals[:, 4], totals[:, 5], totals[:, 6], totals[:, 7])
    delta = model_skill - base_skill
    model_counts = count_events(rows[actual_col], rows[model_col], threshold)
    base_counts = count_events(rows[actual_col], rows[baseline_col], threshold)
    point = scores(*model_counts)["balanced_accuracy"] - scores(*base_counts)["balanced_accuracy"]
    low, high = np.quantile(delta, [0.025, 0.975])
    return {"horizon_hours": horizon, "threshold_ug_m3": threshold,
            "metric": "balanced_accuracy", "model_minus_baseline": point,
            "CI95_low": float(low), "CI95_high": float(high),
            "block_hours": BLOCK_HOURS, "bootstrap_replicates": replicates,
            "interpretation": "Transformer выше baseline" if low > 0 else
                              "Baseline выше Transformer" if high < 0 else "Интервал включает ноль"}


def analyze(combined, thresholds):
    overall, station_rows, bootstrap_rows = [], [], []
    for horizon in HORIZONS:
        actual_col, model_col = f"actual_{horizon}h", f"prediction_{horizon}h"
        for threshold in thresholds:
            for model_name, prediction_col in (("Transformer ensemble", model_col),
                                               ("Last observation baseline", "baseline")):
                overall.append({"horizon_hours": horizon, "threshold_ug_m3": threshold,
                                "model": model_name,
                                **metric_row(combined[actual_col], combined[prediction_col], threshold)})
            bootstrap_rows.append(block_bootstrap_delta(combined, threshold, horizon))
            for station, subset in combined.groupby("station", sort=True):
                for model_name, prediction_col in (("Transformer ensemble", model_col),
                                                   ("Last observation baseline", "baseline")):
                    station_rows.append({"station": station, "horizon_hours": horizon,
                                         "threshold_ug_m3": threshold, "model": model_name,
                                         **metric_row(subset[actual_col], subset[prediction_col], threshold)})
    return pd.DataFrame(overall), pd.DataFrame(station_rows), pd.DataFrame(bootstrap_rows)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thresholds", default=",".join(map(str, DEFAULT_THRESHOLDS)),
                        help="Сценарные пороги PM2.5 через запятую, мкг/м³")
    args = parser.parse_args()
    thresholds = sorted(set(float(x.strip()) for x in args.thresholds.split(",") if x.strip()))
    if not thresholds or any(x <= 0 for x in thresholds):
        parser.error("Укажите хотя бы один положительный порог")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    d_model = selected_architecture()
    combined, seed_count = load_ensemble(d_model)
    overall, by_station, bootstrap = analyze(combined, thresholds)
    overall.to_csv(OUTPUT / "01_alert_metrics_overall.csv", index=False, encoding="utf-8-sig")
    by_station.to_csv(OUTPUT / "02_alert_metrics_by_station.csv", index=False, encoding="utf-8-sig")
    bootstrap.to_csv(OUTPUT / "03_paired_block_bootstrap_vs_baseline.csv", index=False, encoding="utf-8-sig")

    pivot = overall.pivot_table(index=["horizon_hours", "threshold_ug_m3"], columns="model",
                                values="balanced_accuracy").reset_index()
    labels = [f"{int(r.horizon_hours)}ч / {r.threshold_ug_m3:g}" for r in pivot.itertuples()]
    x = np.arange(len(pivot))
    width = 0.37
    plt.figure(figsize=(11, 5))
    plt.bar(x - width / 2, pivot["Transformer ensemble"], width, label="Transformer ensemble")
    plt.bar(x + width / 2, pivot["Last observation baseline"], width, label="Последнее измерение")
    plt.xticks(x, labels, rotation=35, ha="right")
    plt.ylim(0, 1)
    plt.ylabel("Balanced accuracy")
    plt.xlabel("Горизонт / сценарный порог PM2.5, мкг/м³")
    plt.title("Качество пороговых предупреждений на тестовом периоде")
    plt.grid(axis="y", alpha=.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "04_alert_skill.png", dpi=160)
    plt.close()

    high_threshold = max(thresholds)
    main_rows = overall[(overall.threshold_ug_m3 == high_threshold) &
                        (overall.model == "Transformer ensemble")].sort_values("horizon_hours")
    summary = [
        "# Неделя 7: полезность пороговых предупреждений",
        "",
        f"Выбранная по validation недели 5 архитектура: Transformer d_model={d_model}; "
        f"прогноз усреднён по {seed_count} запускам с разными seed.",
        f"Тестовых примеров после объединения: {len(combined)}; станций: {combined.station.nunique()}.",
        "Оценены пороги PM2.5: " + ", ".join(f"{x:g}" for x in thresholds) + " мкг/м³.",
        "Эти пороги заданы как учебные сценарии для анализа решений; они не являются официальными "
        "нормами, медицинскими рекомендациями или категориями AQI.",
        "Предупреждение считается сработавшим, если прогноз на выбранном горизонте не ниже порога.",
        "Balanced accuracy усредняет долю найденных событий и долю правильно пропущенных не-событий; "
        "precision, recall, F1 и доля ложных тревог приведены в таблицах.",
        "Сравнение Transformer и last-observation baseline парное; 95% интервалы balanced accuracy "
        "получены блочным bootstrap по 24 часа с сохранением станций внутри временного блока.",
        "",
        f"## Результаты для сценарного порога {high_threshold:g} мкг/м³",
        "",
    ]
    for row in main_rows.itertuples():
        boot = bootstrap[(bootstrap.horizon_hours == row.horizon_hours) &
                         (bootstrap.threshold_ug_m3 == high_threshold)].iloc[0]
        summary.append(
            f"- {int(row.horizon_hours)} ч: balanced accuracy {row.balanced_accuracy:.3f}, "
            f"precision {row.precision:.3f}, recall {row.recall:.3f}, F1 {row.F1:.3f}, "
            f"ложные тревоги {row.false_alarm_rate:.3f}; отличие balanced accuracy от baseline "
            f"{boot.model_minus_baseline:+.3f}, 95% CI [{boot.CI95_low:+.3f}, {boot.CI95_high:+.3f}] "
            f"({boot.interpretation}).")
    summary.extend([
        "",
        "Результаты описывают только исторический тестовый отрезок набора данных. Они не подтверждают "
        "готовность к реальному оповещению населения: для этого нужны нормативно обоснованные пороги, "
        "проверка на новых данных и анализ последствий ложных и пропущенных тревог.",
        "",
        "## Файлы результатов",
        "",
        "- `01_alert_metrics_overall.csv` - метрики для всех порогов и горизонтов.",
        "- `02_alert_metrics_by_station.csv` - детализация по станциям.",
        "- `03_paired_block_bootstrap_vs_baseline.csv` - парные 95% интервалы balanced accuracy.",
        "- `04_alert_skill.png` - сравнение Transformer и baseline.",
        "",
        "![Качество пороговых предупреждений](04_alert_skill.png)",
    ])
    (OUTPUT / "ИТОГ_НЕДЕЛЯ_7.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Week 7 analysis complete; d_model={d_model}; rows={len(combined)}; stations={combined.station.nunique()}")
    print(f"Results: {OUTPUT}")


if __name__ == "__main__":
    main()
