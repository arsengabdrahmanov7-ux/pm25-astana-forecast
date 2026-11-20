"""Сводка экспериментов по Астане и подготовка файлов для сайта.

1. Собирает метрики всех запусков train_astana.py.
2. Для каждой архитектуры выбирает вариант обучения по validation
   (ансамбль трёх seed), test в выборе не участвует.
3. Сравнивает LSTM, Transformer и прогноз «как сейчас» на тестовом периоде
   с парным блочным bootstrap (блок - сутки).
4. Оценивает режим сайта «Астана сейчас»: на вход подаётся не измеренный
   PM2.5, а оценка модели CAMS, приведённая к шкале измерений.
5. Сохраняет таблицы, графики, ИТОГ и файлы моделей для сайта.

Запуск:  python evaluate_astana.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent
sys.path.insert(0, str(BASE))

import features as ft  # noqa: E402
import numpy_models  # noqa: E402

RESULTS = BASE / "results"
RUNS = RESULTS / "runs"
SITE_ASSETS = PROJECT / "11_Сайт_Астана" / "model_assets"
ASTANA_FILE = PROJECT / "09_Астана_данные" / "data" / "astana_hourly.csv"
ARCHITECTURES = ("lstm", "transformer")
REGIMES = ("astana", "beijing", "finetune")
REGIME_LABELS = {"astana": "только Астана", "beijing": "только Пекин (без дообучения)",
                 "finetune": "Пекин + дообучение на Астане"}
MODEL_LABELS = {"lstm": "LSTM", "transformer": "Transformer"}
COLORS = {"baseline": "#898781", "lstm": "#2a78d6", "transformer": "#eb6834"}
REPLICATES = 2000


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((predicted - actual) ** 2)))


def mae(actual, predicted):
    return float(np.mean(np.abs(predicted - actual)))


def load_runs():
    rows, predictions = [], {}
    for folder in sorted(RUNS.iterdir()):
        file = folder / "metrics.json"
        if not file.is_file():
            continue
        m = json.loads(file.read_text(encoding="utf-8"))
        key = (m["architecture"], m["regime"], m["seed"])
        predictions[key] = {s: np.load(folder / f"{s}_predictions.npy") for s in ("validation", "test")}
        for split in ("validation", "test"):
            for r in m[split]:
                rows.append({"architecture": m["architecture"], "regime": m["regime"], "seed": m["seed"],
                             "split": split, "epochs_completed": m["epochs_completed"], "best_epoch": m["best_epoch"],
                             "training_seconds": m["training_seconds"], **r})
    if not rows:
        raise SystemExit("Нет результатов обучения. Сначала запустите train_astana.py")
    return pd.DataFrame(rows), predictions


def ensemble(predictions, architecture, regime, split):
    members = [v[split] for (a, r, _), v in predictions.items() if a == architecture and r == regime]
    return np.mean(members, axis=0) if members else None


def bootstrap_difference(actual, first, second, days):
    """95% интервал разницы RMSE (first минус second); блок - календарные сутки."""
    frame = pd.DataFrame({"day": days, "a": (first - actual) ** 2, "b": (second - actual) ** 2, "n": 1.0})
    blocks = frame.groupby("day").sum().to_numpy()
    rng = np.random.default_rng(20261113)
    draws = rng.integers(0, len(blocks), size=(REPLICATES, len(blocks)))
    totals = blocks[draws].sum(axis=1)
    diff = np.sqrt(totals[:, 0] / totals[:, 2]) - np.sqrt(totals[:, 1] / totals[:, 2])
    return float(np.quantile(diff, .025)), float(np.quantile(diff, .975))


def astana_frame():
    data = pd.read_csv(ASTANA_FILE, parse_dates=["time_utc", "time_local"])
    measured = data["PM2.5"].notna()
    return data.loc[measured.idxmax():measured[::-1].idxmax()].set_index("time_local")


def main():
    scaler = json.loads((RESULTS / "astana_scaler.json").read_text(encoding="utf-8"))
    reference = {s: dict(np.load(RESULTS / f"astana_{s}_reference.npz")) for s in ("validation", "test")}
    runs, predictions = load_runs()
    runs.to_csv(RESULTS / "01_all_runs.csv", index=False, encoding="utf-8-sig")
    horizons = list(ft.HORIZONS)

    # ---- 1. Сводка по вариантам обучения (среднее и разброс по seed)
    summary = runs.groupby(["architecture", "regime", "split", "horizon_hours"]).agg(
        seeds=("seed", "nunique"), RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"), baseline_RMSE=("baseline_RMSE", "first"),
        best_epoch_mean=("best_epoch", "mean")).reset_index()
    summary.to_csv(RESULTS / "02_regimes_summary.csv", index=False, encoding="utf-8-sig")

    # ---- 2. Выбор варианта по validation: средняя по горизонтам доля RMSE от baseline, ансамбль seed
    selection = []
    for architecture in ARCHITECTURES:
        for regime in REGIMES:
            pred = ensemble(predictions, architecture, regime, "validation")
            if pred is None:
                continue
            ref = reference["validation"]
            ratios = [rmse(ref["actual"][:, i], pred[:, i]) / rmse(ref["actual"][:, i], ref["last"]) for i in range(len(horizons))]
            selection.append({"architecture": architecture, "regime": regime,
                              "validation_RMSE_ratio_to_baseline": float(np.mean(ratios)),
                              **{f"ratio_{h}h": r for h, r in zip(horizons, ratios)}})
    selection = pd.DataFrame(selection).sort_values(["architecture", "validation_RMSE_ratio_to_baseline"])
    selection.to_csv(RESULTS / "03_selection_by_validation.csv", index=False, encoding="utf-8-sig")
    chosen = {a: selection[selection.architecture == a].iloc[0]["regime"] for a in ARCHITECTURES}
    primary = selection.sort_values("validation_RMSE_ratio_to_baseline").iloc[0]["architecture"]

    # ---- 3. Итоговое сравнение на test
    test = reference["test"]
    days = pd.to_datetime(test["time"]).normalize()
    final = {a: ensemble(predictions, a, chosen[a], "test") for a in ARCHITECTURES}
    comparison, intervals, table = [], [], []
    for i, h in enumerate(horizons):
        actual, baseline = test["actual"][:, i], test["last"]
        row = {"horizon_hours": h, "baseline": {"RMSE": rmse(actual, baseline), "MAE": mae(actual, baseline)}}
        comparison.append({"horizon_hours": h, "model": "Baseline: как сейчас", "regime": "-", "examples": len(actual),
                           "MAE": mae(actual, baseline), "RMSE": rmse(actual, baseline)})
        for a in ARCHITECTURES:
            row[a] = {"RMSE": rmse(actual, final[a][:, i]), "MAE": mae(actual, final[a][:, i])}
            comparison.append({"horizon_hours": h, "model": MODEL_LABELS[a], "regime": REGIME_LABELS[chosen[a]],
                               "examples": len(actual), "MAE": row[a]["MAE"], "RMSE": row[a]["RMSE"]})
            low, high = bootstrap_difference(actual, final[a][:, i], baseline, days)
            intervals.append({"horizon_hours": h, "comparison": f"{MODEL_LABELS[a]} минус baseline",
                              "RMSE_difference": row[a]["RMSE"] - row["baseline"]["RMSE"], "CI95_low": low, "CI95_high": high})
        low, high = bootstrap_difference(actual, final["transformer"][:, i], final["lstm"][:, i], days)
        intervals.append({"horizon_hours": h, "comparison": "Transformer минус LSTM",
                          "RMSE_difference": row["transformer"]["RMSE"] - row["lstm"]["RMSE"], "CI95_low": low, "CI95_high": high})
        table.append(row)
    comparison = pd.DataFrame(comparison)
    intervals = pd.DataFrame(intervals)
    intervals["verdict"] = np.where(intervals.CI95_high < 0, "первая модель точнее",
                                    np.where(intervals.CI95_low > 0, "вторая модель точнее", "интервал включает ноль"))
    comparison.to_csv(RESULTS / "04_final_comparison_test.csv", index=False, encoding="utf-8-sig")
    intervals.to_csv(RESULTS / "05_paired_block_bootstrap.csv", index=False, encoding="utf-8-sig")

    # ---- 4. Режим сайта «Астана сейчас»: вход - оценка CAMS вместо измерений
    frame = astana_frame()
    fit_mask = (frame.index < pd.Timestamp(scaler["validation_end"])) & frame["PM2.5"].notna() & frame["CAMS_PM2.5"].notna()
    slope, intercept = np.polyfit(frame.loc[fit_mask, "CAMS_PM2.5"], frame.loc[fit_mask, "PM2.5"], 1)
    calibration = {"slope": round(float(slope), 4), "intercept": round(float(intercept), 3),
                   "fit_hours": int(fit_mask.sum()),
                   "correlation": round(float(np.corrcoef(frame.loc[fit_mask, "CAMS_PM2.5"], frame.loc[fit_mask, "PM2.5"])[0, 1]), 3)}
    auto = frame[ft.NUMERIC + ["WDIR"]].copy()
    auto["PM2.5"] = (frame["CAMS_PM2.5"] * slope + intercept).clip(lower=0)
    auto_features = ft.build_features(auto, scaler)
    windows = ft.make_windows(frame[ft.NUMERIC + ["WDIR"]], scaler, scaler["train_end"], scaler["validation_end"])["test"]
    position = windows["position"]
    usable = np.isfinite(auto["PM2.5"].to_numpy()[position - 1])
    x_auto = np.stack([auto_features[p - ft.LOOKBACK:p] for p in position[usable]])
    last_auto = auto["PM2.5"].to_numpy()[position[usable] - 1]
    auto_rows = []
    for a in ARCHITECTURES:
        members = []
        for seed_dir in sorted(RUNS.glob(f"{a}_{chosen[a]}_seed*")):
            with np.load(seed_dir / "weights.npz") as f:
                members.append(numpy_models.FORWARD[a]({k: f[k].astype(np.float64) for k in f.files}, x_auto))
        pred = np.maximum(0.0, last_auto[:, None] + np.mean(members, axis=0) * scaler["target_std"])
        for i, h in enumerate(horizons):
            actual = windows["actual"][usable, i]
            auto_rows.append({"horizon_hours": h, "model": MODEL_LABELS[a], "examples": int(usable.sum()),
                              "RMSE_auto_input": rmse(actual, pred[:, i]), "MAE_auto_input": mae(actual, pred[:, i]),
                              "RMSE_cams_as_is": rmse(actual, last_auto),
                              "RMSE_measured_input": rmse(actual, final[a][usable, i])})
    auto_table = pd.DataFrame(auto_rows)
    auto_table.to_csv(RESULTS / "06_site_auto_mode_test.csv", index=False, encoding="utf-8-sig")

    # ---- 5. Графики
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 170})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    for ax, row in zip(axes, table):
        names = ["baseline", "lstm", "transformer"]
        values = [row[n]["RMSE"] for n in names]
        bars = ax.bar(["Как сейчас", "LSTM", "Transformer"], values, width=.5, color=[COLORS[n] for n in names])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va="bottom")
        ax.set_title(f"Через {row['horizon_hours']} ч")
        ax.grid(axis="y", alpha=.25)
    axes[0].set_ylabel("RMSE, мкг/м³")
    fig.suptitle("Астана, тестовый период: ошибка прогноза PM2.5")
    fig.savefig(RESULTS / "07_rmse_by_horizon.png", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), layout="constrained", sharey=False)
    test_summary = summary[summary.split == "test"]
    for ax, h in zip(axes, horizons):
        part = test_summary[test_summary.horizon_hours == h]
        positions = np.arange(len(REGIMES))
        for shift, a in zip((-.18, .18), ARCHITECTURES):
            rows_a = part[part.architecture == a].set_index("regime").reindex(REGIMES)
            ax.bar(positions + shift, rows_a.RMSE_mean, .34, yerr=rows_a.RMSE_std.fillna(0), capsize=3,
                   color=COLORS[a], label=MODEL_LABELS[a])
        ax.axhline(part.baseline_RMSE.iloc[0], color=COLORS["baseline"], lw=1.2, label="Как сейчас")
        ax.set_xticks(positions, ["Астана", "Пекин", "Пекин +\nдообучение"])
        ax.set_title(f"Через {h} ч")
        ax.grid(axis="y", alpha=.25)
        low = min(part.RMSE_mean.min(), part.baseline_RMSE.iloc[0])
        ax.set_ylim(low * .8, max(part.RMSE_mean.max(), part.baseline_RMSE.iloc[0]) * 1.08)
    axes[0].set_ylabel("RMSE на test, мкг/м³ (ось не от нуля)")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Перенос модели Пекин → Астана: три варианта обучения, среднее по трём seed")
    fig.savefig(RESULTS / "08_transfer_regimes.png", facecolor="white")
    plt.close(fig)

    # ---- 6. Пример для сайта и отчёта: 10 суток теста с самым заметным эпизодом
    times = pd.to_datetime(test["time"])
    series = pd.Series(test["actual"][:, 0], index=times)
    best_start, best_score = times[0], -1.0
    for start in pd.date_range(times[0].normalize(), times[-1].normalize() - pd.Timedelta(days=10), freq="D"):
        part = series[start:start + pd.Timedelta(days=10)]
        if len(part) >= 230 and part.std() > best_score:
            best_start, best_score = start, float(part.std())
    in_window = (times >= best_start) & (times < best_start + pd.Timedelta(days=10))
    sample = {}
    for i, h in enumerate(horizons):
        target_time = times[in_window] + pd.Timedelta(hours=h - 1)
        sample[str(h)] = {"time": [t.strftime("%Y-%m-%dT%H:%M") for t in target_time],
                          "actual": np.round(test["actual"][in_window, i], 1).tolist(),
                          **{a: np.round(final[a][in_window, i], 1).tolist() for a in ARCHITECTURES}}
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), layout="constrained", sharex=True)
    for ax, h in zip(axes, horizons):
        s = sample[str(h)]
        t = pd.to_datetime(s["time"])
        ax.plot(t, s["actual"], color="#243746", lw=1.4, label="Факт")
        for a in ARCHITECTURES:
            ax.plot(t, s[a], color=COLORS[a], lw=1.2, label=MODEL_LABELS[a])
        ax.set_ylabel(f"+{h} ч, мкг/м³")
        ax.grid(alpha=.25)
    axes[0].legend(frameon=False, ncol=3)
    fig.suptitle("Астана: прогноз против факта, пример из тестового периода")
    fig.savefig(RESULTS / "09_forecast_example.png", facecolor="white")
    plt.close(fig)

    # ---- 7. Файлы для сайта
    SITE_ASSETS.mkdir(parents=True, exist_ok=True)
    for old in SITE_ASSETS.glob("*.npz"):
        old.unlink()
    models = {}
    for a in ARCHITECTURES:
        files = []
        for seed_dir in sorted(RUNS.glob(f"{a}_{chosen[a]}_seed*")):
            name = f"{a}_{seed_dir.name.split('_')[-1]}.npz"
            shutil.copyfile(seed_dir / "weights.npz", SITE_ASSETS / name)
            files.append(name)
        models[a] = {"label": MODEL_LABELS[a], "regime": chosen[a], "regime_label": REGIME_LABELS[chosen[a]], "files": files}
    train_part = frame[frame.index < pd.Timestamp(scaler["train_end"])]
    site_fields = {"pm25": "PM2.5", "temp": "TEMP", "pres": "PRES", "dewp": "DEWP", "rain": "RAIN", "wspm": "WSPM"}
    measured = frame["PM2.5"].dropna()
    manifest = {
        "scaler": {k: scaler[k] for k in ("median", "mean", "std", "target_std")},
        "primary": primary, "models": models, "cams_calibration": calibration,
        "training_ranges": {f: {"min": float(train_part[c].min()), "max": float(train_part[c].max())} for f, c in site_fields.items()},
        "dataset": {"measured_first": str(measured.index.min()), "measured_last": str(measured.index.max()),
                    "measured_hours": int(len(measured)), "split_sizes": scaler["split_sizes"]},
    }
    (SITE_ASSETS / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    by_h = {r["horizon_hours"]: r for r in table}
    gain = {a: {h: 100 * (1 - by_h[h][a]["RMSE"] / by_h[h]["baseline"]["RMSE"]) for h in horizons} for a in ARCHITECTURES}
    auto_primary = auto_table[auto_table.model == MODEL_LABELS[primary]].set_index("horizon_hours")
    period = f"{times[0]:%d.%m.%Y} – {times[-1]:%d.%m.%Y}"
    notes = [
        f"Модели проверены на измерениях Астаны, которые они не видели: {period}, "
        + f"{len(times):,}".replace(",", " ") + " прогнозов.",
        "Через 1 час прогноз почти совпадает с последним измерением: воздух за час меняется мало. "
        f"Через 24 часа {MODEL_LABELS[primary]} точнее правила «как сейчас» на {gain[primary][24]:.0f}%.",
        "Резкие пики загрязнения модели обычно занижают, а спад после них предсказывают с опозданием.",
        "В режиме «Астана сейчас» на вход идёт не датчик, а оценка модели CAMS. С таким входом ошибка "
        f"{MODEL_LABELS[primary]} на тесте выше: " + ", ".join(
            f"{auto_primary.loc[h, 'RMSE_auto_input']:.1f} через {h} ч" for h in horizons) + " мкг/м³.",
        "Измерения монитора посольства США заканчиваются в начале марта 2025 года; более свежих открытых измерений в датасете нет.",
    ]
    quality = {"subtitle": f"Ошибка на тестовом периоде Астаны ({period}). Меньше — лучше; жирным выделен лучший результат.",
               "test_period": period, "test_windows": int(len(times)), "table": table, "sample": sample, "notes": notes,
               "auto_mode": json.loads(auto_table.to_json(orient="records")),
               "intervals": json.loads(intervals.to_json(orient="records"))}
    (SITE_ASSETS / "quality.json").write_text(json.dumps(quality, ensure_ascii=False), encoding="utf-8")

    # ---- 8. Итог
    def cell(row, name):
        return f"{row[name]['RMSE']:.2f}"
    lines = [
        "# Астана: LSTM и Transformer на местных данных", "",
        f"Тестовый период: {period}, прогнозов: {len(times)}. Окна: train {scaler['split_sizes']['train']}, "
        f"validation {scaler['split_sizes']['validation']}, test {scaler['split_sizes']['test']}.",
        "Вход: 24 часа, 13 признаков (PM2.5, погода, время). Выход: PM2.5 через 1, 6 и 24 часа.", "",
        "## Выбор варианта обучения по validation", "",
        "| Архитектура | Вариант | RMSE к baseline (среднее по горизонтам) |", "|---|---|---:|",
        *[f"| {MODEL_LABELS[r.architecture]} | {REGIME_LABELS[r.regime]} | {r.validation_RMSE_ratio_to_baseline:.4f} |"
          for r in selection.itertuples()], "",
        *[f"Для {MODEL_LABELS[a]} выбран вариант «{REGIME_LABELS[chosen[a]]}»." for a in ARCHITECTURES],
        f"Основная модель сайта (лучшая на validation): {MODEL_LABELS[primary]}.", "",
        "## Тест: RMSE, мкг/м³ (ансамбль трёх seed)", "",
        "| Горизонт | Как сейчас | LSTM | Transformer |", "|---:|---:|---:|---:|",
        *[f"| {r['horizon_hours']} ч | {cell(r, 'baseline')} | {cell(r, 'lstm')} | {cell(r, 'transformer')} |" for r in table], "",
        "## Парный блочный bootstrap (блок - сутки, 2000 повторов), разница RMSE", "",
        "| Горизонт | Сравнение | Разница | 95% интервал | Вывод |", "|---:|---|---:|---|---|",
        *[f"| {r.horizon_hours} ч | {r.comparison} | {r.RMSE_difference:+.2f} | [{r.CI95_low:+.2f}, {r.CI95_high:+.2f}] | {r.verdict} |"
          for r in intervals.itertuples()], "",
        "## Перенос Пекин → Астана: RMSE на test, среднее по seed", "",
        "| Архитектура | Вариант | 1 ч | 6 ч | 24 ч |", "|---|---|---:|---:|---:|",
        *[f"| {MODEL_LABELS[a]} | {REGIME_LABELS[g]} | " + " | ".join(
            f"{test_summary[(test_summary.architecture == a) & (test_summary.regime == g) & (test_summary.horizon_hours == h)].RMSE_mean.iloc[0]:.2f}"
            for h in horizons) + " |" for a in ARCHITECTURES for g in REGIMES
          if len(test_summary[(test_summary.architecture == a) & (test_summary.regime == g)])], "",
        "## Режим сайта «Астана сейчас» (вход - оценка CAMS)", "",
        f"Калибровка CAMS к измерениям: PM2.5 = {calibration['slope']} × CAMS + {calibration['intercept']}; "
        f"корреляция {calibration['correlation']} на {calibration['fit_hours']} общих часах до тестового периода.", "",
        "| Горизонт | Модель | RMSE, вход CAMS | RMSE, вход измерения | RMSE «CAMS как есть» |", "|---:|---|---:|---:|---:|",
        *[f"| {r.horizon_hours} ч | {r.model} | {r.RMSE_auto_input:.2f} | {r.RMSE_measured_input:.2f} | {r.RMSE_cams_as_is:.2f} |"
          for r in auto_table.itertuples()], "",
        "## Файлы", "",
        "- `01_all_runs.csv` - все запуски; `02_regimes_summary.csv` - среднее по seed.",
        "- `03_selection_by_validation.csv` - выбор варианта; `04_final_comparison_test.csv` - итог на test.",
        "- `05_paired_block_bootstrap.csv` - интервалы; `06_site_auto_mode_test.csv` - режим сайта с входом CAMS.",
        "- `07_rmse_by_horizon.png`, `08_transfer_regimes.png`, `09_forecast_example.png` - графики.", "",
        "![Ошибка по горизонтам](07_rmse_by_horizon.png)", "", "![Варианты обучения](08_transfer_regimes.png)", "",
        "![Пример прогноза](09_forecast_example.png)",
    ]
    (RESULTS / "ИТОГ_АСТАНА.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:40]))
    print(f"\nФайлы сайта: {SITE_ASSETS}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
