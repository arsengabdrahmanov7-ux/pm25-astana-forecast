"""Первичная проверка датасета Beijing Multi-Site Air Quality (UCI 501).

Запуск без параметров: python first_week_eda.py
Данные находятся в data, результаты сохраняются в results рядом со скриптом.
Скрипт использует только стандартную библиотеку Python.
"""

import argparse
import csv
import io
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path


def csv_files(archive_path):
    with zipfile.ZipFile(archive_path) as outer:
        inner_name = "PRSA2017_Data_20130301-20170228.zip"
        if inner_name not in outer.namelist():
            raise ValueError(f"В архиве нет {inner_name}")
        with zipfile.ZipFile(io.BytesIO(outer.read(inner_name))) as inner:
            for name in sorted(inner.namelist()):
                if name.lower().endswith(".csv"):
                    yield name, inner.read(name)


def main(path, output_dir):
    total = 0
    stations = {}
    for name, contents in csv_files(path):
        rows = csv.DictReader(io.StringIO(contents.decode("utf-8-sig")))
        count = 0
        missing = Counter()
        first = last = None
        values = []
        timestamps = set()
        duplicate_timestamps = 0
        for row in rows:
            count += 1
            stamp = datetime(int(row["year"]), int(row["month"]), int(row["day"]), int(row["hour"]))
            first = stamp if first is None else min(first, stamp)
            last = stamp if last is None else max(last, stamp)
            if stamp in timestamps:
                duplicate_timestamps += 1
            timestamps.add(stamp)
            for column, value in row.items():
                if value in ("", "NA"):
                    missing[column] += 1
            if row["PM2.5"] not in ("", "NA"):
                values.append(float(row["PM2.5"]))
        total += count
        station = Path(name).stem.split("_")[2]
        stations[station] = {
            "rows": count,
            "first": first.isoformat(sep=" "),
            "last": last.isoformat(sep=" "),
            "duplicate_timestamps": duplicate_timestamps,
            "missing_hours": int((last - first).total_seconds() // 3600) + 1 - len(timestamps),
            "missing_pm25": missing["PM2.5"],
            "missing_pm25_pct": round(missing["PM2.5"] / count * 100, 2),
            "missing_by_column": dict(missing),
            "pm25_mean": round(sum(values) / len(values), 2) if values else None,
            "pm25_min": min(values) if values else None,
            "pm25_max": max(values) if values else None,
        }
    output_dir.mkdir(parents=True, exist_ok=True)
    missing_total = sum(item["missing_pm25"] for item in stations.values())
    report = {"total_rows": total, "station_count": len(stations), "missing_pm25_total": missing_total,
              "missing_pm25_total_pct": round(missing_total / total * 100, 2), "stations": stations}
    (output_dir / "eda_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    fields = ["station", "rows", "first", "last", "duplicate_timestamps", "missing_hours", "missing_pm25",
              "missing_pm25_pct", "pm25_mean", "pm25_min", "pm25_max"]
    with (output_dir / "stations_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for name, item in stations.items():
            writer.writerow({"station": name, **{field: item[field] for field in fields[1:]}})
    with (output_dir / "missing_by_feature.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["station", "feature", "missing_count", "missing_pct"])
        for name, item in stations.items():
            for feature, count in sorted(item["missing_by_column"].items()):
                writer.writerow([name, feature, count, round(count / item["rows"] * 100, 3)])
    selected = stations["Aotizhongxin"]
    lines = ["Первая неделя: первичная проверка Beijing Multi-Site Air Quality.",
             f"Станций: {len(stations)}. Всего записей: {total:,}.",
             f"Пропусков PM2.5: {missing_total:,} ({report['missing_pm25_total_pct']:.2f}%).",
             f"Повторяющихся часов: {sum(x['duplicate_timestamps'] for x in stations.values())}.",
             f"Пропущенных часов: {sum(x['missing_hours'] for x in stations.values())}.",
             f"Aotizhongxin: {selected['rows']} записей, {selected['missing_pm25']} пропусков PM2.5.",
             f"Средняя PM2.5: {selected['pm25_mean']}; диапазон: {selected['pm25_min']} - {selected['pm25_max']} мкг/м3."]
    text = "\n".join(lines)
    (output_dir / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"Результаты сохранены: {output_dir}")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=base / "data" / "uci_air_quality.zip")
    parser.add_argument("--output", type=Path, default=base / "results")
    args = parser.parse_args()
    if not args.archive.is_file():
        raise SystemExit(f"Не найден архив {args.archive}. Распакуйте весь проект вместе с папкой data.")
    main(args.archive, args.output)
