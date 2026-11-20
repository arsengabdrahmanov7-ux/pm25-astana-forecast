"""Сбор почасовых измерений PM2.5 в Астане из открытого архива AirNow.

Источник: монитор посольства США в Астане (код станции KAZ010001), файлы
HourlyData_YYYYMMDDHH.dat в архиве files.airnowtech.org. В каждом файле лежат
измерения всех станций мира за один час, поэтому скрипт скачивает файл,
оставляет только строки Астаны и ничего лишнего на диск не пишет.

Загрузка возобновляемая: результат сохраняется по месяцам в data/raw/airnow,
готовые месяцы при повторном запуске пропускаются.

Запуск:  python download_airnow_astana.py --start 2018-06 --end 2025-03
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "data" / "raw" / "airnow"
URL = "https://s3-us-west-1.amazonaws.com/files.airnowtech.org/airnow/{y}/{ymd}/HourlyData_{ymdh}.dat"
STATION = b"|KAZ010001|"


def fetch(stamp: pd.Timestamp) -> tuple[str, list[str], str]:
    """Возвращает (час, строки Астаны, статус)."""
    ymdh = stamp.strftime("%Y%m%d%H")
    url = URL.format(y=ymdh[:4], ymd=ymdh[:8], ymdh=ymdh)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:
                body = response.read()
            rows = [line.decode("latin-1").strip() for line in body.splitlines() if STATION in line]
            return ymdh, rows, "ok"
        except urllib.error.HTTPError as exc:
            if exc.code in (403, 404):
                return ymdh, [], "missing"
        except Exception:  # noqa: BLE001 - сеть, повторяем
            pass
        time.sleep(1.5 * (attempt + 1))
    return ymdh, [], "failed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2018-06")
    parser.add_argument("--end", default="2025-03", help="последний месяц включительно")
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for month in pd.period_range(args.start, args.end, freq="M"):
        target = OUT / f"astana_{month}.psv"
        if target.is_file():
            continue
        hours = pd.date_range(month.start_time, month.end_time.floor("h"), freq="h")
        started = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(fetch, hours))
        failed = [stamp for stamp, _, status in results if status == "failed"]
        if failed:
            print(f"{month}: не скачано {len(failed)} файлов, месяц будет повторён при следующем запуске", flush=True)
            continue
        rows = [row for _, block, _ in sorted(results) for row in block]
        missing = sum(status == "missing" for _, _, status in results)
        target.write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
        print(f"{month}: строк {len(rows)}, файлов нет {missing}, {time.perf_counter() - started:.0f} с", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
