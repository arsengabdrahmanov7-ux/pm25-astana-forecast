"""Сайт прогноза PM2.5 для Астаны.

Запуск из PyCharm: откройте этот файл и нажмите Run. Сайт откроется в браузере
по адресу http://127.0.0.1:8600. Остановить - кнопка Stop.
"""
from __future__ import annotations

import os
import sys
import threading
import webbrowser
from pathlib import Path

import pandas as pd
import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import engine as core  # noqa: E402

PORT = 8600
ENGINE = core.Engine()


def error(message: str, status: int = 400) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def index(request):
    return FileResponse(BASE / "static" / "index.html", headers={"Cache-Control": "no-store"})


async def meta(request):
    manifest = ENGINE.manifest
    return JSONResponse({"primary": manifest["primary"], "quality": ENGINE.quality,
                         "cams_calibration": manifest.get("cams_calibration") or {"slope": 1.0, "intercept": 0.0},
                         "dataset": manifest.get("dataset", {}), "models": {
                             name: {k: v for k, v in info.items() if k != "files"}
                             for name, info in manifest["models"].items()}})


async def live(request):
    try:
        return JSONResponse(await run_in_threadpool(ENGINE.live))
    except Exception as exc:  # noqa: BLE001 - нет сети или сервис недоступен
        print(f"/api/live: {exc!r}", file=sys.stderr, flush=True)
        return JSONResponse({"error": "Не удалось получить свежие данные по Астане. Проверьте подключение к интернету "
                                      "или загрузите свои данные.", "detail": type(exc).__name__ + ": " + str(exc)[:200]},
                            status_code=502)


async def forecast(request):
    try:
        body = await request.json()
        rows = body.get("rows") if isinstance(body, dict) else None
        if not isinstance(rows, list):
            return error("Ожидался список строк с данными за 24 часа.")
        return JSONResponse(await run_in_threadpool(ENGINE.forecast, rows))
    except core.InputError as exc:
        return error(str(exc))
    except ValueError:
        return error("Не удалось разобрать данные.")


async def parse(request):
    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return error("Файл не получен.")
    content = await upload.read()
    if len(content) > 5_000_000:
        return error("Файл слишком большой (больше 5 МБ).")
    try:
        return JSONResponse({"rows": await run_in_threadpool(core.parse_table, upload.filename or "", content)})
    except core.InputError as exc:
        return error(str(exc))
    except Exception:  # noqa: BLE001 - повреждённый или неподходящий файл
        return error("Не удалось прочитать файл. Нужен CSV или Excel со столбцами времени и PM2.5.")


async def template(request):
    end = pd.Timestamp.now(tz=core.ZONE).tz_localize(None).floor("h")
    frame = pd.DataFrame({"time": pd.date_range(end=end, periods=24, freq="h").strftime("%Y-%m-%d %H:%M")})
    for field in core.FIELDS[1:]:
        frame[field] = ""
    return Response(frame.to_csv(index=False).encode("utf-8-sig"), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="template_24h.csv"'})


app = Starlette(routes=[
    Route("/", index),
    Route("/api/meta", meta),
    Route("/api/live", live),
    Route("/api/forecast", forecast, methods=["POST"]),
    Route("/api/parse", parse, methods=["POST"]),
    Route("/api/template.csv", template),
    Mount("/static", StaticFiles(directory=BASE / "static"), name="static"),
])


class NoStaleFiles(BaseHTTPMiddleware):
    """Браузер каждый раз сверяет файлы с сервером, поэтому правки стилей и скриптов видны сразу."""

    async def dispatch(self, request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.add_middleware(NoStaleFiles)


if __name__ == "__main__":
    # На хостинге адрес и порт задаются переменными HOST и PORT; дома сайт открывается только на этом компьютере.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", PORT))
    if "--no-browser" not in sys.argv and host == "127.0.0.1":
        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host=host, port=port, log_level="warning", proxy_headers=True, forwarded_allow_ips="*")
