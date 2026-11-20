"""Запуск веб-приложения из PyCharm: откройте этот файл и нажмите Run.

Браузер откроется автоматически по адресу http://localhost:8501.
Остановить приложение - кнопка Stop в PyCharm.
"""
import subprocess
import sys
from pathlib import Path

app = Path(__file__).resolve().parent / "app.py"
subprocess.run([sys.executable, "-m", "streamlit", "run", str(app),
                "--server.port", "8501", "--browser.gatherUsageStats", "false"], check=False)
