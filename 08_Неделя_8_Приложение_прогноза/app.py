"""Веб-приложение: прогноз PM2.5 на 1, 6 и 24 часа по введённым данным.

Запуск (из этой папки):  streamlit run app.py
или просто запустите run_app.py в PyCharm.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import forecast_core as core

BASE = Path(__file__).resolve().parent
PROJECT = BASE.parent
EXAMPLE = BASE / "examples" / "пример_Пекин_Aotizhongxin_осень.csv"
WEEK6_METRICS = PROJECT / "06_Неделя_6_Анализ_ошибок" / "results" / "01_overall_metrics_by_horizon.csv"

HISTORY_COLOR = "#2a78d6"
FORECAST_COLOR = "#eb6834"
STATUS_COLORS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}

st.set_page_config(page_title="Прогноз PM2.5", page_icon="🌫️", layout="wide")


@st.cache_resource
def get_models():
    return core.load_models()


def wind_options():
    return [f"{ru} ({en})" for ru, en in zip(core.COMPASS_RU, core.COMPASS)]


def wind_from_option(value):
    if value is None or (isinstance(value, float) and np.isnan(value)) or value == "":
        return None
    return str(value).split(" ")[0]


def editor_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Перевод румбов в формат выпадающего списка редактора."""
    out = df.copy()
    labels = dict(zip(core.COMPASS_RU, wind_options())) | dict(zip(core.COMPASS, wind_options()))
    out["wd"] = out["wd"].map(lambda v: labels.get(str(v).strip().upper(), None) if pd.notna(v) else None)
    return out


def column_config(co_unit: str):
    cfg = {"datetime": st.column_config.DatetimeColumn(core.COLUMN_LABELS["datetime"], format="DD.MM.YYYY HH:mm",
                                                       step=3600, required=True)}
    for col in core.NUMERIC:
        label = core.COLUMN_LABELS[col]
        if col == "CO":
            label = f"CO, {co_unit}"
        cfg[col] = st.column_config.NumberColumn(label, format="%.2f" if col in ("CO", "RAIN") and co_unit == "мг/м³" else "%.1f")
    cfg["wd"] = st.column_config.SelectboxColumn(core.COLUMN_LABELS["wd"], options=wind_options())
    return cfg


def parse_numbers(text: str):
    parts = [p for p in re.split(r"[\s;]+", text.replace(",", " ").strip()) if p]
    values = []
    for p in parts:
        if p in {"-", "?", "нет"}:
            values.append(np.nan)
        else:
            values.append(float(p))
    return values


def read_upload(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raw = file.getvalue()
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    sep = ";" if text.count(";") > text.count(",") else ","
    return pd.read_csv(io.StringIO(text), sep=sep)


def to_model_units(df: pd.DataFrame, co_unit: str) -> pd.DataFrame:
    out = df.copy()
    if "wd" in out:
        out["wd"] = out["wd"].map(wind_from_option)
    if co_unit == "мг/м³" and "CO" in out:
        out["CO"] = pd.to_numeric(out["CO"], errors="coerce") * 1000.0
    return out


# ----------------------------------------------------------- боковая панель

with st.sidebar:
    st.header("Настройки")
    place = st.text_input("Город / пост наблюдения", value="Астана")
    co_unit = st.radio("В каких единицах вводите CO?", ["мг/м³", "мкг/м³"], index=0,
                       help="Казгидромет и большинство сайтов дают CO в мг/м³. "
                            "Модель обучалась на мкг/м³, перевод выполняется автоматически (×1000).")
    st.divider()
    st.markdown(
        "**Модель:** Transformer (d_model=32, 1 блок Encoder), обучен на почасовых данных "
        "12 станций Пекина (2013-2017), выбран по validation на неделе 5.\n\n"
        "**Вход:** последние 24 часа.\n\n**Выход:** PM2.5 через 1, 6 и 24 часа."
    )
    st.caption("Учебный проект. Прогноз не является официальным и не заменяет данные Казгидромета.")

st.title("🌫️ Прогноз загрязнения воздуха PM2.5")
st.markdown(
    f"Введите измерения за **последние 24 часа** для пункта «{place}» - модель покажет ожидаемую "
    "концентрацию мелкодисперсных частиц PM2.5 **через 1, 6 и 24 часа**."
)

with st.expander("📘 Как пользоваться и где взять данные", expanded=False):
    st.markdown(
        """
1. Выберите способ ввода: **таблица** (вручную по часам), **быстрый ввод** (ряд PM2.5 + текущая погода)
   или **загрузка файла** CSV/Excel (шаблон можно скачать ниже).
2. Обязателен только **PM2.5** - остальные показатели можно оставить пустыми. Чем больше заполнено,
   тем ближе входные данные к тем, на которых училась модель.
3. Нажмите **«Построить прогноз»**.

**Где взять данные для Астаны:** почасовые PM2.5/PM10 - сайты и приложения мониторинга воздуха
(Казгидромет, AirKaz, IQAir); погода (температура, давление, точка росы, ветер, осадки) - архивы
метеонаблюдений (например, rp5). Единицы: концентрации в мкг/м³ (CO - в выбранных слева единицах),
давление в гПа (не в мм рт. ст.: 1 мм рт. ст. ≈ 1.333 гПа), ветер в м/с.
        """
    )

# ------------------------------------------------------------- ввод данных

st.subheader("1. Данные за последние 24 часа")
mode = st.radio("Способ ввода", ["📝 Таблица по часам", "⚡ Быстрый ввод", "📂 Загрузить файл"],
                horizontal=True, label_visibility="collapsed", key="mode")

input_df = None

if mode == "📝 Таблица по часам":
    c1, c2, c3, c4 = st.columns([1.2, 1, 1.4, 1.4])
    now = pd.Timestamp.now().floor("h")
    end_date = c1.date_input("Дата последнего измерения", value=now.date(), format="DD.MM.YYYY")
    end_hour = c2.selectbox("Час последнего измерения", list(range(24)), index=now.hour,
                            format_func=lambda h: f"{h:02d}:00")
    end_time = pd.Timestamp(end_date) + pd.Timedelta(hours=end_hour)
    if c3.button("🗒️ Новая пустая таблица", width="stretch") or "table" not in st.session_state:
        st.session_state.table = editor_frame(core.empty_template(end_time))
        st.session_state.table_version = st.session_state.get("table_version", 0) + 1
    elif st.session_state.get("table_end") != end_time and st.session_state.get("table_end") is not None:
        # Пользователь сменил дату/час - сдвигаем подписи часов, введённые значения сохраняются.
        current = st.session_state.get(f"editor_value_{st.session_state.table_version}", st.session_state.table)
        current = current.copy()
        current["datetime"] = pd.date_range(end=end_time, periods=len(current), freq="h")
        st.session_state.table = current
        st.session_state.table_version += 1
    st.session_state.table_end = end_time
    if c4.button("🔍 Демо-пример (Пекин)", width="stretch",
                 help="Реальные данные станции Aotizhongxin из тестового периода (14-15.10.2016)"):
        demo = pd.read_csv(EXAMPLE, parse_dates=["datetime"])
        if co_unit == "мг/м³":
            demo["CO"] = demo["CO"] / 1000.0
        st.session_state.table = editor_frame(demo)
        st.session_state.table_version = st.session_state.get("table_version", 0) + 1
        st.session_state.table_end = None  # дата берётся из примера, а не из полей выше
        st.info("Загружен пример: 14-15.10.2016, Пекин. Фактически через 6 ч было 162, через 24 ч - 128 мкг/м³.")
    st.caption("Строки - часы от старых к новым. Последняя строка - самое свежее измерение. "
               "Пустая ячейка = значение неизвестно.")
    edited = st.data_editor(st.session_state.table, column_config=column_config(co_unit), hide_index=True,
                            num_rows="fixed", width="stretch", height=420,
                            key=f"editor_{st.session_state.get('table_version', 0)}")
    st.session_state[f"editor_value_{st.session_state.get('table_version', 0)}"] = edited
    input_df = edited

elif mode == "⚡ Быстрый ввод":
    st.markdown("Введите **24 значения PM2.5** (мкг/м³) от самого старого часа к самому свежему "
                "через пробел или с новой строки. Неизвестный час - знак `-`.")
    c1, c2 = st.columns([1, 1])
    now = pd.Timestamp.now().floor("h")
    end_date = c1.date_input("Дата последнего измерения", value=now.date(), format="DD.MM.YYYY", key="q_date")
    end_hour = c2.selectbox("Час последнего измерения", list(range(24)), index=now.hour,
                            format_func=lambda h: f"{h:02d}:00", key="q_hour")
    pm_text = st.text_area("PM2.5 за 24 часа", height=90,
                           placeholder="например: 12 14 15 18 22 25 30 28 26 24 22 20 19 21 25 31 40 52 61 58 55 50 47 45")
    st.markdown("**Текущие условия** (необязательно; применяются ко всем 24 часам - это упрощение):")
    cols = st.columns(5)
    quick = {}
    fields = ["PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    for i, col in enumerate(fields):
        label = f"CO, {co_unit}" if col == "CO" else core.COLUMN_LABELS[col]
        quick[col] = cols[i % 5].number_input(label, value=None, placeholder="не знаю", key=f"q_{col}",
                                              min_value=None if col in ("TEMP", "DEWP") else 0.0)
    wd = cols[0].selectbox("Направление ветра", [None, *wind_options()],
                           format_func=lambda v: "не знаю" if v is None else v)
    if pm_text.strip():
        try:
            values = parse_numbers(pm_text)
        except ValueError:
            st.error("В ряду PM2.5 есть нечисловые значения. Используйте числа и знак «-» для пропусков.")
            values = None
        if values is not None:
            if len(values) > 24:
                st.info(f"Введено {len(values)} значений - использованы последние 24.")
                values = values[-24:]
            elif len(values) < 24:
                st.info(f"Введено {len(values)} значений - более ранние часы считаются неизвестными.")
                values = [np.nan] * (24 - len(values)) + values
            end_time = pd.Timestamp(end_date) + pd.Timedelta(hours=end_hour)
            frame = core.empty_template(end_time)
            frame["PM2.5"] = values
            for col, v in quick.items():
                frame[col] = v if v is not None else np.nan
            frame["wd"] = wd
            input_df = frame

else:
    template = core.empty_template()
    template.columns = [core.COLUMN_LABELS[c] if c != "CO" else f"CO, {co_unit}" for c in template.columns]
    st.download_button("⬇️ Скачать шаблон CSV на 24 часа", template.to_csv(index=False).encode("utf-8-sig"),
                       file_name="шаблон_24_часа.csv", mime="text/csv")
    st.caption("Столбцы: дата и час, PM2.5, PM10, SO2, NO2, CO, O3, температура, давление, точка росы, "
               "осадки, скорость и направление ветра. Подходят и английские коды (datetime, PM2.5, ..., wd). "
               "Если строк больше 24, берутся последние 24.")
    upload = st.file_uploader("Файл CSV или Excel", type=["csv", "xlsx", "xls"])
    if upload is not None:
        try:
            loaded = read_upload(upload)
            loaded.columns = [str(c).strip() for c in loaded.columns]
            loaded = loaded.rename(columns={f"CO, {co_unit}": "CO"})
            st.dataframe(loaded.tail(24), width="stretch", hide_index=True)
            input_df = loaded
        except Exception as exc:  # noqa: BLE001 - показываем пользователю
            st.error(f"Не удалось прочитать файл: {exc}")

# ---------------------------------------------------------------- прогноз

st.subheader("2. Прогноз")
go = st.button("🚀 Построить прогноз", type="primary", disabled=input_df is None)
if go and input_df is not None:
    try:
        st.session_state.result = core.forecast(to_model_units(input_df, co_unit), get_models())
        st.session_state.result_place = place
    except ValueError as exc:
        st.session_state.pop("result", None)
        st.error(f"⚠️ {exc}")

result: core.Forecast | None = st.session_state.get("result")
if result is None:
    st.info("Заполните данные и нажмите «Построить прогноз».")
else:
    table = result.table
    st.markdown(f"**{st.session_state.get('result_place', place)}** · последнее измерение "
                f"{result.last_time:%d.%m.%Y %H:%M} · PM2.5 = **{result.last_pm25:.0f} мкг/м³**")
    cards = st.columns(3)
    for card, (_, row) in zip(cards, table.iterrows()):
        value = row["Прогноз PM2.5, мкг/м³"]
        with card.container(border=True):
            st.metric(f"Через {row['Горизонт, ч']} ч · {row['Время прогноза']:%d.%m %H:%M}",
                      f"{value:.0f} мкг/м³", delta=f"{value - result.last_pm25:+.0f} к последнему измерению",
                      delta_color="inverse")
            st.markdown(f"<span style='color:{STATUS_COLORS[row['_status']]};font-size:1.3em'>●</span> "
                        f"**{row['Уровень'][2:]}** уровень", unsafe_allow_html=True)
            st.caption(f"Разброс 36 вариантов модели: {row['Мин. среди 36 вариантов']:.0f}"
                       f" - {row['Макс. среди 36 вариантов']:.0f}")

    for note in result.warnings:
        st.warning(note, icon="⚠️")

    # --- график: история (линия) + прогноз (точки с разбросом)
    hist = result.history[["datetime", "PM2.5"]].rename(columns={"datetime": "Время", "PM2.5": "PM2.5"})
    hist["Ряд"] = "Измерения"
    fc = pd.DataFrame({
        "Время": table["Время прогноза"], "PM2.5": table["Прогноз PM2.5, мкг/м³"],
        "мин": table["Мин. среди 36 вариантов"], "макс": table["Макс. среди 36 вариантов"],
        "Горизонт": table["Горизонт, ч"].map(lambda h: f"+{h} ч"),
    })
    fc["Ряд"] = "Прогноз"
    bridge = pd.concat([pd.DataFrame({"Время": [result.last_time], "PM2.5": [result.last_pm25]}),
                        fc[["Время", "PM2.5"]]])
    color = alt.Scale(domain=["Измерения", "Прогноз"], range=[HISTORY_COLOR, FORECAST_COLOR])
    x = alt.X("Время:T", title=None, axis=alt.Axis(format="%d.%m %H:%M", grid=False))
    y = alt.Y("PM2.5:Q", title="PM2.5, мкг/м³")
    thresholds = pd.DataFrame({"y": [35, 75, 150], "label": ["35", "75", "150"]})
    ymax = float(max(hist["PM2.5"].max(skipna=True), fc["макс"].max())) * 1.1
    rules = alt.Chart(thresholds[thresholds.y < ymax]).mark_rule(strokeDash=[2, 4], color="#9a9a9a", strokeWidth=1) \
        .encode(y="y:Q")
    rule_text = alt.Chart(thresholds[thresholds.y < ymax]).mark_text(align="left", dx=4, dy=-6, color="#6b6b6b",
                                                                      fontSize=11) \
        .encode(y="y:Q", x=alt.value(0), text=alt.Text("label:N"))
    line = alt.Chart(hist.dropna()).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=36, filled=True)).encode(
        x=x, y=y, color=alt.Color("Ряд:N", scale=color, legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("Время:T", format="%d.%m.%Y %H:%M"), alt.Tooltip("PM2.5:Q", format=".0f")])
    dash = alt.Chart(bridge).mark_line(strokeDash=[6, 4], strokeWidth=2, color=FORECAST_COLOR).encode(x=x, y=y)
    band = alt.Chart(fc).mark_rule(strokeWidth=3, color=FORECAST_COLOR, opacity=.35).encode(x=x, y="мин:Q", y2="макс:Q")
    points = alt.Chart(fc).mark_point(size=110, filled=True, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=alt.Color("Ряд:N", scale=color),
        tooltip=["Горизонт:N", alt.Tooltip("Время:T", format="%d.%m.%Y %H:%M"),
                 alt.Tooltip("PM2.5:Q", title="Прогноз", format=".0f"),
                 alt.Tooltip("мин:Q", title="Мин. вариант", format=".0f"),
                 alt.Tooltip("макс:Q", title="Макс. вариант", format=".0f")])
    labels = alt.Chart(fc).mark_text(dy=-16, fontSize=12, color="#3a3a3a").encode(x=x, y=y, text="Горизонт:N")
    chart = (rules + rule_text + line + dash + band + points + labels).properties(height=380) \
        .configure_view(strokeWidth=0).interactive(bind_y=False)
    st.altair_chart(chart, width="stretch")
    st.caption("Синяя линия - введённые измерения, оранжевые точки - прогноз. Вертикальная полоса - разброс "
               "между 36 вариантами модели (не доверительный интервал). Пунктир - учебные пороги 35/75/150 мкг/м³ "
               "из недели 7 (не официальные нормы).")

    shown = table.drop(columns=["_status"]).copy()
    shown["Время прогноза"] = shown["Время прогноза"].dt.strftime("%d.%m.%Y %H:%M")
    st.dataframe(shown, hide_index=True, width="stretch")
    st.download_button("⬇️ Скачать прогноз (CSV)", shown.to_csv(index=False).encode("utf-8-sig"),
                       file_name="прогноз_PM25.csv", mime="text/csv")

# ------------------------------------------------------------- о модели

st.subheader("3. Насколько можно доверять прогнозу")
c1, c2 = st.columns([1.1, 1])
with c1:
    if WEEK6_METRICS.is_file():
        m = pd.read_csv(WEEK6_METRICS)
        m["Модель"] = m["model"].map(lambda s: "Transformer" if s.startswith("Transformer") else "Последнее измерение")
        pivot = m.pivot_table(index="horizon_hours", columns="Модель", values="RMSE").reset_index()
        pivot.columns.name = None
        pivot = pivot.rename(columns={"horizon_hours": "Горизонт, ч"})
        pivot["Улучшение"] = (1 - pivot["Transformer"] / pivot["Последнее измерение"]).map(lambda v: f"{v:.1%}")
        st.markdown("**Ошибка RMSE на тестовом периоде Пекина** (сен 2016 - фев 2017, 12 станций), мкг/м³:")
        st.dataframe(pivot.round(1), hide_index=True, width="stretch")
with c2:
    st.markdown(
        """
- Через **1 час** прогноз почти совпадает с последним измерением - так и должно быть, воздух меняется плавно.
- Через **24 часа** модель заметно лучше простого правила «как сейчас» (RMSE ниже на 12%),
  но ошибка всё равно большая: резкие эпизоды смога модель часто недооценивает.
- Модель обучена **на Пекине**. Для Астаны (другой климат, отопительный сезон, морозы до -40 °C)
  качество не проверялось на местных данных - это перенос модели. Приложение предупреждает,
  если значения выходят за диапазон обучающих данных.
- Для новой точки нет кода станции, поэтому прогноз усредняется по 12 станциям × 3 моделям.
        """
    )
