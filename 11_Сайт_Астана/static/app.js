"use strict";

// ---------------------------------------------------------------- общее
const $ = (selector) => document.querySelector(selector);
const SVG = "http://www.w3.org/2000/svg";
const FIELDS = [
  ["time", "Час"], ["pm25", "PM2.5"], ["temp", "Темп., °C"], ["pres", "Давл., гПа"],
  ["dewp", "Точка росы, °C"], ["rain", "Осадки, мм"], ["wspm", "Ветер, м/с"], ["wdir", "Напр., °"],
];
// Ориентиры: 15 - суточная рекомендация ВОЗ, 35 - среднесуточная ПДК в Казахстане, 75 - учебный порог.
const LEVELS = [
  { upTo: 15, key: "good", name: "Чистый воздух",
    advice: "Можно проветривать и заниматься спортом на улице." },
  { upTo: 35, key: "warning", name: "Умеренное загрязнение",
    advice: "Чувствительным людям лучше сократить долгие нагрузки на улице." },
  { upTo: 75, key: "serious", name: "Повышенное загрязнение",
    advice: "Сократите время на улице, проветривайте коротко." },
  { upTo: Infinity, key: "critical", name: "Высокое загрязнение",
    advice: "Лучше остаться в помещении и закрыть окна; на улице поможет респиратор FFP2." },
];
const SERIES = {
  history: { label: "Измерения", color: "var(--ink-2)" },
  actual: { label: "Факт", color: "var(--ink-2)" },
  lstm: { label: "LSTM", color: "var(--series-lstm)" },
  transformer: { label: "Transformer", color: "var(--series-transformer)" },
};
const state = { rows: [], result: null, meta: null, source: "auto", sourceNote: "",
                visible: { lstm: true, transformer: true }, trustHorizon: "24", busy: false };

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (key === "text") node.textContent = value;
    else if (key === "class") node.className = value;
    else node.setAttribute(key, value);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}
function svg(tag, attrs = {}) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
const levelOf = (value) => LEVELS.find((level) => value < level.upTo) || LEVELS[LEVELS.length - 1];
const pad = (n) => String(n).padStart(2, "0");
const MONTHS = ["янв", "фев", "мар", "апр", "мая", "июн", "июл", "авг", "сен", "окт", "ноя", "дек"];
const hourText = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;
const dayText = (d) => `${d.getDate()} ${MONTHS[d.getMonth()]}`;
const stampText = (d) => `${dayText(d)}, ${hourText(d)}`;
const number = (value, digits = 0) => value == null || Number.isNaN(value) ? "-" : value.toFixed(digits).replace(".", ",");

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || "Сервер не ответил. Попробуйте ещё раз.");
  return body;
}
function setStatus(text, isError = false) {
  const node = $("#status");
  node.textContent = text;
  node.classList.toggle("error", isError);
}

// ---------------------------------------------------------------- тема
$("#theme").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("aua-theme", next); } catch (e) { /* личный режим браузера */ }
});

// ---------------------------------------------------------------- график
function niceMax(value) {
  const steps = [10, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400, 600, 800, 1000];
  return steps.find((step) => step >= value * 1.12) || Math.ceil(value / 500) * 500;
}

/** Линейный график с перекрестием и подсказкой. series: [{key, points:[{t, v, lo, hi, bridge}], markers, area}] */
function drawChart(svgNode, tooltip, series, options = {}) {
  svgNode.replaceChildren();
  const width = svgNode.clientWidth, height = svgNode.clientHeight;
  if (width < 160 || height < 120 || !series.length) return;  // график скрыт или слишком мал
  svgNode.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const box = { left: 40, right: width - (options.rightPad ?? 48), top: 14, bottom: height - 30 };
  const all = series.flatMap((s) => s.points);
  const values = all.flatMap((p) => [p.v, p.hi]).filter((v) => v != null);
  const yMax = niceMax(Math.max(10, ...values));
  const tMin = Math.min(...all.map((p) => p.t)), tMax = Math.max(...all.map((p) => p.t));
  const x = (t) => box.left + (t - tMin) / Math.max(1, tMax - tMin) * (box.right - box.left);
  const y = (v) => box.bottom - v / yMax * (box.bottom - box.top);

  for (let i = 0; i <= 4; i++) {
    const value = yMax / 4 * i;
    svgNode.append(svg("line", { x1: box.left, x2: box.right, y1: y(value), y2: y(value), class: i ? "grid-line" : "axis-line" }));
    const label = svg("text", { x: box.left - 8, y: y(value) + 4, "text-anchor": "end" });
    label.textContent = String(Math.round(value));
    svgNode.append(label);
  }
  const hour = 3600e3, span = tMax - tMin;
  const step = [3, 6, 12, 24, 48, 96].map((h) => h * hour).find((s) => span / s <= 7) || 168 * hour;
  const offset = new Date(tMin).getTimezoneOffset() * 60e3;
  let lastDay = "";
  for (let t = Math.ceil((tMin - offset) / step) * step + offset; t <= tMax; t += step) {
    const date = new Date(t);
    const text = svg("text", { x: x(t), y: box.bottom + 20, "text-anchor": "middle" });
    const day = dayText(date);
    text.textContent = step >= 24 * hour ? day : (day !== lastDay && lastDay ? `${day} ` : "") + hourText(date);
    lastDay = day;
    svgNode.append(text);
  }
  if (options.nowT != null) {
    svgNode.append(svg("line", { x1: x(options.nowT), x2: x(options.nowT), y1: box.top, y2: box.bottom, class: "now-line" }));
    const label = svg("text", { x: x(options.nowT) + 6, y: box.top + 10 });
    label.textContent = "прогноз →";
    svgNode.append(label);
  }

  const ends = [];
  for (const s of series) {
    const color = SERIES[s.key].color;
    const segments = [];
    let current = [];
    for (const p of s.points) {
      if (p.v == null) { if (current.length) segments.push(current); current = []; } else current.push(p);
    }
    if (current.length) segments.push(current);
    for (const segment of segments) {
      const d = segment.map((p, i) => `${i ? "L" : "M"}${x(p.t).toFixed(1)},${y(p.v).toFixed(1)}`).join("");
      if (s.area && segment.length > 1) {
        svgNode.append(svg("path", { d: `${d}L${x(segment[segment.length - 1].t)},${box.bottom}L${x(segment[0].t)},${box.bottom}Z`,
                                     class: "area", fill: color }));
      }
      svgNode.append(svg("path", { d, class: "line draw", stroke: color, pathLength: 1 }));
    }
    for (const p of s.points) {
      if (p.lo != null && p.hi != null && p.hi - p.lo > 0.05) {
        svgNode.append(svg("line", { x1: x(p.t), x2: x(p.t), y1: y(p.lo), y2: y(p.hi), class: "whisker", stroke: color }));
      }
    }
    if (s.markers) {
      for (const p of s.points) {
        if (p.v != null && !p.bridge) svgNode.append(svg("circle", { cx: x(p.t), cy: y(p.v), r: 5, fill: color, class: "ring" }));
      }
    }
    const last = [...s.points].reverse().find((p) => p.v != null);
    if (last && s.endLabel) ends.push({ y: y(last.v), x: x(last.t), value: last.v });
  }
  // Подписи концов линий: только если они не налезают друг на друга.
  ends.sort((a, b) => a.y - b.y);
  ends.forEach((end, i) => {
    if (i && end.y - ends[i - 1].y < 15) return;
    const label = svg("text", { x: end.x + 10, y: end.y + 4, class: "direct" });
    label.textContent = number(end.value);
    svgNode.append(label);
  });

  // Перекрестие: ищем ближайший час, показываем все ряды на нём.
  const cross = svg("line", { y1: box.top, y2: box.bottom, class: "cross", visibility: "hidden" });
  const hit = svg("rect", { x: box.left, y: box.top, width: box.right - box.left, height: box.bottom - box.top, fill: "transparent" });
  svgNode.append(cross, hit);
  const times = [...new Set(all.filter((p) => p.v != null).map((p) => p.t))].sort((a, b) => a - b);
  const show = (clientX) => {
    const rect = svgNode.getBoundingClientRect();
    const px = clientX - rect.left;
    const t = times.reduce((best, c) => Math.abs(x(c) - px) < Math.abs(x(best) - px) ? c : best, times[0]);
    cross.setAttribute("x1", x(t)); cross.setAttribute("x2", x(t)); cross.setAttribute("visibility", "visible");
    tooltip.replaceChildren(el("div", { class: "tooltip-title", text: stampText(new Date(t)) }));
    for (const s of series) {
      const p = s.points.find((q) => q.t === t && q.v != null && !q.bridge);
      if (!p) continue;
      const spread = p.lo != null && p.hi - p.lo > 0.05 ? ` (${number(p.lo)}-${number(p.hi)})` : "";
      tooltip.append(el("div", { class: "tooltip-row" }, [
        el("span", { class: `key ${s.key}` }), el("span", { text: SERIES[s.key].label }),
        el("b", { text: number(p.v, 1) + spread })]));
    }
    tooltip.hidden = false;
    const left = x(t) + 14 + tooltip.offsetWidth > width ? x(t) - 14 - tooltip.offsetWidth : x(t) + 14;
    tooltip.style.left = `${Math.max(0, left)}px`;
    tooltip.style.top = `${box.top + 6}px`;
  };
  hit.addEventListener("pointermove", (event) => show(event.clientX));
  hit.addEventListener("pointerdown", (event) => show(event.clientX));
  hit.addEventListener("pointerleave", () => { cross.setAttribute("visibility", "hidden"); tooltip.hidden = true; });
}

// ---------------------------------------------------------------- прогноз
let countFrame = 0;
function countTo(node, target) {
  cancelAnimationFrame(countFrame);
  const from = parseFloat(node.dataset.value || "0"), started = performance.now();
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const tick = (now) => {
    const k = reduce ? 1 : Math.min(1, (now - started) / 900);
    const eased = 1 - Math.pow(1 - k, 3);
    node.textContent = number(from + (target - from) * eased);
    if (k < 1) countFrame = requestAnimationFrame(tick); else node.dataset.value = String(target);
  };
  countFrame = requestAnimationFrame(tick);
}

function renderHero() {
  const result = state.result, now = result.last.pm25, level = levelOf(now);
  document.body.dataset.level = level.key;
  $("#now-label").textContent = state.source === "auto" ? "PM2.5 сейчас" : "PM2.5, последнее измерение";
  $("#now-time").textContent = stampText(new Date(result.last.time));
  countTo($("#now-value"), now);
  $("#scale-pointer").style.left = `${Math.min(now, 120) / 120 * 100}%`;
  $("#now-level").textContent = level.name;
  const primary = result.models[result.primary];
  const six = primary.horizons.find((h) => h.hours === 6) || primary.horizons[0];
  const order = LEVELS.map((l) => l.key);
  const shift = order.indexOf(levelOf(six.value).key) - order.indexOf(level.key);
  const when = hourText(new Date(six.time));
  const trend = shift > 0 ? ` К ${when} воздух станет хуже - проветрите сейчас.`
    : shift < 0 ? ` К ${when} станет чище - проветривание лучше отложить.` : "";
  $("#advice").textContent = level.advice + trend;
  $("#source-note").textContent = state.sourceNote;

  const cards = $("#cards");
  cards.replaceChildren();
  primary.horizons.forEach((horizon, index) => {
    const lvl = levelOf(horizon.value), delta = horizon.value - now;
    const models = el("div", { class: "card-models" });
    models.append(el("p", { class: "card-models-title", text: "Прогноз моделей" }));
    for (const [key, model] of Object.entries(result.models)) {
      models.append(el("div", {}, [el("span", { class: `key ${key}` }), el("span", { text: model.label }),
                                  el("b", { text: number(model.horizons[index].value) })]));
    }
    cards.append(el("article", { class: "card" }, [
      el("div", { class: "card-horizon", text: `Через ${horizon.hours} ч` }),
      el("div", { class: "card-when", text: stampText(new Date(horizon.time)) }),
      el("div", { class: "card-value", text: number(horizon.value) }),
      el("div", { class: "card-level" }, [el("span", { class: `dot ${lvl.key}` }), el("span", { text: lvl.name })]),
      el("div", { class: "card-delta", text: `${delta >= 0 ? "+" : "-"}${number(Math.abs(delta))} к текущему, разброс ${number(horizon.min)}-${number(horizon.max)}` }),
      models,
    ]));
  });

  const warnings = $("#warnings");
  warnings.replaceChildren(...result.warnings.map((text) => el("div", { class: "warning-item", text })));
  warnings.hidden = !result.warnings.length;
}

function renderForecastChart() {
  const result = state.result;
  if (!result) return;
  const lastT = new Date(result.last.time).getTime();
  const series = [{ key: "history", area: true, points: result.history.map((p) => ({ t: new Date(p.time).getTime(), v: p.pm25 })) }];
  for (const [key, model] of Object.entries(result.models)) {
    if (!state.visible[key]) continue;
    series.push({ key, markers: true, endLabel: true, points: [
      { t: lastT, v: result.last.pm25, bridge: true },
      ...model.horizons.map((h) => ({ t: new Date(h.time).getTime(), v: h.value, lo: h.min, hi: h.max }))] });
  }
  drawChart($("#chart"), $("#tooltip"), series, { nowT: lastT });

  const legend = $("#legend");
  legend.replaceChildren(el("span", { class: "chip static" }, [el("span", { class: "key history" }), el("span", { text: "Измерения" })]));
  for (const key of Object.keys(result.models)) {
    const chip = el("button", { class: "chip", type: "button", "aria-pressed": String(state.visible[key]) },
                    [el("span", { class: `key ${key}` }), el("span", { text: SERIES[key].label })]);
    chip.addEventListener("click", () => { state.visible[key] = !state.visible[key]; renderForecastChart(); });
    legend.append(chip);
  }

  const table = el("table");
  const names = Object.keys(result.models);
  table.append(el("tr", {}, [el("th", { text: "Время" }), ...names.map((k) => el("th", { text: `${SERIES[k].label}, мкг/м³` })),
                             ...names.map((k) => el("th", { text: `Разброс ${SERIES[k].label}` })), el("th", { text: "Как сейчас" })]));
  result.models[names[0]].horizons.forEach((horizon, i) => {
    table.append(el("tr", {}, [
      el("td", { text: `+${horizon.hours} ч · ${stampText(new Date(horizon.time))}` }),
      ...names.map((k) => el("td", { text: number(result.models[k].horizons[i].value, 1) })),
      ...names.map((k) => el("td", { text: `${number(result.models[k].horizons[i].min, 1)}-${number(result.models[k].horizons[i].max, 1)}` })),
      el("td", { text: number(result.last.pm25, 1) })]));
  });
  $("#forecast-table").replaceChildren(el("div", { class: "table-scroll" }, table));
}

// ---------------------------------------------------------------- Open-Meteo из браузера
// Данные запрашивает браузер посетителя: у каждого свой лимит Open-Meteo, общий адрес сервера не упирается в ограничение.
const OM = { lat: 51.128, lon: 71.428, tz: "Asia/Almaty" };
const WEATHER_API = { temp: "temperature_2m", pres: "surface_pressure", dewp: "dew_point_2m",
                      rain: "precipitation", wspm: "wind_speed_10m", wdir: "wind_direction_10m" };
const LIVE_NOTE = "PM2.5 - оценка атмосферной модели CAMS (Open-Meteo), приведённая к шкале измерений монитора в Астане; это не показания датчика. Погода - Open-Meteo.";

async function omGet(base, params) {
  const response = await fetch(`${base}?${new URLSearchParams(params)}`);
  if (!response.ok) throw new Error(`Open-Meteo ответил ${response.status}`);
  return response.json();
}

function almatyNowHour() {
  const text = new Date().toLocaleString("sv-SE", { timeZone: OM.tz });
  return `${text.slice(0, 10)}T${text.slice(11, 13)}:00`;
}

async function omWeather(extra) {
  let base = "https://api.open-meteo.com/v1/forecast";
  if (extra.end_date && Date.now() - new Date(`${extra.end_date}T00:00`).getTime() > 80 * 864e5) {
    base = "https://archive-api.open-meteo.com/v1/archive";
  }
  const hourly = (await omGet(base, { latitude: OM.lat, longitude: OM.lon, hourly: Object.values(WEATHER_API).join(","),
                                      timezone: OM.tz, wind_speed_unit: "ms", ...extra })).hourly;
  const byTime = new Map();
  hourly.time.forEach((time, i) => {
    const row = {};
    for (const [field, name] of Object.entries(WEATHER_API)) row[field] = hourly[name][i];
    byTime.set(time, row);
  });
  return byTime;
}

async function clientLive() {
  const [weather, air] = await Promise.all([
    omWeather({ past_days: 2, forecast_days: 1 }),
    omGet("https://air-quality-api.open-meteo.com/v1/air-quality",
          { latitude: OM.lat, longitude: OM.lon, hourly: "pm2_5", past_days: 2, forecast_days: 1, timezone: OM.tz }),
  ]);
  const calibration = (state.meta && state.meta.cams_calibration) || { slope: 1, intercept: 0 };
  const cams = new Map(air.hourly.time.map((time, i) => [time, air.hourly.pm2_5[i]]));
  const now = almatyNowHour();
  const times = [...weather.keys()].filter((time) => time <= now).sort().slice(-24);
  if (times.length < 24) throw new Error("Open-Meteo вернул неполные данные");
  const rows = times.map((time) => {
    const value = cams.get(time);
    const pm25 = value == null ? null : Math.round(Math.max(0, value * calibration.slope + calibration.intercept) * 10) / 10;
    return { time, pm25, ...weather.get(time) };
  });
  return { rows, note: LIVE_NOTE };
}

async function fillWeatherInBrowser() {
  const weatherFields = Object.keys(WEATHER_API);
  const empty = (v) => v === null || v === undefined || v === "";
  if (!state.rows.length || !state.rows.every((row) => weatherFields.every((f) => empty(row[f])))) return false;
  try {
    const first = String(state.rows[0].time).slice(0, 10);
    const last = String(state.rows[state.rows.length - 1].time).slice(0, 10);
    const weather = await omWeather({ start_date: first, end_date: last });
    let filled = 0;
    for (const row of state.rows) {
      const key = String(row.time).slice(0, 13) + ":00";
      if (weather.has(key)) { Object.assign(row, weather.get(key)); filled += 1; }
    }
    return filled > 0;
  } catch (error) {
    return false; // сервер попробует сам или возьмёт типичные значения
  }
}

async function runForecast(reveal = false) {
  if (state.busy) return;
  if (!state.rows.length) { setStatus("Сначала загрузите или введите данные за 24 часа.", true); return; }
  state.busy = true;
  $("#run").disabled = true;
  setStatus("Считаю прогноз…");
  try {
    const weatherFilled = await fillWeatherInBrowser();
    state.result = await api("/api/forecast", { method: "POST", headers: { "Content-Type": "application/json" },
                                               body: JSON.stringify({ rows: state.rows }) });
    if (weatherFilled) {
      state.result.warnings = ["Погода за эти часы подставлена автоматически (Open-Meteo, Астана).", ...(state.result.warnings || [])];
    }
    if (Array.isArray(state.result.rows)) { state.rows = state.result.rows; renderRows(); }
    renderHero();
    renderForecastChart();
    setStatus(`Готово: прогноз от ${stampText(new Date(state.result.last.time))}.${reveal ? " Результат - вверху страницы." : ""}`);
    if (reveal) window.scrollTo({ top: 0, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    state.busy = false;
    $("#run").disabled = false;
  }
}

// ---------------------------------------------------------------- данные
function renderRows() {
  const table = $("#rows-table");
  table.replaceChildren(el("tr", {}, FIELDS.map(([, label]) => el("th", { text: label }))));
  state.rows.forEach((row, index) => {
    const tr = el("tr", {}, el("td", { text: stampText(new Date(row.time)) }));
    for (const [field, label] of FIELDS.slice(1)) {
      const input = el("input", { type: "text", inputmode: "decimal", value: row[field] ?? "", placeholder: "-",
                                  "aria-label": `${label}, ${stampText(new Date(row.time))}` });
      input.addEventListener("change", () => {
        const text = input.value.trim().replace(",", ".");
        state.rows[index][field] = text === "" ? null : (Number.isNaN(Number(text)) ? text : Number(text));
        state.source = "user";
        state.sourceNote = "Данные изменены вручную.";
      });
      tr.append(el("td", {}, input));
    }
    table.append(tr);
  });
}

async function loadLive() {
  setStatus("Загружаю свежие данные по Астане…");
  $("#refresh").disabled = true;
  try {
    let live;
    try {
      live = await clientLive();
    } catch (error) {
      live = await api("/api/live"); // запасной путь через сервер
    }
    state.rows = live.rows;
    state.source = "auto";
    state.sourceNote = live.note;
    renderRows();
    await runForecast();
  } catch (error) {
    setStatus(error.message, true);
    $("#now-level").textContent = "Нет данных";
    $("#cards").replaceChildren();
  } finally {
    $("#refresh").disabled = false;
  }
}

async function loadFile(file) {
  if (!file) return;
  setStatus("Читаю файл…");
  try {
    const form = new FormData();
    form.append("file", file);
    const parsed = await api("/api/parse", { method: "POST", body: form });
    state.rows = parsed.rows;
    state.source = "user";
    state.sourceNote = `Источник: ваш файл «${file.name}».`;
    $("#file-name").textContent = `· загружен ${file.name}, строк: ${parsed.rows.length}`;
    renderRows();
    $("#rows-details").open = true;
    await runForecast(true);
  } catch (error) {
    setStatus(error.message, true);
  }
}

function applyManual() {
  const parts = $("#manual-values").value.replace(/,(\d)/g, ".$1").split(/[\s;]+/).filter(Boolean);
  const values = parts.map((part) => (["-", "?", "нет"].includes(part) ? null : Number(part)));
  if (!parts.length) { setStatus("Введите значения PM2.5.", true); return false; }
  if (values.some((v) => v !== null && Number.isNaN(v))) { setStatus("В ряду PM2.5 есть нечисловые значения. Для пропуска используйте «-».", true); return false; }
  const endText = $("#manual-end").value;
  if (!endText) { setStatus("Укажите час последнего измерения.", true); return false; }
  const end = new Date(endText);
  end.setMinutes(0, 0, 0);
  const last24 = values.slice(-24);
  while (last24.length < 24) last24.unshift(null);
  state.rows = last24.map((value, i) => {
    const d = new Date(end.getTime() - (23 - i) * 3600e3);
    return { time: `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:00`,
             pm25: value, temp: null, pres: null, dewp: null, rain: null, wspm: null, wdir: null };
  });
  state.source = "user";
  state.sourceNote = "Источник: значения PM2.5, введённые вручную.";
  renderRows();
  $("#rows-details").open = true;
  setStatus(values.length === 24 ? "Таблица заполнена." : `Введено ${values.length} значений - ${values.length > 24 ? "взяты последние 24" : "ранние часы оставлены пустыми"}.`);
  return true;
}

$("#modes").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-mode]");
  if (!button) return;
  for (const tab of $("#modes").children) tab.setAttribute("aria-selected", String(tab === button));
  for (const pane of document.querySelectorAll(".mode")) pane.hidden = pane.dataset.pane !== button.dataset.mode;
});
$("#refresh").addEventListener("click", loadLive);
$("#run").addEventListener("click", () => runForecast(true));
$("#manual-apply").addEventListener("click", () => { if (applyManual()) runForecast(true); });
$("#file").addEventListener("change", (event) => loadFile(event.target.files[0]));
const drop = $("#drop");
for (const name of ["dragenter", "dragover"]) drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.add("over"); });
for (const name of ["dragleave", "drop"]) drop.addEventListener(name, (event) => { event.preventDefault(); drop.classList.remove("over"); });
drop.addEventListener("drop", (event) => loadFile(event.dataTransfer.files[0]));
{
  const now = new Date();
  $("#manual-end").value = `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${pad(now.getDate())}T${pad(now.getHours())}:00`;
}

// ---------------------------------------------------------------- точность
function renderTrust() {
  const quality = state.meta && state.meta.quality;
  if (!quality || !quality.table) return;
  $("#trust-sub").textContent = quality.subtitle || "";
  const names = ["baseline", "lstm", "transformer"];
  const labels = { baseline: "Как сейчас", lstm: "LSTM", transformer: "Transformer" };
  const table = el("table");
  table.append(el("tr", {}, [el("th", { text: "Ошибка RMSE, мкг/м³" }), ...names.map((n) => el("th", { text: labels[n] }))]));
  for (const row of quality.table) {
    const best = names.reduce((a, b) => row[a].RMSE <= row[b].RMSE ? a : b);
    table.append(el("tr", {}, [el("td", { text: `Через ${row.horizon_hours} ч` }),
      ...names.map((n) => el("td", { class: n === best ? "best" : "", text: number(row[n].RMSE, 1) }))]));
  }
  $("#trust-table").replaceChildren(el("div", { class: "table-scroll" }, table));
  $("#trust-notes").replaceChildren(...(quality.notes || []).map((text) => el("li", { text })));

  const tabs = $("#trust-horizon");
  tabs.replaceChildren(...Object.keys(quality.sample).map((h) => {
    const button = el("button", { type: "button", role: "tab", "aria-selected": String(h === state.trustHorizon), text: `${h} ч` });
    button.addEventListener("click", () => { state.trustHorizon = h; renderTrust(); });
    return button;
  }));
  const sample = quality.sample[state.trustHorizon];
  if (!sample) return;
  const times = sample.time.map((t) => new Date(t).getTime());
  const series = ["actual", "lstm", "transformer"].map((key) => ({
    key, area: key === "actual", points: times.map((t, i) => ({ t, v: sample[key][i] })) }));
  $("#trust-chart-title").textContent = `Прогноз на ${state.trustHorizon} ч против факта, пример из тестового периода (${dayText(new Date(times[0]))} - ${dayText(new Date(times[times.length - 1]))} ${new Date(times[0]).getFullYear()})`;
  drawChart($("#trust-chart"), $("#trust-tooltip"), series, { rightPad: 12 });
}

let resizeTimer = 0;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  $("#tooltip").hidden = true;
  $("#trust-tooltip").hidden = true;
  resizeTimer = setTimeout(() => { renderForecastChart(); renderTrust(); }, 150);
});

(async function start() {
  try {
    state.meta = await api("/api/meta");
    if (state.meta.quality && state.meta.quality.sample && !state.meta.quality.sample[state.trustHorizon]) {
      state.trustHorizon = Object.keys(state.meta.quality.sample)[0];
    }
    renderTrust();
  } catch (error) { /* блок точности останется пустым */ }
  loadLive();
})();
