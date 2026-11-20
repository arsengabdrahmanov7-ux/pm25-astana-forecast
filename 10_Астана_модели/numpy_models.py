"""Прямой проход LSTM и Transformer на NumPy.

Модели обучаются в Keras (train_astana.py), а веса сохраняются в .npz.
Этот модуль считает прогноз по сохранённым весам без TensorFlow, поэтому
сайт запускается быстро и не требует тяжёлых библиотек.
"""
from __future__ import annotations

import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def _erf(x):
    # Приближение Абрамовица-Стиган 7.1.26, погрешность меньше 1.5e-7.
    sign = np.sign(x)
    x = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * np.exp(-x * x))


def _gelu(x):
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def _layer_norm(x, gamma, beta, eps=1e-6):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def lstm_forward(w: dict, x: np.ndarray) -> np.ndarray:
    """x: (примеры, 24, признаки) -> (примеры, 3). Порядок вентилей Keras: i, f, c, o."""
    x = np.asarray(x, dtype=np.float64)
    units = w["recurrent"].shape[0]
    h = np.zeros((x.shape[0], units))
    c = np.zeros_like(h)
    for t in range(x.shape[1]):
        z = x[:, t, :] @ w["kernel"] + h @ w["recurrent"] + w["bias"]
        i = _sigmoid(z[:, :units])
        f = _sigmoid(z[:, units:2 * units])
        g = np.tanh(z[:, 2 * units:3 * units])
        o = _sigmoid(z[:, 3 * units:])
        c = f * c + i * g
        h = o * np.tanh(c)
    return h @ w["out_w"] + w["out_b"]


def transformer_forward(w: dict, x: np.ndarray) -> np.ndarray:
    """x: (примеры, 24, признаки) -> (примеры, 3). Один блок Encoder."""
    x = np.asarray(x, dtype=np.float64)
    h = x @ w["in_w"] + w["in_b"] + w["position"][None]
    key_dim = w["q_w"].shape[-1]
    q = (np.einsum("btd,dhk->bthk", h, w["q_w"]) + w["q_b"]) / np.sqrt(key_dim)
    k = np.einsum("btd,dhk->bthk", h, w["k_w"]) + w["k_b"]
    v = np.einsum("btd,dhk->bthk", h, w["v_w"]) + w["v_b"]
    scores = np.einsum("bshk,bthk->bhts", k, q)
    scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
    attention = scores / scores.sum(axis=-1, keepdims=True)
    context = np.einsum("bhts,bshk->bthk", attention, v)
    h = _layer_norm(h + np.einsum("bthk,hkd->btd", context, w["o_w"]) + w["o_b"], w["ln1_g"], w["ln1_b"])
    ff = _gelu(h @ w["ff1_w"] + w["ff1_b"]) @ w["ff2_w"] + w["ff2_b"]
    h = _layer_norm(h + ff, w["ln2_g"], w["ln2_b"])
    return h.mean(axis=1) @ w["out_w"] + w["out_b"]


FORWARD = {"lstm": lstm_forward, "transformer": transformer_forward}
