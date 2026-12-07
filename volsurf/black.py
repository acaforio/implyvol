"""Black-76 vettoriale (opzioni europee su forward) con greche e volatilità implicita.

Convenzioni: F forward, K strike, T anni, DF fattore di sconto al pagamento,
sigma vol annua. Prezzi nelle stesse unità del forward (punti indice).
Greche "di spot" per un indice sono ottenute tramite F = S/DF_div; qui
esponiamo le greche rispetto al forward (prassi sui listed).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

SQRT2PI = np.sqrt(2.0 * np.pi)


def _npdf(x):
    return np.exp(-0.5 * x * x) / SQRT2PI


def _d1d2(F, K, T, sigma):
    F, K, T, sigma = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma)))
    sT = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sT * sT) / sT
    return d1, d1 - sT, sT


def price(F, K, T, sigma, DF=1.0, cp="C"):
    """Prezzo Black-76. cp: 'C'/'P' oppure array di +1 (call) / -1 (put)."""
    w = _cp_sign(cp)
    F, K, T, sigma, DF, w = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma, DF, w)))
    d1, d2, sT = _d1d2(F, K, T, sigma)
    p = DF * w * (F * ndtr(w * d1) - K * ndtr(w * d2))
    intrinsic = DF * np.maximum(w * (F - K), 0.0)
    return np.where(sT > 0, p, intrinsic).astype(float)


def _cp_sign(cp):
    if isinstance(cp, str):
        return 1.0 if cp.upper().startswith("C") else -1.0
    arr = np.asarray(cp)
    if arr.dtype.kind in "US O":
        return np.where(np.char.upper(arr.astype(str)) == "C", 1.0, -1.0)
    return arr.astype(float)


def greeks(F, K, T, sigma, DF=1.0, cp="C") -> dict:
    """Delta (rispetto a F, non scontata e scontata), gamma, vega (per 1 punto di vol = 0.01),
    theta (per giorno, approssimata a F costante), vanna, volga, probabilità N(d2)."""
    w = _cp_sign(cp)
    F, K, T, sigma, DF, w = np.broadcast_arrays(*map(np.asarray, (F, K, T, sigma, DF, w)))
    d1, d2, sT = _d1d2(F, K, T, sigma)
    pdf = _npdf(d1)
    delta_fwd = w * ndtr(w * d1)
    gamma = DF * pdf / (F * sT)
    vega = DF * F * pdf * np.sqrt(T)
    theta = -DF * F * pdf * sigma / (2 * np.sqrt(T))
    vanna = -DF * pdf * d2 / sigma
    volga = vega * d1 * d2 / sigma
    return {
        "delta": delta_fwd,                 # dV/dF / DF  (delta "forward", prassi listed)
        "delta_disc": DF * delta_fwd,       # dV/dF
        "gamma": gamma,                     # d2V/dF2
        "vega": vega / 100.0,               # per 1 punto di vol
        "theta": theta / 365.0,             # per giorno di calendario
        "vanna": vanna / 100.0,
        "volga": volga / 1e4,
        "prob_itm": ndtr(w * d2),           # prob. risk-neutral di finire ITM (N(d2) per call)
    }


def vega_raw(F, K, T, sigma, DF=1.0):
    d1, _, _ = _d1d2(F, K, T, sigma)
    return DF * F * _npdf(d1) * np.sqrt(T)


def implied_vol(prices, F, K, T, DF=1.0, cp="C", lo=1e-4, hi=5.0, tol=1e-10, max_iter=50):
    """Volatilità implicita Black-76 vettoriale.

    Strategia: Newton-Raphson su tutti i punti con un buon punto di partenza
    (approssimazione di Brenner-Subrahmanyam/Corrado-Miller); i punti che non
    convergono o escono dai limiti vengono risolti con Brent (robusto).
    Restituisce NaN se il prezzo è fuori dai limiti di non arbitraggio.
    """
    w = _cp_sign(cp)
    prices, F, K, T, DF, w = np.broadcast_arrays(*map(lambda x: np.asarray(x, float),
                                                       (prices, F, K, T, DF, w)))
    shape = prices.shape
    prices, F, K, T, DF, w = (a.ravel().copy() for a in (prices, F, K, T, DF, w))
    n = prices.size
    out = np.full(n, np.nan)

    intrinsic = DF * np.maximum(w * (F - K), 0.0)
    upper = np.where(w > 0, DF * F, DF * K)
    ok = (prices > intrinsic + 1e-12) & (prices < upper) & (T > 0) & (F > 0) & (K > 0)
    if not ok.any():
        return out.reshape(shape)

    idx = np.where(ok)[0]
    p, f, k, t, df, ww = prices[idx], F[idx], K[idx], T[idx], DF[idx], w[idx]
    # stima iniziale (Corrado-Miller sul prezzo della call equivalente via parità)
    c = np.where(ww > 0, p, p + df * (f - k)) / df
    x = c - (f - k) / 2
    disc = np.maximum(x * x - (f - k) ** 2 / np.pi, 0.0)
    s0 = np.sqrt(2 * np.pi / t) / (f + k) * (x + np.sqrt(disc))
    s0 = np.where(np.isfinite(s0) & (s0 > 0.01) & (s0 < 3), s0, 0.25)

    s = s0.copy()
    conv = np.zeros(idx.size, bool)
    for _ in range(max_iter):
        diff = price(f, k, t, s, df, ww) - p
        v = vega_raw(f, k, t, s, df)
        conv = np.abs(diff) < tol * np.maximum(1.0, p)
        if conv.all():
            break
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):  # i rami v≈0 sono scartati
            step = np.where(v > 1e-12, diff / v, 0.0)
        s_new = s - np.clip(step, -0.5, 0.5)
        s = np.where(conv, s, np.clip(s_new, lo, hi))
    good = conv & (s > lo * 1.01) & (s < hi * 0.99)
    out[idx[good]] = s[good]

    for j in np.where(~good)[0]:
        g = lambda sig: float(price(f[j], k[j], t[j], sig, df[j], ww[j])) - p[j]
        try:
            if g(lo) * g(hi) < 0:
                out[idx[j]] = brentq(g, lo, hi, xtol=1e-12, maxiter=200)
        except (ValueError, RuntimeError):
            pass
    return out.reshape(shape)


__all__ = ["price", "greeks", "implied_vol", "vega_raw"]
