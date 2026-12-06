"""Densità risk-neutral (Breeden-Litzenberger), momenti e probabilità implicite."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr

from .. import black
from ..models.svi import durrleman_g

DEFINITION = """**Densità risk-neutral** (Breeden–Litzenberger 1978): q(K) = (1/DF)·∂²C/∂K² è la distribuzione del
sottostante a scadenza implicita nei prezzi delle opzioni (misura neutrale al rischio, non probabilità "reali").
Dalla superficie in varianza totale w(k) la densità si ottiene in forma chiusa (Gatheral):
q(K) = g(k) / (K·√(2πw)) · exp(−d₂²/2), con d₂ = −k/√w − √w/2 e g(k) la funzione di Durrleman
(densità ≥ 0 ⇔ g ≥ 0).
- **Momenti impliciti** del log-rendimento ln(S_T/F): volatilità, *skewness* (asimmetria: negativa = coda
  sinistra più pesante) e *kurtosis* in eccesso (code più spesse della normale).
- **Probabilità implicita** P(S_T > L) = −(1/DF)·∂C/∂K|_L, che include lo skew; N(d₂) è la stessa
  probabilità calcolata **ignorando** lo smile (vol piatta allo strike L): la differenza misura l'effetto dello skew.
- La "densità grezza" usa le differenze seconde discrete dei settlement sugli strike quotati: è rumorosa ma
  mostra cosa fa lo smoothing."""


def rnd(vs, T: float, n: int = 801, k_lo: float = -1.6, k_hi: float = 0.9) -> pd.DataFrame:
    k = np.linspace(k_lo, k_hi, n)
    h = 1e-3
    TT = np.full_like(k, T)
    w = vs.total_var(k, TT)
    wp = vs.total_var(k + h, TT)
    wm = vs.total_var(k - h, TT)
    w1, w2 = (wp - wm) / (2 * h), (wp - 2 * w + wm) / (h * h)
    g = durrleman_g(w, w1, w2, k)
    F = float(vs.curve.forward(T))
    K = F * np.exp(k)
    sw = np.sqrt(w)
    d2 = -k / sw - sw / 2
    q = g / (K * np.sqrt(2 * np.pi * w)) * np.exp(-0.5 * d2 * d2)
    # probabilità P(S>K) = N(d2) - n(d2) * d(sqrt w)/dk  (derivata della call digitale con lo smile)
    dsw = w1 / (2 * sw)
    prob_above = ndtr(d2) - np.exp(-0.5 * d2 * d2) / np.sqrt(2 * np.pi) * dsw
    return pd.DataFrame({"k": k, "K": K, "moneyness": K / F, "density": q, "g": g,
                         "prob_above": prob_above, "prob_above_flat": ndtr(d2), "vol": np.sqrt(w / T)})


def moments(df: pd.DataFrame, F: float) -> dict:
    K, q = df["K"].to_numpy(), np.maximum(df["density"].to_numpy(), 0)
    mass = np.trapezoid(q, K)
    qn = q / mass if mass > 0 else q
    x = np.log(K / F)
    m1 = np.trapezoid(qn * x, K)
    var = np.trapezoid(qn * (x - m1) ** 2, K)
    sk = np.trapezoid(qn * (x - m1) ** 3, K) / var ** 1.5
    ku = np.trapezoid(qn * (x - m1) ** 4, K) / var ** 2 - 3
    mean_S = np.trapezoid(qn * K, K)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (qn[1:] + qn[:-1]) * np.diff(K))])
    quant = {f"q{int(p * 100):02d}": float(np.interp(p, cdf, K)) for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)}
    return {"massa": float(mass), "media S_T": float(mean_S), "F": F, "vol log-rend": float(np.sqrt(var)),
            "skewness": float(sk), "kurtosis eccesso": float(ku), "neg_density_points": int((df["density"] < 0).sum()),
            **quant}


def prob_level(vs, T: float, level: float) -> dict:
    F = float(vs.curve.forward(T))
    k = np.log(level / F)
    h = 1e-3
    w = float(vs.total_var(k, T))
    w1 = float((vs.total_var(k + h, T) - vs.total_var(k - h, T)) / (2 * h))
    sw = np.sqrt(w)
    d2 = -k / sw - sw / 2
    p_above = float(ndtr(d2) - np.exp(-0.5 * d2 * d2) / np.sqrt(2 * np.pi) * w1 / (2 * sw))
    return {"livello": level, "moneyness": level / F, "P(S_T > L)": p_above, "P(S_T < L)": 1 - p_above,
            "N(d2) senza smile": float(ndtr(d2)), "effetto skew": p_above - float(ndtr(d2))}


def raw_density(points: pd.DataFrame, expiry) -> pd.DataFrame:
    g = points[(points["expiry"] == expiry) & points["iv"].notna()]
    calls = {}
    for _, r in g.iterrows():
        c = r["settle"] if r["cp"] == "C" else r["settle"] + r["DF"] * (r["F"] - r["strike"])
        calls.setdefault(r["strike"], []).append(c)
    if len(calls) < 3:
        return pd.DataFrame()
    K = np.array(sorted(calls))
    C = np.array([np.mean(calls[x]) for x in K])
    DF = float(g["DF"].iloc[0])
    s = np.diff(C) / np.diff(K)
    q = np.diff(s) / (0.5 * (K[2:] - K[:-2])) / DF
    return pd.DataFrame({"K": K[1:-1], "density": q})


def explain(mom: dict, T: float, label: str, prob: dict | None = None) -> str:
    lines = [f"Scadenza **{label}** (T={T:.2f} anni): la densità implicita integra a {mom['massa']:.3f} "
             f"(atteso 1) e ha media {mom['media S_T']:.0f} contro forward {mom['F']:.0f} "
             f"({'coerente' if abs(mom['media S_T'] / mom['F'] - 1) < 0.01 else 'scostamento: ali troncate o arbitraggio'})."]
    lines.append(f"Volatilità del log-rendimento {mom['vol log-rend']:.1%} sul periodo; skewness {mom['skewness']:.2f} "
                 f"({'coda sinistra più pesante: il mercato prezza ribassi ampi più probabili dei rialzi' if mom['skewness'] < -0.1 else 'distribuzione quasi simmetrica'}); "
                 f"kurtosis in eccesso {mom['kurtosis eccesso']:.2f} ({'code spesse' if mom['kurtosis eccesso'] > 0.5 else 'code vicine alla normale'}).")
    lines.append(f"Intervallo centrale 90% dell'indice a scadenza: {mom['q05']:.0f} – {mom['q95']:.0f}; mediana {mom['q50']:.0f}.")
    if mom["neg_density_points"]:
        lines.append(f"⚠️ {mom['neg_density_points']} punti con densità negativa: arbitraggio butterfly nella superficie.")
    if prob:
        lines.append(f"P(indice > {prob['livello']:.0f}) = **{prob['P(S_T > L)']:.1%}** (con smile) contro "
                     f"{prob['N(d2) senza smile']:.1%} con vol piatta: lo skew sposta la probabilità di "
                     f"{prob['effetto skew'] * 100:+.1f} punti percentuali. Per barriere/autocall questa è la "
                     "probabilità rilevante (misura risk-neutral).")
    return "\n\n".join(lines)
