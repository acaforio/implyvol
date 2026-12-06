"""Volatilità locale di Dupire, varianza forward e smile forward-start (approssimato)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models.svi import durrleman_g
from ..surface import tenor_to_years

DEFINITION = """**Volatilità locale** (Dupire 1994) in varianza totale (Gatheral):
σ_loc²(k,T) = (∂w/∂T) / g(k,T), con g(k,T) = (1 − k·w′/(2w))² − (w′²/4)(1/w + 1/4) + w″/2.
È l'unica funzione σ(S,t) di un modello a diffusione che riprezza **tutte** le opzioni europee della superficie:
è l'input dei pricer Monte Carlo/PDE per i prodotti strutturati. È definita solo se la superficie è priva di
arbitraggio (∂w/∂T ≥ 0 e g > 0): dove non lo è il valore è segnalato come non definito.
- **Varianza forward** tra T₁ e T₂ a moneyness fissa: σ_fwd² = (w(k,T₂) − w(k,T₁))/(T₂ − T₁); in k=0 è la vol
  ATM "forward" implicita nella term structure.
- **Smile forward-start (approssimato)**: la stessa formula per ogni k. È un'approssimazione: il vero smile
  forward-start dipende dalla dinamica del modello (vol locale lo appiattisce, vol stocastica lo preserva)."""


def local_vol_at(vs, k, T, hT=1e-3, hk=1e-3) -> np.ndarray:
    """Vol locale di Dupire (forma di Gatheral in varianza totale) su array k, T in broadcast; NaN dove la densità
    o la varianza forward non sono positive."""
    k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
    w = vs.total_var(k, T)
    Tm = np.maximum(T - hT, 1e-4)
    wT = (vs.total_var(k, T + hT) - vs.total_var(k, Tm)) / (T + hT - Tm)
    wp, wm = vs.total_var(k + hk, T), vs.total_var(k - hk, T)
    g = durrleman_g(w, (wp - wm) / (2 * hk), (wp - 2 * w + wm) / hk ** 2, k)
    ok = (wT > 0) & (g > 1e-8)
    return np.where(ok, np.sqrt(np.abs(wT) / np.where(ok, g, 1.0)), np.nan)


def local_vol_grid(vs, tenors=None, mny=None, hT=1e-3, hk=1e-3) -> dict:
    tenors = tenors or ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y"]
    mny = np.asarray(mny if mny is not None else [0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3], float)
    k = np.log(mny)
    lv, iv, bad = [], [], []
    for t in tenors:
        T = tenor_to_years(t)
        TT = np.full_like(k, T)
        w = vs.total_var(k, TT)
        wT = (vs.total_var(k, TT + hT) - vs.total_var(k, np.maximum(TT - hT, 1e-4))) / (T + hT - max(T - hT, 1e-4))
        wp, wm = vs.total_var(k + hk, TT), vs.total_var(k - hk, TT)
        w1, w2 = (wp - wm) / (2 * hk), (wp - 2 * w + wm) / hk ** 2
        g = durrleman_g(w, w1, w2, k)
        ok = (wT > 0) & (g > 1e-8)
        lv.append(np.where(ok, np.sqrt(np.where(ok, wT / np.where(ok, g, 1), np.nan)), np.nan))
        iv.append(np.sqrt(w / T))
        bad.append(~ok)
    cols = [f"{m:.0%}" for m in mny]
    return {"local": pd.DataFrame(lv, index=tenors, columns=cols) * 100,
            "implied": pd.DataFrame(iv, index=tenors, columns=cols) * 100,
            "undefined": pd.DataFrame(bad, index=tenors, columns=cols)}


def forward_vol(vs, pillars=None, mny=None) -> dict:
    pillars = pillars or ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y"]
    mny = np.asarray(mny if mny is not None else [0.8, 0.9, 1.0, 1.1, 1.2], float)
    k = np.log(mny)
    rows, smiles = [], {}
    for a, b in zip(pillars[:-1], pillars[1:]):
        T1, T2 = tenor_to_years(a), tenor_to_years(b)
        w1 = vs.total_var(k, np.full_like(k, T1))
        w2 = vs.total_var(k, np.full_like(k, T2))
        fv = (w2 - w1) / (T2 - T1)
        smiles[f"{a}→{b}"] = np.where(fv > 0, np.sqrt(np.maximum(fv, 0)), np.nan) * 100
        atm1, atm2 = float(vs.vol_k(0.0, T1)), float(vs.vol_k(0.0, T2))
        fva = (atm2 ** 2 * T2 - atm1 ** 2 * T1) / (T2 - T1)
        rows.append({"periodo": f"{a}→{b}", "vol ATM T1 %": atm1 * 100, "vol ATM T2 %": atm2 * 100,
                     "vol forward ATM %": np.sqrt(fva) * 100 if fva > 0 else np.nan})
    sm = pd.DataFrame(smiles, index=[f"{m:.0%}" for m in mny]).T
    return {"atm": pd.DataFrame(rows), "smiles": sm}


def explain(lvg: dict, fv: dict) -> str:
    und = int(lvg["undefined"].to_numpy().sum())
    lines = []
    L, I = lvg["local"], lvg["implied"]
    if "90%" in L.columns and "110%" in L.columns:
        sk_l = (L["90%"] - L["110%"]).mean()
        sk_i = (I["90%"] - I["110%"]).mean()
        lines.append(f"Lo skew della vol locale (90%−110%, media sui tenor) è {sk_l:.1f} punti contro {sk_i:.1f} della "
                     "vol implicita: la regola empirica è ~2×, perché la vol implicita è una media della vol locale "
                     "lungo il percorso.")
    if und:
        lines.append(f"⚠️ {und} celle con vol locale **non definita** (∂w/∂T ≤ 0 o g ≤ 0): la superficie ha arbitraggi "
                     "in quei punti, un pricer a vol locale non sarebbe calibrabile lì. Usare SVI senza arbitraggio (svi_af) o SSVI/eSSVI.")
    else:
        lines.append("Vol locale definita su tutta la griglia: la superficie può alimentare un pricer a vol locale.")
    a = fv["atm"].dropna()
    if len(a):
        hi = a.loc[a["vol forward ATM %"].idxmax()]
        lo = a.loc[a["vol forward ATM %"].idxmin()]
        lines.append(f"Vol forward ATM tra {lo['vol forward ATM %']:.1f}% ({lo['periodo']}) e {hi['vol forward ATM %']:.1f}% "
                     f"({hi['periodo']}): è la vol che la curva 'promette' per ciascun periodo futuro, rilevante per "
                     "cliquet, forward-start e coupon di autocallable.")
    if fv["atm"]["vol forward ATM %"].isna().any():
        lines.append("⚠️ Alcune varianze forward sono negative: arbitraggio calendar tra quei tenor.")
    return "\n\n".join(lines)
