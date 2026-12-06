"""Varianza model-free, strike del variance swap e indice di volatilità sintetico (stile VSTOXX/VIX)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import black
from ..surface import tenor_to_years

DEFINITION = """**Varianza model-free** (Carr–Madan; Demeterfi et al. 1999): la varianza attesa risk-neutral fino a T
si replica con un portafoglio statico di opzioni OTM pesate 1/K²:
K_var = (2/(T·DF)) ∫ OTM(K)/K² dK  (put sotto F, call sopra F).
- **Strike del variance swap**: σ_var = √K_var. È > vol ATM quando lo skew/la curvatura sono significativi
  (convessità della varianza): la differenza misura quanto valgono le ali.
- **Metodo discreto (CBOE)**: stessa formula sugli strike quotati con ΔK_i e correzione −(1/T)(F/K₀−1)²;
  troncato agli strike disponibili, quindi sottostima se le ali quotate sono corte.
- **Indice sintetico a 30 giorni**: interpolazione lineare in varianza totale tra le due scadenze che
  racchiudono 30 giorni (come VSTOXX/VIX), espresso in punti di volatilità annua."""


def var_strike_surface(vs, T: float, n: int = 2001, k_lo: float = -3.0, k_hi: float = 1.5) -> float:
    F = float(vs.curve.forward(T))
    DF = float(vs.curve.df(T))
    k = np.linspace(k_lo, k_hi, n)
    K = F * np.exp(k)
    iv = vs.vol_k(k, np.full_like(k, T))
    otm = np.where(K < F, black.price(F, K, T, iv, DF, "P"), black.price(F, K, T, iv, DF, "C"))
    integ = np.trapezoid(otm / K ** 2, K)
    return 2.0 / (T * DF) * integ


def var_strike_discrete(points: pd.DataFrame, expiry) -> dict | None:
    g = points[(points["expiry"] == expiry) & (points["settle"] > 0)]
    if g.empty:
        return None
    F, DF, T = float(g["F"].iloc[0]), float(g["DF"].iloc[0]), float(g["T"].iloc[0])
    Ks = np.sort(g["strike"].unique())
    below = Ks[Ks <= F]
    if len(below) == 0 or len(Ks) < 3:
        return None
    K0 = below.max()
    qs = []
    for K in Ks:
        side = "P" if K < K0 else ("C" if K > K0 else None)
        r = g[g["strike"] == K]
        if side is None:
            p = r[r["cp"] == "P"]["settle"].mean()
            c = r[r["cp"] == "C"]["settle"].mean()
            qs.append(np.nanmean([p, c]))
        else:
            v = r[r["cp"] == side]["settle"]
            qs.append(v.iloc[0] if len(v) else np.nan)
    qs = np.array(qs)
    dK = np.gradient(Ks)
    ok = np.isfinite(qs)
    var = 2.0 / T * np.sum(dK[ok] / Ks[ok] ** 2 * qs[ok]) / DF - (F / K0 - 1) ** 2 / T
    return {"T": T, "var": var, "vol": np.sqrt(max(var, 0)), "K_min": Ks.min(), "K_max": Ks.max(), "F": F}


def term_structure(vs, tenors=None) -> pd.DataFrame:
    tenors = tenors or ["1M", "2M", "3M", "6M", "9M", "1Y", "2Y", "3Y", "5Y"]
    rows = []
    for t in tenors:
        T = tenor_to_years(t)
        kv = var_strike_surface(vs, T)
        atm = float(vs.vol_k(0.0, T))
        rows.append({"tenor": t, "T": T, "vol var swap %": np.sqrt(kv) * 100, "vol ATM %": atm * 100,
                     "convessità (pti)": (np.sqrt(kv) - atm) * 100})
    return pd.DataFrame(rows)


def by_expiry(vs) -> pd.DataFrame:
    rows = []
    for e, T in zip(vs.expiries, vs.Ts):
        kv = var_strike_surface(vs, T)
        d = var_strike_discrete(vs.points, e)
        rows.append({"expiry": e, "T": T, "vol var swap superficie %": np.sqrt(kv) * 100,
                     "vol var swap discreto %": d["vol"] * 100 if d else np.nan,
                     "effetto ali (pti)": (np.sqrt(kv) - d["vol"]) * 100 if d else np.nan,
                     "vol ATM %": float(vs.vol_k(0.0, T)) * 100,
                     "strike min/max quotati": f"{d['K_min']:.0f}/{d['K_max']:.0f}" if d else ""})
    return pd.DataFrame(rows)


def vol_index(vs, days: int = 30) -> dict:
    T = days / 365.0
    Ts = vs.Ts
    if T <= Ts[0]:
        i0, i1 = 0, 1
    else:
        i1 = int(np.searchsorted(Ts, T))
        i1 = min(max(i1, 1), len(Ts) - 1)
        i0 = i1 - 1
    T0, T1 = Ts[i0], Ts[i1]
    v0, v1 = var_strike_surface(vs, T0), var_strike_surface(vs, T1)
    w = (v0 * T0 * (T1 - T) + v1 * T1 * (T - T0)) / (T1 - T0)
    w = max(w, v0 * T0 * T / T0 if T < T0 else w)
    return {"giorni": days, "indice": np.sqrt(max(w, 0) / T) * 100, "scadenza 1": vs.expiries[i0],
            "scadenza 2": vs.expiries[i1], "vol var 1 %": np.sqrt(v0) * 100, "vol var 2 %": np.sqrt(v1) * 100}


def explain(ts: pd.DataFrame, idx: dict, be: pd.DataFrame, index_code: str = "") -> str:
    lines = [f"Indice di volatilità sintetico {index_code + ' ' if index_code else ''}a {idx['giorni']} giorni: **{idx['indice']:.2f}** "
             f"(interpolato tra {idx['scadenza 1']} e {idx['scadenza 2']})."]
    c = ts["convessità (pti)"]
    lines.append(f"Lo strike del variance swap supera la vol ATM di {c.min():.1f}–{c.max():.1f} punti: è il valore "
                 "delle ali (skew e curvatura) che un variance swap paga e un'opzione ATM no.")
    tr = ts["vol var swap %"]
    lines.append(f"Term structure del var swap: da {tr.iloc[0]:.1f}% ({ts['tenor'].iloc[0]}) a {tr.iloc[-1]:.1f}% "
                 f"({ts['tenor'].iloc[-1]}), {'in contango (crescente)' if tr.iloc[-1] > tr.iloc[0] else 'invertita (backwardation): tensione sul breve'}.")
    eff = be["effetto ali (pti)"].dropna()
    if len(eff):
        lines.append(f"Calcolato solo sugli strike quotati (metodo CBOE) il var swap differisce da quello sulla superficie di "
                     f"{eff.min():+.1f}…{eff.max():+.1f} punti (mediana {eff.median():+.1f}): una differenza positiva è il valore "
                     "delle ali estrapolate oltre gli strike quotati, quindi **dipende dalla politica di estrapolazione**; "
                     "una differenza negativa indica che i settlement discreti includono ali più care di quelle del modello "
                     "(o rumore sui prezzi vicini al tick).")
    return "\n\n".join(lines)
