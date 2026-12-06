"""Controlli di non-arbitraggio statico sulla superficie e sui dati di mercato.

1. Butterfly (densità risk-neutral >= 0):
     g(k) = (1 - k w'/(2w))^2 - (w')^2/4 (1/w + 1/4) + w''/2 >= 0   (Durrleman)
   equivalente a d2C/dK2 >= 0. Misura in prezzo: valore del butterfly
   C(K-h) - 2C(K) + C(K+h) con h = intervallo di strike (deve essere >= 0).
2. Calendar: a moneyness forward fissata k, w(k, T) non decrescente in T
   (varianza forward non negativa).
3. Vertical spread: -DF <= dC/dK <= 0.
4. Ali (Lee 2004): pendenza |dw/dk| <= 2 per |k| grande.
Ogni controllo viene eseguito sul modello e sui dati grezzi (settlement), per
distinguere violazioni "dei dati" da quelle introdotte dal metodo.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import black
from .models.svi import durrleman_g

K_GRID = np.linspace(-1.2, 0.7, 191)


@dataclass
class ArbitrageReport:
    butterfly: pd.DataFrame
    calendar: pd.DataFrame
    vertical: pd.DataFrame
    wings: pd.DataFrame
    market_butterfly: pd.DataFrame
    market_calendar: pd.DataFrame
    summary: dict = field(default_factory=dict)


def _derivs(vs, k, T, h=1e-3):
    w0 = vs.total_var(k, np.full_like(k, T))
    wp = vs.total_var(k + h, np.full_like(k, T))
    wm = vs.total_var(k - h, np.full_like(k, T))
    return w0, (wp - wm) / (2 * h), (wp - 2 * w0 + wm) / (h * h)


def check_surface(vs, k_grid=None, strike_step: float = 50.0, tol_g: float = -1e-4,
                  tol_w: float = -1e-6, extra_T=None) -> ArbitrageReport:
    k = np.asarray(K_GRID if k_grid is None else k_grid, float)
    Ts = np.unique(np.r_[vs.Ts, [] if extra_T is None else np.asarray(extra_T, float)])
    mult = getattr(vs, "multiplier", 10.0)
    bf, vert, wings = [], [], []
    for T in Ts:
        w, w1, w2 = _derivs(vs, k, T)
        g = durrleman_g(w, w1, w2, k)
        F = float(vs.curve.forward(T))
        DF = float(vs.curve.df(T))
        K = F * np.exp(k)
        iv = np.sqrt(np.maximum(w, 1e-14) / T)
        # butterfly in prezzo con passo di strike reale
        Kc = K
        c0 = black.price(F, Kc, T, iv, DF, "C")
        ivm = vs.vol_k(np.log((Kc - strike_step) / F), np.full_like(k, T))
        ivp = vs.vol_k(np.log((Kc + strike_step) / F), np.full_like(k, T))
        cm = black.price(F, Kc - strike_step, T, ivm, DF, "C")
        cp_ = black.price(F, Kc + strike_step, T, ivp, DF, "C")
        fly = cm - 2 * c0 + cp_
        slope = (cp_ - cm) / (2 * strike_step)
        label = _label(vs, T)
        zone = vs.status(k, np.full_like(k, T))
        for j in np.where(g < tol_g)[0]:
            bf.append({"maturità": label, "T": T, "k": k[j], "moneyness": np.exp(k[j]), "strike": K[j],
                       "g": g[j], "butterfly_pti": fly[j], "butterfly_cash": fly[j] * mult,
                       "vol": iv[j], "zona": "dentro il quotato" if zone[j] == "interpolato" else zone[j]})
        bad_v = (slope > 1e-6) | (slope < -DF - 1e-6)
        for j in np.where(bad_v)[0]:
            vert.append({"maturità": label, "T": T, "k": k[j], "strike": K[j], "dC/dK": slope[j], "DF": DF})
        # ali di Lee
        for side, kk in (("sinistra", np.array([-3.0, -2.9])), ("destra", np.array([2.0, 2.1]))):
            ww = vs.total_var(kk, np.full_like(kk, T))
            s = (ww[1] - ww[0]) / (kk[1] - kk[0])
            wings.append({"maturità": label, "T": T, "ala": side, "pendenza dw/dk": s,
                          "ok": abs(s) <= 2.0 + 1e-9})
    # calendar
    cal = []
    for T0, T1 in zip(Ts[:-1], Ts[1:]):
        w0 = vs.total_var(k, np.full_like(k, T0))
        w1 = vs.total_var(k, np.full_like(k, T1))
        d = w1 - w0
        z0 = vs.status(k, np.full_like(k, T0))
        z1 = vs.status(k, np.full_like(k, T1))
        for j in np.where(d < tol_w)[0]:
            fwd_var = d[j] / (T1 - T0)
            cal.append({"da": _label(vs, T0), "a": _label(vs, T1), "T0": T0, "T1": T1, "k": k[j],
                        "moneyness": np.exp(k[j]), "dw": d[j], "var_forward": fwd_var,
                        "dvol_pti": (np.sqrt(w1[j] / T1) - np.sqrt(w0[j] / T0)) * 100,
                        "zona": "dentro il quotato" if (z0[j] == "interpolato" and z1[j] == "interpolato")
                        else "estrapolata"})
    mb, mc = check_market(vs.points)
    rep = ArbitrageReport(pd.DataFrame(bf), pd.DataFrame(cal), pd.DataFrame(vert), pd.DataFrame(wings), mb, mc)
    rep.summary = {
        "butterfly_n": len(bf), "calendar_n": len(cal), "vertical_n": len(vert),
        "wings_bad": int((~pd.DataFrame(wings)["ok"]).sum()) if wings else 0,
        "market_butterfly_n": len(mb), "market_calendar_n": len(mc),
        "butterfly_min_cash": float(min([b["butterfly_cash"] for b in bf], default=0.0)),
        "calendar_min_dw": float(min([c["dw"] for c in cal], default=0.0)),
        "n_maturities": len(Ts), "k_range": (float(k.min()), float(k.max())),
        "butterfly_inside_n": int(sum(b["zona"] == "dentro il quotato" for b in bf)),
        "calendar_inside_n": int(sum(c["zona"] == "dentro il quotato" for c in cal)),
    }
    return rep


def _label(vs, T):
    for e, t in zip(vs.expiries, vs.Ts):
        if abs(t - T) < 1e-9:
            return e.strftime("%b-%y")
    return f"{T:.2f}y"


def check_market(points: pd.DataFrame, tick: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Controlli discreti direttamente sui settlement (dati grezzi).
    - convessità delle call (ricavate da put OTM tramite parità) sugli strike quotati;
    - calendar sulla varianza totale a moneyness fissa (interpolazione lineare in k per scadenza)."""
    u = points[points["iv"].notna()].copy()
    bf = []
    for e, g in u.groupby("expiry"):
        g = g.sort_values("strike")
        # prezzo call per strike: call quotata oppure put + DF (F-K)
        calls = {}
        for _, r in g.iterrows():
            c = r["settle"] if r["cp"] == "C" else r["settle"] + r["DF"] * (r["F"] - r["strike"])
            calls.setdefault(r["strike"], []).append(c)
        Ks = np.array(sorted(calls))
        C = np.array([np.mean(calls[x]) for x in Ks])
        if len(Ks) < 3:
            continue
        s = np.diff(C) / np.diff(Ks)
        conv = np.diff(s)
        for j in np.where(conv < -2 * tick / np.diff(Ks)[1:])[0]:
            bf.append({"expiry": e, "strike": Ks[j + 1], "convessità": conv[j],
                       "butterfly_pti": conv[j] * np.diff(Ks)[j + 1]})
    cal = []
    used = u[u["used"]]
    exps = sorted(used["expiry"].unique())
    kk = np.linspace(-0.4, 0.3, 29)
    prev = None
    for e in exps:
        g = used[used["expiry"] == e].sort_values("k")
        if len(g) < 3:
            continue
        lo, hi = g["k"].min(), g["k"].max()
        w = np.where((kk >= lo) & (kk <= hi), np.interp(kk, g["k"], g["total_var"]), np.nan)
        if prev is not None:
            d = w - prev[1]
            for j in np.where(d < -1e-5)[0]:
                cal.append({"da": prev[0], "a": e, "k": kk[j], "dw": d[j]})
        prev = (e, w)
    return pd.DataFrame(bf), pd.DataFrame(cal)


def arbitrage_mask(vs, vol_grid: pd.DataFrame, pillars: pd.DataFrame, moneyness, base="forward"):
    """Matrice booleana (stessa forma della griglia) con le celle in violazione butterfly
    o calendar (rispetto alla maturità successiva)."""
    mny = np.asarray(moneyness, float)
    Ts = pillars["T"].to_numpy()
    mask = np.zeros((len(Ts), len(mny)), bool)
    ws = []
    for i, T in enumerate(Ts):
        K, F = vs.strike_of(T, moneyness=mny, base=base)
        k = np.log(K / F)
        w, w1, w2 = _derivs(vs, k, T)
        mask[i] |= durrleman_g(w, w1, w2, k) < -1e-4
        ws.append((k, w))
    for i in range(len(Ts) - 1):
        k = ws[i][0]
        w_next = vs.total_var(k, np.full_like(k, Ts[i + 1]))
        mask[i] |= (w_next - ws[i][1]) < -1e-6
    return pd.DataFrame(mask, index=vol_grid.index, columns=vol_grid.columns)
