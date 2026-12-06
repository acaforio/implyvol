"""Forward, fattori di sconto e dividendi impliciti dalla parità put-call.

Per opzioni europee sullo stesso strike e scadenza:
    C(K) - P(K) = DF * (F - K)
quindi una regressione lineare di (C-P) su K fornisce pendenza -DF e
intercetta DF*F. Si usa una regressione pesata (pesi maggiori vicino all'ATM,
dove entrambi i prezzi hanno valore temporale) con eliminazione degli outlier.
Con lo spot S si ricavano anche il valore attuale dei dividendi
    PV(div) = S - DF*F   (S - PV(div) = DF*F)
e il dividend yield continuo equivalente q = r - ln(F/S)/T.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .data.eurex import expiry_time


@dataclass
class ForwardFit:
    expiry: date
    T: float
    F: float
    DF: float
    rate: float          # tasso zero continuo implicito
    n_points: int
    rmse: float          # residuo della parità (punti indice)
    max_abs_resid: float
    method: str          # "pcp" | "pcp-fixed-df" | "interp"
    outliers: list
    spot: float | None = None
    div_yield: float | None = None
    div_pv: float | None = None

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def _wls(K, y, w):
    W = np.sqrt(w)
    A = np.column_stack([np.ones_like(K), K]) * W[:, None]
    coef, *_ = np.linalg.lstsq(A, y * W, rcond=None)
    return coef  # a, b


def fit_forward(df_exp: pd.DataFrame, T: float, tick: float = 0.1, df_hint: float | None = None,
                df_fixed: float | None = None):
    """df_exp: catena di una scadenza (colonne cp, strike, settle). Restituisce (F, DF, info).
    df_fixed: fattore di sconto imposto da una curva esterna (si stima solo F)."""
    piv = df_exp.pivot_table(index="strike", columns="cp", values="settle", aggfunc="first")
    if "C" not in piv or "P" not in piv:
        return None
    piv = piv.dropna()
    piv = piv[(piv["C"] > 0) & (piv["P"] > 0)]
    if len(piv) < 2:
        return None
    K = piv.index.to_numpy(float)
    y = (piv["C"] - piv["P"]).to_numpy(float)
    # peso: più alto dove entrambi i prezzi hanno valore temporale (min(C,P) grande)
    tv = np.minimum(piv["C"].to_numpy(), piv["P"].to_numpy())
    w = np.clip(tv, tick, None)
    if df_fixed is not None:
        Fi = K + y / df_fixed
        F = float(np.average(Fi, weights=w))
        resid = y - df_fixed * (F - K)
        mask = np.abs(resid) <= max(3 * tick, 4 * np.median(np.abs(resid)) * 1.4826)
        F = float(np.average(Fi[mask], weights=w[mask]))
        resid = y - df_fixed * (F - K)
        return F, df_fixed, {"n": int(mask.sum()), "rmse": float(np.sqrt(np.mean(resid[mask] ** 2))),
                             "max": float(np.max(np.abs(resid))), "method": "pcp-df-esterno",
                             "outliers": K[~mask].tolist()}
    mask = np.ones(len(K), bool)
    outliers = []
    for _ in range(3):
        if mask.sum() < 2:
            break
        if df_hint is not None and mask.sum() < 3:
            b = -df_hint
            a = np.average(y[mask] - b * K[mask], weights=w[mask])
        else:
            a, b = _wls(K[mask], y[mask], w[mask])
        resid = y - (a + b * K)
        thr = max(3 * tick, 4 * np.median(np.abs(resid[mask])) * 1.4826)
        new_mask = np.abs(resid) <= thr
        if (new_mask == mask).all():
            break
        mask = new_mask | (np.abs(resid) <= 3 * tick)
    DF = -b
    method = "pcp"
    if not (0.5 < DF < 1.1) and df_hint is not None:
        DF = df_hint
        a = np.average(y + DF * K, weights=w)
        method = "pcp-fixed-df"
    F = a / DF
    resid = y - (a - DF * K)
    outliers = K[~mask].tolist()
    return F, DF, {"n": int(mask.sum()), "rmse": float(np.sqrt(np.mean(resid[mask] ** 2))),
                   "max": float(np.max(np.abs(resid))), "method": method, "outliers": outliers}


def fit_forwards(chain: pd.DataFrame, busdate: date, tick: float = 0.1,
                 spot: float | None = None, df_curve=None) -> pd.DataFrame:
    """Forward per tutte le scadenze. Le scadenze non risolvibili vengono interpolate
    sul tasso zero (lineare in T) e sul forward (crescita log-lineare).
    df_curve: funzione T -> DF di una curva esterna (es. BCE); se None il DF è quello
    implicito nella parità put-call."""
    fits: list[ForwardFit] = []
    pending = []
    for exp, g in chain.groupby("expiry"):
        T = expiry_time(busdate, exp)
        res = fit_forward(g, T, tick, df_fixed=float(df_curve(T)) if df_curve is not None else None)
        if res is None:
            pending.append((exp, T))
            continue
        F, DF, info = res
        fits.append(ForwardFit(exp, T, F, DF, -np.log(DF) / T, info["n"], info["rmse"], info["max"],
                               info["method"], info["outliers"]))
    if not fits:
        raise ValueError("Impossibile stimare i forward: nessuna scadenza con call e put")
    # pulizia: tasso implicito anomalo (DF incoerente) -> rifit con DF interpolato
    Ts = np.array([f.T for f in fits])
    rs = np.array([f.rate for f in fits])
    med = np.median(rs)
    for f in fits if df_curve is None else []:
        if abs(f.rate - med) > 0.05:  # >500bp dal mediano: sospetto
            others = [(g.T, g.rate) for g in fits if g is not f and abs(g.rate - med) <= 0.05]
            if others:
                ot, orr = zip(*sorted(others))
                r = float(np.interp(f.T, ot, orr))
                g = chain[chain["expiry"] == f.expiry]
                res = fit_forward(g, f.T, tick, df_hint=np.exp(-r * f.T))
                if res:
                    F, DF, info = res
                    f.F, f.DF, f.rate, f.method = F, np.exp(-r * f.T), r, "pcp-fixed-df"
    fits.sort(key=lambda f: f.T)
    Ts = np.array([f.T for f in fits])
    rs = np.array([f.rate for f in fits])
    lf = np.log([f.F for f in fits])
    for exp, T in pending:
        r = float(np.interp(T, Ts, rs))
        g = np.interp(T, Ts, lf) if len(Ts) > 1 else lf[0]
        fits.append(ForwardFit(exp, T, float(np.exp(g)), float(np.exp(-r * T)), r, 0, np.nan, np.nan,
                               "interp", []))
    fits.sort(key=lambda f: f.T)
    if spot:
        for f in fits:
            f.spot = spot
            f.div_pv = spot - f.DF * f.F
            f.div_yield = f.rate - np.log(f.F / spot) / f.T
    return pd.DataFrame([f.as_dict() for f in fits])


class ForwardCurve:
    """Curva continua di forward e DF in T (per interpolare/estrapolare tenor non quotati).

    - DF: interpolazione lineare del tasso zero r(T)·T (log-DF) con estrapolazione piatta del tasso.
    - Forward: log F lineare in T tra le scadenze; prima della prima scadenza si interpola
      verso lo spot (se noto) altrimenti si estrapola con il carry del primo tratto; oltre
      l'ultima si usa il carry (r - q) dell'ultimo tratto.
    """

    def __init__(self, fwd: pd.DataFrame, spot: float | None = None):
        f = fwd.sort_values("T")
        self.T = f["T"].to_numpy(float)
        self.F = f["F"].to_numpy(float)
        self.DFs = f["DF"].to_numpy(float)
        self.spot = spot
        self.lnF = np.log(self.F)
        self.lnDF = np.log(self.DFs)

    def _lin(self, T, x, y, y0=None):
        T = np.asarray(T, float)
        xs, ys = x, y
        if y0 is not None:
            xs, ys = np.r_[0.0, x], np.r_[y0, y]
        out = np.interp(T, xs, ys)
        if len(xs) >= 2:
            sl_lo = (ys[1] - ys[0]) / (xs[1] - xs[0])
            sl_hi = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            out = np.where(T < xs[0], ys[0] + sl_lo * (T - xs[0]), out)
            out = np.where(T > xs[-1], ys[-1] + sl_hi * (T - xs[-1]), out)
        return out

    def forward(self, T):
        return np.exp(self._lin(T, self.T, self.lnF, np.log(self.spot) if self.spot else None))

    def df(self, T):
        return np.exp(self._lin(T, self.T, self.lnDF, 0.0))

    def rate(self, T):
        T = np.maximum(np.asarray(T, float), 1e-8)
        return -np.log(self.df(T)) / T
