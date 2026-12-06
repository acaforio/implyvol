"""VolSurface: superficie di volatilità implicita interrogabile per strike/moneyness e scadenza.

Costruzione:
  punti IV (quotes.build_iv_points) -> metodo (models.METHODS) -> VolSurface

Variabili: k = ln(K/F(T)), w = sigma^2 T (varianza totale).

Interpolazione in tempo (metodi per scadenza): lineare in varianza totale a k fisso
tra due scadenze quotate (preserva l'assenza di calendar arbitrage se le singole
scadenze sono ordinate). I metodi di superficie (SSVI) usano theta(T).

"Confini" (zone non quotate):
  ali in strike  : 'model'  -> estrapolazione naturale del modello
                   'flat'   -> vol costante pari a quella del bordo quotato
                   'linear' -> varianza totale lineare in k con pendenza del bordo,
                               limitata a [0, 2] (formula dei momenti di Lee)
  lato breve (T < prima scadenza): vol costante della prima scadenza (w ∝ T)
  lato lungo (T > ultima): 'flat_fwd_var' (varianza forward costante pari all'ultimo
                   tratto, non negativa) oppure 'flat_vol'.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from . import black
from .data.eurex import expiry_time
from .forwards import ForwardCurve
from .models import METHODS

TENOR_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([DWMY])\s*$", re.I)
DEFAULT_TENORS = ["1M", "2M", "3M", "6M", "9M", "1Y", "18M", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y"]
DEFAULT_MONEYNESS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1, 1.15,
                     1.2, 1.25, 1.3, 1.4, 1.5]


def tenor_to_years(t: str) -> float:
    m = TENOR_RE.match(t)
    if not m:
        raise ValueError(f"Tenor non valido: {t!r} (es. 3M, 1Y, 18M, 2W)")
    n, u = float(m.group(1)), m.group(2).upper()
    return n * {"D": 1 / 365, "W": 7 / 365, "M": 1 / 12, "Y": 1.0}[u]


@dataclass
class SurfaceSettings:
    method: str = "svi_af"
    wings: str = "model"            # model | flat | linear
    long_end: str = "flat_fwd_var"  # flat_fwd_var | flat_vol
    moneyness_base: str = "forward" # forward | spot
    extra: dict = field(default_factory=dict)


class VolSurface:
    def __init__(self, points: pd.DataFrame, fwd: pd.DataFrame, busdate: date,
                 settings: SurfaceSettings | None = None, spot: float | None = None,
                 multiplier: float = 10.0, currency: str = "EUR"):
        self.settings = settings or SurfaceSettings()
        self.spec = METHODS[self.settings.method]
        self.busdate = busdate
        self.spot = spot
        self.multiplier = multiplier
        self.currency = currency          # valuta del contratto (importi per contratto)
        self.points = points
        self.fwd = fwd.sort_values("T").reset_index(drop=True)
        self.curve = ForwardCurve(self.fwd, spot)
        used = points[points["used"]].copy()
        self.used = used
        # scadenze con almeno 3 punti utili
        groups = [(e, g) for e, g in used.groupby("expiry") if len(g) >= 3]
        if not groups:
            raise ValueError("Nessuna scadenza con almeno 3 punti utilizzabili")
        self.expiries = [e for e, _ in groups]
        self.Ts = np.array([float(g["T"].iloc[0]) for _, g in groups])
        self.Fs = np.array([float(g["F"].iloc[0]) for _, g in groups])
        self.k_ranges = [(float(g["k"].min()), float(g["k"].max())) for _, g in groups]
        self.slices = []
        self.core = None
        if self.spec.kind == "surface":
            self.core = self.spec.factory().fit([
                {"T": float(g["T"].iloc[0]), "k": g["k"].to_numpy(), "iv": g["iv"].to_numpy(),
                 "weights": g["weight"].to_numpy()} for _, g in groups])
            self.fit_info = self.core.fit_info
            self.slice_info = self.core.slice_info
        else:
            for (e, g), T, F in zip(groups, self.Ts, self.Fs):
                # metodi sequenziali (svi_af): ogni scadenza è vincolata alla precedente già calibrata
                kw = {"prev": self.slices[-1]} if self.spec.sequential and self.slices else {}
                self.slices.append(self.spec.factory().fit(g["k"].to_numpy(), g["iv"].to_numpy(), T,
                                                           g["weight"].to_numpy(), F, **kw))
            # errori sulla superficie finale (con l'eventuale inviluppo), non sulle singole fette
            errs = [self.vol_k(g["k"].to_numpy(), np.full(len(g), T)) - g["iv"].to_numpy()
                    for (_, g), T in zip(groups, self.Ts)]
            self.slice_info = [{"T": T, **m.fit_info, "rmse_vol": float(np.sqrt(np.mean(e ** 2))),
                                "max_abs_err_vol": float(np.max(np.abs(e)))}
                               for T, m, e in zip(self.Ts, self.slices, errs)]
            err = np.concatenate(errs)
            self.fit_info = {"n": int(err.size), "rmse_vol": float(np.sqrt(np.mean(err ** 2))),
                             "max_abs_err_vol": float(np.max(np.abs(err)))}
        for i, e in enumerate(self.expiries):
            self.slice_info[i]["expiry"] = e

    # ------------------------------------------------------------------ parametri
    def params_table(self) -> pd.DataFrame:
        if self.core is not None:
            th, rho, ph = self.core.slice_params(self.Ts)
            df = pd.DataFrame({"expiry": self.expiries, "T": self.Ts, "theta (w ATM)": th,
                               "vol ATM": np.sqrt(th / self.Ts), "rho": rho, "phi": ph, "psi=theta*phi": th * ph,
                               "rmse_vol": [s["rmse_vol"] for s in self.slice_info],
                               "max_err_vol": [s["max_abs_err_vol"] for s in self.slice_info]})
            for k_, v in self.core.params.items():
                if not isinstance(v, list):
                    df.attrs[k_] = v
            return df
        return pd.DataFrame([{"expiry": e, "T": T, **m.params, **{f"fit_{k}": v for k, v in m.fit_info.items()}}
                             for e, T, m in zip(self.expiries, self.Ts, self.slices)])

    # ------------------------------------------------------------------ varianza totale
    def _slice_w_raw(self, i: int, k):
        if self.core is not None:
            return self.core.total_var(k, np.full_like(np.asarray(k, float), self.Ts[i]))
        return self.slices[i].total_var(k)

    def _apply_wings(self, wfun, k, kmin, kmax, T):
        """Applica la politica sulle ali a una funzione w(k) definita in [kmin, kmax]."""
        k = np.asarray(k, float)
        mode = self.settings.wings
        natural_flat = self.spec.key in ("linear", "pchip", "cubic", "smoothing", "poly2", "poly3")
        if mode == "model" and not natural_flat:
            w = wfun(k)
        else:
            kc = np.clip(k, kmin, kmax)
            w = wfun(kc)
            if mode == "linear":
                h = 1e-3
                wl, wr = wfun(np.array([kmin, kmin + h])), wfun(np.array([kmax - h, kmax]))
                sl = np.clip((wl[1] - wl[0]) / h, -2.0, 0.0)
                sr = np.clip((wr[1] - wr[0]) / h, 0.0, 2.0)
                w = np.where(k < kmin, wl[0] + sl * (k - kmin), w)
                w = np.where(k > kmax, wr[1] + sr * (k - kmax), w)
            elif mode == "flat" or natural_flat:
                pass  # w(k_bordo): vol piatta (w costante a T fisso)
        w = np.where(np.isfinite(w), w, np.nan)
        return np.maximum(w, 1e-10)

    def slice_total_var(self, i: int, k):
        kmin, kmax = self.k_ranges[i]
        w = self._apply_wings(lambda x: self._slice_w_raw(i, x), k, kmin, kmax, self.Ts[i])
        if self.spec.envelope and i > 0:
            # inviluppo crescente in T: w~_i = max(w_i, w~_{i-1}) -> calendar per costruzione; il butterfly si
            # conserva (g di Durrleman dipende solo da w, w', w''; nei raccordi la pendenza sale = massa positiva)
            w = np.maximum(w, self.slice_total_var(i - 1, k))
        return w

    def total_var(self, k, T):
        """Varianza totale w(k, T) su array (broadcast)."""
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        out = np.empty(k.shape)
        flat_k, flat_T, flat_o = k.ravel(), T.ravel(), out.ravel()
        if self.core is not None:
            # wing policy sui bordi interpolati in T
            kmins = np.interp(flat_T, self.Ts, [r[0] for r in self.k_ranges])
            kmaxs = np.interp(flat_T, self.Ts, [r[1] for r in self.k_ranges])
            for uT in np.unique(flat_T):
                sel = flat_T == uT
                f = lambda x, uT=uT: self.core.total_var(x, np.full_like(x, uT), long_end=self.settings.long_end)
                flat_o[sel] = self._apply_wings(f, flat_k[sel], kmins[sel][0], kmaxs[sel][0], uT)
            return out.reshape(k.shape)
        n = len(self.Ts)
        for uT in np.unique(flat_T):
            sel = flat_T == uT
            kk = flat_k[sel]
            if uT <= self.Ts[0]:
                flat_o[sel] = self.slice_total_var(0, kk) * uT / self.Ts[0]
            elif uT >= self.Ts[-1]:
                wn = self.slice_total_var(n - 1, kk)
                if self.settings.long_end == "flat_vol" or n == 1:
                    flat_o[sel] = wn * uT / self.Ts[-1]
                else:
                    # varianza forward costante pari a quella ATM dell'ultimo tratto, uguale per tutti i k: si somma
                    # una costante a w_n(k). Non crea arbitraggio butterfly (w', w'' invariati, w'^2/(4w) diminuisce)
                    # né calendar; una varianza forward diversa per ogni k piegava le ali e rompeva la convessità.
                    z = np.zeros(1)
                    th_n, th_p = self.slice_total_var(n - 1, z)[0], self.slice_total_var(n - 2, z)[0]
                    fv = max((th_n - th_p) / (self.Ts[-1] - self.Ts[-2]), 0.0)
                    flat_o[sel] = wn + fv * (uT - self.Ts[-1])
            else:
                j = int(np.searchsorted(self.Ts, uT))
                T0, T1 = self.Ts[j - 1], self.Ts[j]
                a = (uT - T0) / (T1 - T0)
                flat_o[sel] = (1 - a) * self.slice_total_var(j - 1, kk) + a * self.slice_total_var(j, kk)
        return out.reshape(k.shape)

    def vol_k(self, k, T):
        T = np.asarray(T, float)
        return np.sqrt(np.maximum(self.total_var(k, T), 1e-14) / T)

    # ------------------------------------------------------------------ conversioni
    def T_of(self, expiry: date | str | None = None, tenor: str | None = None, T: float | None = None) -> float:
        if T is not None:
            return float(T)
        if tenor is not None:
            return tenor_to_years(tenor)
        if expiry is not None:
            e = pd.Timestamp(expiry).date()
            return expiry_time(self.busdate, e)
        raise ValueError("Specificare expiry, tenor o T")

    def strike_of(self, T: float, strike=None, moneyness=None, base: str | None = None):
        base = base or self.settings.moneyness_base
        F = float(self.curve.forward(T))
        if strike is not None:
            return np.asarray(strike, float), F
        ref = F if base == "forward" or not self.spot else self.spot
        return np.asarray(moneyness, float) * ref, F

    # ------------------------------------------------------------------ query
    def status(self, k, T) -> np.ndarray:
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        kmins = np.interp(T, self.Ts, [r[0] for r in self.k_ranges])
        kmaxs = np.interp(T, self.Ts, [r[1] for r in self.k_ranges])
        st = np.full(k.shape, "interpolato", dtype=object)
        st[T < self.Ts[0] - 1e-9] = "estrapolato (breve)"
        st[T > self.Ts[-1] + 1e-9] = "estrapolato (lungo)"
        inT = (T >= self.Ts[0] - 1e-9) & (T <= self.Ts[-1] + 1e-9)
        st[inT & (k < kmins - 1e-9)] = "estrapolato (ala sx)"
        st[inT & (k > kmaxs + 1e-9)] = "estrapolato (ala dx)"
        return st

    def query(self, strike=None, moneyness=None, expiry=None, tenor=None, T=None, base=None) -> dict:
        """Vol implicita per uno strike (punti indice) o moneyness (es. 0.9) e una scadenza
        (data, tenor tipo '18M' o T in anni). Restituisce vol, prezzi Black-76, greche e stato."""
        TT = self.T_of(expiry, tenor, T)
        K, F = self.strike_of(TT, strike, moneyness, base)
        K = float(K)
        DF = float(self.curve.df(TT))
        k = np.log(K / F)
        iv = float(self.vol_k(k, TT))
        st = str(self.status(k, TT))
        # punto di mercato esatto?
        mkt = None
        if expiry is not None:
            e = pd.Timestamp(expiry).date()
            m = self.points[(self.points["expiry"] == e) & (np.isclose(self.points["strike"], K))]
            if not m.empty:
                st = "quotato" if m["used"].any() else st
                mkt = m[["cp", "settle", "iv", "used", "reason", "open_interest"]].to_dict("records")
        out = {"T": TT, "strike": K, "forward": F, "DF": DF, "k": k, "moneyness_fwd": K / F,
               "moneyness_spot": K / self.spot if self.spot else None, "iv": iv, "status": st,
               "call": float(black.price(F, K, TT, iv, DF, "C")), "put": float(black.price(F, K, TT, iv, DF, "P")),
               "market": mkt}
        g_c = black.greeks(F, K, TT, iv, DF, "C")
        g_p = black.greeks(F, K, TT, iv, DF, "P")
        out["greeks_call"] = {k_: float(v) for k_, v in g_c.items()}
        out["greeks_put"] = {k_: float(v) for k_, v in g_p.items()}
        out["cash_per_contract"] = {"call": out["call"] * self.multiplier, "put": out["put"] * self.multiplier}
        return out

    # ------------------------------------------------------------------ griglie
    def pillars(self, tenors=None, include_expiries=True) -> pd.DataFrame:
        rows = []
        for t in (tenors or DEFAULT_TENORS):
            rows.append({"label": t, "T": tenor_to_years(t), "kind": "tenor"})
        if include_expiries:
            for e, T in zip(self.expiries, self.Ts):
                rows.append({"label": e.strftime("%b-%y"), "T": float(T), "kind": "scadenza"})
        return pd.DataFrame(rows).sort_values("T").reset_index(drop=True)

    def grid(self, moneyness=None, tenors=None, include_expiries=True, base=None):
        """Matrice vol (righe=maturità, colonne=moneyness) + matrice di stato + strike."""
        base = base or self.settings.moneyness_base
        mny = np.asarray(moneyness if moneyness is not None else DEFAULT_MONEYNESS, float)
        pil = self.pillars(tenors, include_expiries)
        vols, stat, strikes = [], [], []
        for T in pil["T"]:
            K, F = self.strike_of(T, moneyness=mny, base=base)
            k = np.log(K / F)
            vols.append(self.vol_k(k, np.full_like(k, T)))
            stat.append(self.status(k, np.full_like(k, T)))
            strikes.append(K)
        cols = [f"{m * 100:g}%" for m in mny]
        idx = pd.Index([f"{l} ({T:.2f}y)" for l, T in zip(pil["label"], pil["T"])], name="maturità")
        return (pd.DataFrame(vols, index=idx, columns=cols),
                pd.DataFrame(stat, index=idx, columns=cols),
                pd.DataFrame(strikes, index=idx, columns=cols), pil)

    def smile(self, i: int, k=None):
        if k is None:
            kmin, kmax = self.k_ranges[i]
            k = np.linspace(min(kmin - 0.3, -0.6), max(kmax + 0.3, 0.4), 161)
        T = self.Ts[i]
        return k, self.vol_k(k, np.full_like(k, T))

    def residuals(self) -> pd.DataFrame:
        u = self.used.copy()
        u["model_iv"] = self.vol_k(u["k"].to_numpy(), u["T"].to_numpy())
        u["err_vol"] = u["model_iv"] - u["iv"]
        u["model_price"] = black.price(u["F"], u["strike"], u["T"], u["model_iv"], u["DF"], u["cp"].to_numpy())
        u["err_price"] = u["model_price"] - u["settle"]
        return u


def build_surface(points, fwd, busdate, method="svi_af", wings="model", long_end="flat_fwd_var",
                  base="forward", spot=None, multiplier=10.0) -> VolSurface:
    return VolSurface(points, fwd, busdate, SurfaceSettings(method, wings, long_end, base), spot, multiplier)
