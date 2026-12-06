"""(1) Interpolazione non parametrica dello smile in k = ln(K/F).

- linear : lineare sulla vol (il più semplice; passa esattamente per i dati).
- pchip  : cubica monotona a tratti (Fritsch-Carlson); niente oscillazioni.
- cubic  : spline cubica naturale (liscia C2 ma può oscillare/creare arbitraggi).
- smoothing: spline cubica di smoothing pesata (UnivariateSpline), in varianza totale.
Fuori dall'intervallo quotato l'estrapolazione "naturale" è a vol piatta.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, UnivariateSpline

from .base import SliceModel, norm_weights


class InterpSmile(SliceModel):
    arbitrage_free_by_construction = False

    def __init__(self, kind: str = "pchip", smoothing: float | None = None):
        super().__init__()
        if kind not in ("linear", "pchip", "cubic", "smoothing"):
            raise ValueError(kind)
        self.kind = kind
        self.smoothing = smoothing
        self.name = f"interp-{kind}"
        self.description = {
            "linear": "Interpolazione lineare della vol in log-moneyness; vol piatta fuori dai dati.",
            "pchip": "Interpolazione cubica monotona a tratti (PCHIP) della vol; vol piatta fuori dai dati.",
            "cubic": "Spline cubica naturale sulla vol; liscia ma può oscillare.",
            "smoothing": "Spline cubica di smoothing pesata sulla varianza totale (non passa per tutti i punti).",
        }[kind]

    def fit(self, k, iv, T, weights=None, F=None):
        k = np.asarray(k, float)
        iv = np.asarray(iv, float)
        o = np.argsort(k)
        k, iv = k[o], iv[o]
        w = norm_weights(None if weights is None else np.asarray(weights)[o], len(k))
        # strike duplicati (stesso k): media
        uk, inv = np.unique(k, return_inverse=True)
        uiv = np.bincount(inv, weights=iv * w) / np.bincount(inv, weights=w)
        uw = np.bincount(inv, weights=w)
        self.T, self.F = T, F
        self._k, self._iv = uk, uiv
        if len(uk) < 2:
            self._f = lambda x: np.full_like(np.asarray(x, float), uiv[0])
        elif self.kind == "linear":
            self._f = lambda x: np.interp(x, uk, uiv)
        elif self.kind == "pchip":
            p = PchipInterpolator(uk, uiv, extrapolate=False)
            self._f = lambda x: p(np.clip(x, uk[0], uk[-1]))
        elif self.kind == "cubic":
            if len(uk) < 3:
                self._f = lambda x: np.interp(x, uk, uiv)
            else:
                c = CubicSpline(uk, uiv, bc_type="natural")
                self._f = lambda x: c(np.clip(x, uk[0], uk[-1]))
        else:
            wv = uiv ** 2 * T
            if len(uk) < 4:
                self._f = lambda x: np.interp(x, uk, uiv)
            else:
                # tolleranza ~ 0.25 punti di vol, convertita in varianza totale: dw = 2 sigma T dsigma
                tol_vol = self.smoothing if self.smoothing is not None else 0.0025
                tol_w = 2 * np.mean(uiv) * T * tol_vol
                sp = UnivariateSpline(uk, wv, w=np.sqrt(uw), k=3, s=len(uk) * tol_w ** 2)
                self._f = lambda x: np.sqrt(np.maximum(sp(np.clip(x, uk[0], uk[-1])), 1e-10) / T)
        self.params = {"n_nodes": int(len(uk))}
        return self._finalize(k, iv, w)

    def total_var(self, k):
        k = np.asarray(k, float)
        v = self._f(k)
        return np.asarray(v, float) ** 2 * self.T
