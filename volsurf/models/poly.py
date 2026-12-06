"""(2) Smile polinomiale in log-moneyness, pesato per vega (prassi da desk).

sigma(k) = a0 + a1 k + a2 k^2 [+ a3 k^3]
a0 ~ livello ATM, a1 ~ skew, a2 ~ curvatura (convessità). Semplice, robusto,
parametri interpretabili; fuori dai dati il polinomio può esplodere: per questo
l'estrapolazione naturale qui è vol piatta ai bordi.
"""
from __future__ import annotations

import numpy as np

from .base import SliceModel, norm_weights


class PolySmile(SliceModel):
    def __init__(self, degree: int = 2):
        super().__init__()
        self.degree = degree
        self.name = f"poly{degree}"
        self.description = (f"Polinomio di grado {degree} della vol in k=ln(K/F), minimi quadrati pesati "
                            "per vega; a0=livello ATM, a1=skew, a2=curvatura. Vol piatta fuori dai dati.")

    def fit(self, k, iv, T, weights=None, F=None):
        k = np.asarray(k, float)
        iv = np.asarray(iv, float)
        w = norm_weights(weights, len(k))
        deg = min(self.degree, max(len(np.unique(k)) - 1, 0))
        X = np.vander(k, deg + 1, increasing=True)
        W = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * W[:, None], iv * W, rcond=None)
        self.coef = np.r_[coef, np.zeros(self.degree + 1 - len(coef))]
        self.T, self.F = T, F
        self.params = {f"a{i}": float(c) for i, c in enumerate(self.coef)}
        self.k_range = (float(k.min()), float(k.max()))
        return self._finalize(k, iv, w)

    def total_var(self, k):
        k = np.clip(np.asarray(k, float), *self.k_range)
        v = np.polyval(self.coef[::-1], k)
        return np.maximum(v, 1e-4) ** 2 * self.T
