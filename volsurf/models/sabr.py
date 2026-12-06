"""(3) SABR (Hagan et al. 2002), formula lognormale approssimata, per scadenza.

dF = alpha F^beta dW, d alpha = nu alpha dZ, <dW,dZ> = rho dt.
beta fissato (default 1: lognormale, prassi equity); si calibrano alpha (livello),
rho (skew), nu (vol-of-vol, curvatura). La formula di Hagan può generare densità
negative per strike molto bassi e scadenze lunghe: l'arbitraggio va verificato.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .base import SliceModel, norm_weights


def hagan_vol(F, K, T, alpha, beta, rho, nu):
    F = np.asarray(F, float)
    K = np.asarray(K, float)
    one_b = 1.0 - beta
    fk = F * K
    logfk = np.log(F / K)
    fk_b = fk ** (one_b / 2)
    z = nu / alpha * fk_b * logfk
    sq = np.sqrt(1 - 2 * rho * z + z * z)
    xz = np.log((sq + z - rho) / (1 - rho))
    with np.errstate(divide="ignore", invalid="ignore"):
        zx = np.where(np.abs(z) < 1e-7, 1.0 - 0.5 * rho * z, z / xz)
    denom = fk_b * (1 + one_b ** 2 / 24 * logfk ** 2 + one_b ** 4 / 1920 * logfk ** 4)
    corr = 1 + (one_b ** 2 / 24 * alpha ** 2 / fk ** one_b
                + 0.25 * rho * beta * nu * alpha / fk_b
                + (2 - 3 * rho ** 2) / 24 * nu ** 2) * T
    return alpha / denom * zx * corr


class SABRSmile(SliceModel):
    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.name = f"sabr(beta={beta:g})"
        self.description = ("SABR di Hagan (2002) con beta fisso: alpha=livello, rho=skew (correlazione "
                            "spot-vol), nu=vol della vol (curvatura). Standard di mercato per smile per scadenza.")

    def fit(self, k, iv, T, weights=None, F=None):
        k = np.asarray(k, float)
        iv = np.asarray(iv, float)
        F = 1.0 if F is None else F
        K = F * np.exp(k)
        w = np.sqrt(norm_weights(weights, len(k)))
        atm = float(np.interp(0.0, np.sort(k), iv[np.argsort(k)]))
        a0 = atm * F ** (1 - self.beta)

        def res(p):
            a, r, n = p
            return (hagan_vol(F, K, T, a, self.beta, r, n) - iv) * w

        best = None
        for r0 in (-0.7, -0.3, 0.0):
            for n0 in (0.3, 1.0, 2.0):
                try:
                    sol = least_squares(res, [a0, r0, n0], bounds=([1e-6, -0.999, 1e-4], [10 * a0 + 5, 0.999, 10.0]),
                                        method="trf", x_scale="jac", max_nfev=2000)
                except ValueError:
                    continue
                if best is None or sol.cost < best.cost:
                    best = sol
        self.alpha, self.rho, self.nu = best.x
        self.T, self.F = T, F
        self.params = {"alpha": float(self.alpha), "beta": self.beta, "rho": float(self.rho), "nu": float(self.nu)}
        self.k_range = (float(k.min()), float(k.max()))
        return self._finalize(k, iv, w ** 2)

    def total_var(self, k):
        K = self.F * np.exp(np.asarray(k, float))
        v = hagan_vol(self.F, K, self.T, self.alpha, self.beta, self.rho, self.nu)
        v = np.where(np.isfinite(v) & (v > 0), v, np.nan)
        return v ** 2 * self.T
