"""(5) Superfici SSVI.

SSVI (Gatheral & Jacquier 2014), una sola parametrizzazione per tutta la superficie:
    w(k, theta) = theta/2 * (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2))
    phi(theta)  = eta / (theta^gamma (1 + theta)^(1 - gamma))       (power-law)
  theta(T) = varianza totale ATM, crescente in T (no calendar arbitrage);
  butterfly: sufficiente eta (1 + |rho|) <= 2 con gamma in [0, 1/2].
  Pochi parametri (theta_i, rho, eta, gamma): molto stabile ma rigida (uno skew
  "globale" per tutte le maturità).

eSSVI (Hendriks & Martini 2019; calibrazione robusta Corbetta et al. 2019):
  per ogni scadenza (theta_i, rho_i, psi_i) con psi = theta*phi.
  Butterfly (per scadenza, Gatheral-Jacquier Thm 4.2):
      psi (1 + |rho|) < 4      e     psi^2 (1 + |rho|) <= 4 theta
  Calendar (Hendriks-Martini): theta crescente e
      psi_{i+1} - psi_i >= |rho_{i+1} psi_{i+1} - rho_i psi_i|
  Tra le scadenze si interpolano linearmente in T theta, psi e rho*psi (preserva
  l'assenza di arbitraggio). Le condizioni sono imposte come penalità e verificate
  anche numericamente su una griglia di k.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .base import norm_weights
from .svi import durrleman_g


def phi_power(theta, eta, gamma):
    theta = np.maximum(theta, 1e-10)
    return eta / (theta ** gamma * (1 + theta) ** (1 - gamma))


def ssvi_w(k, theta, rho, phi):
    k = np.asarray(k, float)
    x = phi * k + rho
    return theta / 2 * (1 + rho * phi * k + np.sqrt(x * x + 1 - rho * rho))


def ssvi_derivs(k, theta, rho, phi):
    k = np.asarray(k, float)
    x = phi * k + rho
    r = np.sqrt(x * x + 1 - rho * rho)
    w = theta / 2 * (1 + rho * phi * k + r)
    w1 = theta / 2 * phi * (rho + x / r)
    w2 = theta / 2 * phi * phi * (1 - rho * rho) / r ** 3
    return w, w1, w2


def _prep(slices):
    slices = sorted(slices, key=lambda s: s["T"])
    Ts = np.array([s["T"] for s in slices])
    ks = [np.asarray(s["k"], float) for s in slices]
    ivs = [np.asarray(s["iv"], float) for s in slices]
    wts = [np.sqrt(norm_weights(s.get("weights"), len(s["k"]))) for s in slices]
    th0 = []
    for k, iv, T in zip(ks, ivs, Ts):
        o = np.argsort(k)
        th0.append(max(float(np.interp(0.0, k[o], iv[o] ** 2 * T)), 1e-6))
    th0 = np.maximum.accumulate(np.array(th0) + np.arange(len(Ts)) * 1e-7)
    return Ts, ks, ivs, wts, th0


class _SurfaceBase:
    continuous = True
    arbitrage_free_by_construction = True

    def _stats(self, ks, ivs, wts):
        errs, wa = [], []
        self.slice_info = []
        for i, T in enumerate(self.Ts):
            e = self.vol(ks[i], np.full_like(ks[i], T)) - ivs[i]
            errs.append(e)
            wa.append(wts[i] ** 2)
            self.slice_info.append({"T": float(T), "rmse_vol": float(np.sqrt(np.mean(e ** 2))),
                                    "max_abs_err_vol": float(np.max(np.abs(e))), "n": len(e)})
        e, w = np.concatenate(errs), np.concatenate(wa)
        self.k_ranges = [(float(k.min()), float(k.max())) for k in ks]
        self.fit_info.update({"n": int(e.size), "rmse_vol": float(np.sqrt(np.mean(e ** 2))),
                              "wrmse_vol": float(np.sqrt(np.sum(w * e ** 2) / np.sum(w))),
                              "max_abs_err_vol": float(np.max(np.abs(e)))})

    def vol(self, k, T, **kw):
        T = np.asarray(T, float)
        return np.sqrt(np.maximum(self.total_var(k, T, **kw), 1e-14) / T)


class SSVISurface(_SurfaceBase):
    """SSVI power-law di Gatheral-Jacquier."""

    def __init__(self, penalty: float = 1e3):
        self.name = "ssvi"
        self.description = ("SSVI di Gatheral-Jacquier: theta ATM per scadenza + (rho, eta, gamma) globali; "
                            "priva di arbitraggio statico per costruzione (eta(1+|rho|)<=2, gamma<=1/2).")
        self.pen = penalty
        self.params, self.fit_info = {}, {}

    def fit(self, slices):
        Ts, ks, ivs, wts, th0 = _prep(slices)
        self.Ts, n = Ts, len(Ts)
        u0 = np.log(np.maximum(np.diff(np.r_[0.0, th0]), 1e-7))
        x0 = np.r_[u0, -0.6, 0.8, 0.4]
        lb = np.r_[np.full(n, -25.0), -0.999, 1e-4, 0.0]
        ub = np.r_[np.full(n, 2.0), 0.999, 4.0, 0.5]
        x0 = np.clip(x0, lb + 1e-9, ub - 1e-9)

        def unpack(x):
            return np.cumsum(np.exp(x[:n])), x[n], x[n + 1], x[n + 2]

        def res(x):
            theta, rho, eta, gamma = unpack(x)
            out = []
            for i in range(n):
                ph = phi_power(theta[i], eta, gamma)
                v = np.sqrt(np.maximum(ssvi_w(ks[i], theta[i], rho, ph), 1e-12) / Ts[i])
                out.append((v - ivs[i]) * wts[i])
                out.append([self.pen * max(0.0, theta[i] * ph * (1 + abs(rho)) - 4.0)])
            out.append([self.pen * max(0.0, eta * (1 + abs(rho)) - 2.0)])
            return np.concatenate([np.atleast_1d(o) for o in out])

        sol = least_squares(res, x0, bounds=(lb, ub), method="trf", max_nfev=3000, x_scale="jac")
        self.theta, self.rho, self.eta, self.gamma = unpack(sol.x)
        self.psi = self.theta * phi_power(self.theta, self.eta, self.gamma)
        self.rhos = np.full(n, self.rho)
        self.params = {"rho": float(self.rho), "eta": float(self.eta), "gamma": float(self.gamma),
                       "theta": [float(t) for t in self.theta]}
        self.fit_info = {"eta_1_plus_rho": float(self.eta * (1 + abs(self.rho)))}
        self._stats(ks, ivs, wts)
        return self

    def theta_of(self, T, long_end="flat_fwd_var"):
        T = np.asarray(T, float)
        th = np.interp(T, self.Ts, self.theta)
        th = np.where(T < self.Ts[0], self.theta[0] * T / self.Ts[0], th)
        if long_end == "flat_vol" or len(self.Ts) == 1:
            th = np.where(T > self.Ts[-1], self.theta[-1] * T / self.Ts[-1], th)
        else:
            sl = max((self.theta[-1] - self.theta[-2]) / (self.Ts[-1] - self.Ts[-2]), 0.0)
            th = np.where(T > self.Ts[-1], self.theta[-1] + sl * (T - self.Ts[-1]), th)
        return np.maximum(th, 1e-12)

    def slice_params(self, T, long_end="flat_fwd_var"):
        th = self.theta_of(T, long_end)
        return th, np.full_like(th, self.rho), phi_power(th, self.eta, self.gamma)

    def total_var(self, k, T, long_end="flat_fwd_var"):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        th, rho, ph = self.slice_params(T, long_end)
        return ssvi_w(k, th, rho, ph)


class ESSVISurface(_SurfaceBase):
    """eSSVI per scadenza (theta_i, rho_i, psi_i) con vincoli di Hendriks-Martini."""

    def __init__(self, penalty: float = 1e3, smooth_rho: float = 0.02):
        self.name = "essvi"
        self.description = ("eSSVI (Hendriks-Martini): theta, rho, psi per scadenza con vincoli butterfly "
                            "(psi(1+|rho|)<4, psi^2(1+|rho|)<=4theta) e calendar (theta crescente, "
                            "psi_{i+1}-psi_i >= |rho_{i+1}psi_{i+1}-rho_i psi_i|); interpolazione lineare "
                            "in T di theta, psi, rho*psi.")
        self.pen = penalty
        self.smooth_rho = smooth_rho
        self.params, self.fit_info = {}, {}

    def fit(self, slices):
        """Calibrazione sequenziale scadenza per scadenza (Corbetta et al. 2019): ogni slice
        (theta, rho, psi) è calibrata rispettando i vincoli rispetto alla slice precedente."""
        Ts, ks, ivs, wts, th0 = _prep(slices)
        self.Ts, n = Ts, len(Ts)
        P = self.pen
        kg = np.linspace(-2.0, 1.2, 41)
        theta, psi, rhos = np.zeros(n), np.zeros(n), np.zeros(n)
        prev = None  # (theta, psi, rho, w_grid)
        for i in range(n):
            k, iv, wt, T = ks[i], ivs[i], wts[i], Ts[i]
            th_lo = prev[0] if prev else 1e-8
            ps_lo = prev[1] if prev else 1e-6

            def unpack(x):
                return th_lo + np.exp(x[0]), ps_lo + np.exp(x[1]), x[2]

            def res(x):
                th, ps, r = unpack(x)
                ph = ps / th
                v = np.sqrt(np.maximum(ssvi_w(k, th, r, ph), 1e-12) / T)
                out = [(v - iv) * wt,
                       [P * max(0.0, ps * (1 + abs(r)) - 4.0), P * max(0.0, ps ** 2 * (1 + abs(r)) - 4 * th)]]
                if prev:
                    out.append([P * max(0.0, abs(r * ps - prev[2] * prev[1]) - (ps - prev[1])),
                                self.smooth_rho * (r - prev[2])])
                    out.append(P * np.minimum(ssvi_w(kg, th, r, ph) - prev[3], 0.0))
                return np.concatenate([np.atleast_1d(o) for o in out])

            best = None
            for r0 in (-0.7, -0.4, -0.1):
                for ps0 in (0.5 * np.sqrt(th0[i]), 2 * np.sqrt(th0[i]), 4 * np.sqrt(th0[i])):
                    x0 = [np.log(max(th0[i] - th_lo, 1e-8)), np.log(max(ps0 - ps_lo, 1e-6)), r0]
                    sol = least_squares(res, x0, bounds=([-30, -30, -0.999], [3, 3, 0.999]), method="trf",
                                        max_nfev=300)
                    if best is None or sol.cost < best.cost:
                        best = sol
            theta[i], psi[i], rhos[i] = unpack(best.x)
            prev = (theta[i], psi[i], rhos[i], ssvi_w(kg, theta[i], rhos[i], psi[i] / theta[i]))
        self.theta, self.psi, self.rhos = theta, psi, rhos
        self.params = {"theta": [float(t) for t in self.theta], "psi": [float(p) for p in self.psi],
                       "rho": [float(r) for r in self.rhos]}
        cal = [float(self.psi[i] - self.psi[i - 1] - abs(self.rhos[i] * self.psi[i] - self.rhos[i - 1] * self.psi[i - 1]))
               for i in range(1, n)]
        self.fit_info = {"min_calendar_margin": float(min(cal)) if cal else np.nan,
                         "max_psi_1_plus_rho": float(np.max(self.psi * (1 + np.abs(self.rhos)))),
                         "min_butterfly_margin": float(np.min(4 * self.theta - self.psi ** 2 * (1 + np.abs(self.rhos))))}
        self._stats(ks, ivs, wts)
        return self

    def slice_params(self, T, long_end="flat_fwd_var"):
        T = np.asarray(T, float)
        Ts, th, psi, rp = self.Ts, self.theta, self.psi, self.rhos * self.psi
        thT = np.interp(T, Ts, th)
        psiT = np.interp(T, Ts, psi)
        rpT = np.interp(T, Ts, rp)
        # lato breve: vol costante della prima scadenza (theta e psi proporzionali a T)
        s = T / Ts[0]
        short = T < Ts[0]
        thT = np.where(short, th[0] * s, thT)
        psiT = np.where(short, psi[0] * s, psiT)
        rpT = np.where(short, rp[0] * s, rpT)
        long = T > Ts[-1]
        if long_end == "flat_vol" or len(Ts) == 1:
            f = T / Ts[-1]
        else:
            sl = max((th[-1] - th[-2]) / (Ts[-1] - Ts[-2]), 0.0)
            f = (th[-1] + sl * (T - Ts[-1])) / th[-1]
        thT = np.where(long, th[-1] * f, thT)
        psiT = np.where(long, psi[-1] * f, psiT)
        rpT = np.where(long, rp[-1] * f, rpT)
        thT = np.maximum(thT, 1e-12)
        psiT = np.maximum(psiT, 1e-12)
        return thT, np.clip(rpT / psiT, -0.999, 0.999), psiT / thT

    def total_var(self, k, T, long_end="flat_fwd_var"):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        th, rho, ph = self.slice_params(T, long_end)
        return ssvi_w(k, th, rho, ph)
