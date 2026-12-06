"""(4) SVI raw (Gatheral 2004) per scadenza, con calibrazione quasi-esplicita
(Zeliade 2009) e vincoli di non-arbitraggio.

w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + sigma^2) )

Parametri: a livello, b pendenza delle ali, rho asimmetria (skew), m traslazione,
sigma curvatura ATM. Ali asintoticamente lineari in k (coerente con la formula
dei momenti di Lee: pendenze b(1±rho) <= 2).

Calibrazione quasi-esplicita: fissati (m, sigma), con y=(k-m)/sigma il modello è
lineare in (a, d, c) = (a, rho b sigma, b sigma):  w = a + d y + c sqrt(y^2+1),
con il dominio ammissibile 0<=c<=4sigma, |d|<=c, |d|<=4sigma-c, 0<=a<=max(w).
Il problema interno (QP piccolo) si risolve con SLSQP; quello esterno su (m, sigma)
con Nelder-Mead multi-start. Infine un "polish" sui 5 parametri penalizza
l'arbitraggio butterfly (g(k) di Durrleman < 0) su una griglia ampia.

Superficie senza arbitraggio (metodo 'svi_af', Gatheral-Jacquier 2014, §5): le scadenze si calibrano dalla più
breve alla più lunga e ognuna è vincolata a stare sopra la precedente (calendar, w_i(k) >= w_{i-1}(k)) dove almeno
una delle due ha dati (quotato ± DATA_MARGIN). Fuori da quella fascia, dove entrambe estrapolano, il calendar è
garantito dall'inviluppo crescente in T applicato da VolSurface: imporlo nel fit fino a |k| = 3 costringeva i 5
parametri SVI a deformare il centro dello smile, dove ci sono i dati.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, minimize

from .base import SliceModel, norm_weights

CAL_EPS = 1e-6         # varianza forward minima (per anno) richiesta tra due scadenze consecutive
DATA_MARGIN = 0.1      # margine in k attorno al quotato delle due scadenze su cui si impone il calendar


def svi_raw(k, a, b, rho, m, sigma):
    k = np.asarray(k, float)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def svi_derivs(k, a, b, rho, m, sigma):
    k = np.asarray(k, float)
    x = k - m
    r = np.sqrt(x * x + sigma * sigma)
    w = a + b * (rho * x + r)
    w1 = b * (rho + x / r)
    w2 = b * sigma * sigma / r ** 3
    return w, w1, w2


def durrleman_g(w, w1, w2, k):
    """Funzione g(k) di Durrleman: densità risk-neutral >= 0  <=>  g(k) >= 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


class SVISmile(SliceModel):
    arbitrage_free_by_construction = True  # vincoli imposti nel fit (verificati a posteriori)

    def __init__(self, butterfly_penalty: float = 1e3, calendar_penalty: float = 1e3, grid_points: int = 61,
                 g_margin: float = 0.0):
        """grid_points: punti della griglia su cui si penalizza il butterfly (g di Durrleman < 0); 'svi_af' usa una
        griglia più fitta (161) per non lasciare violazioni tra un punto e l'altro.
        g_margin: si penalizza g < g_margin invece di g < 0, un margine di sicurezza (la penalità quadratica pesa
        poco quando g è appena negativo e l'ottimizzatore lo tollererebbe)."""
        super().__init__()
        self.name = "svi"
        self.description = ("SVI raw di Gatheral per scadenza, calibrazione quasi-esplicita Zeliade con "
                            "vincoli; penalità sull'arbitraggio butterfly (g di Durrleman). Ali lineari in "
                            "varianza totale coerenti con Lee.")
        self.pen = butterfly_penalty
        self.cal_pen = calendar_penalty
        self.grid_points = grid_points
        self.g_margin = g_margin

    # -- problema interno lineare vincolato (Zeliade)
    @staticmethod
    def _inner(y, w, wt, sigma, wmax, exact: bool = False):
        A = np.column_stack([np.ones_like(y), y, np.sqrt(y * y + 1)])
        W = np.sqrt(wt)
        Aw, bw = A * W[:, None], w * W
        x0, *_ = np.linalg.lstsq(Aw, bw, rcond=None)
        feasible = (x0[2] >= abs(x0[1])) and (abs(x0[1]) <= 4 * sigma - x0[2]) and 0 <= x0[0] <= wmax
        if feasible:
            x = x0
        elif not exact:
            # proiezione rapida nel dominio ammissibile (usata nella ricerca esterna)
            c = np.clip(x0[2], 0.0, 4 * sigma)
            d = np.clip(x0[1], -min(c, 4 * sigma - c), min(c, 4 * sigma - c))
            a = np.clip(np.average(w - d * y - c * np.sqrt(y * y + 1), weights=wt), 0.0, wmax)
            x = np.array([a, d, c])
        else:
            cons = [
                {"type": "ineq", "fun": lambda x: x[2] - x[1]},
                {"type": "ineq", "fun": lambda x: x[2] + x[1]},
                {"type": "ineq", "fun": lambda x: 4 * sigma - x[2] - x[1]},
                {"type": "ineq", "fun": lambda x: 4 * sigma - x[2] + x[1]},
            ]
            f = lambda x: np.sum((Aw @ x - bw) ** 2)
            g = lambda x: 2 * Aw.T @ (Aw @ x - bw)
            x0c = np.array([np.clip(x0[0], 0, wmax), 0.0, min(max(x0[2], 0.0), 2 * sigma)])
            r = minimize(f, x0c, jac=g, method="SLSQP", bounds=[(0.0, wmax), (None, None), (0.0, 4 * sigma)],
                         constraints=cons, options={"maxiter": 200, "ftol": 1e-14})
            x = r.x
        return x, float(np.sum((Aw @ x - bw) ** 2))

    def fit(self, k, iv, T, weights=None, F=None, prev: "SVISmile | None" = None):
        """prev: scadenza precedente già calibrata (metodo 'svi_af'): si aggiunge il vincolo di calendar
        w(k) >= w_prev(k) dove almeno una delle due scadenze ha dati."""
        k = np.asarray(k, float)
        iv = np.asarray(iv, float)
        w = iv ** 2 * T
        wt = norm_weights(weights, len(k))
        wmax = float(w.max())
        self.T, self.F = T, F

        def outer(p):
            m, ls = p
            s = np.exp(ls)
            x, obj = self._inner((k - m) / s, w, wt, s, wmax)
            return obj

        # ricerca esterna su (m, sigma): griglia grossolana + Nelder-Mead dai migliori
        kspan = max(k.max() - k.min(), 0.2)
        cand = []
        for m0 in np.linspace(k.min(), k.max(), 7):
            for s0 in (0.02, 0.06, 0.15, 0.35):
                p = [m0, np.log(s0 * kspan)]
                cand.append((outer(p), p))
        cand.sort(key=lambda t: t[0])
        best = None
        for _, p in cand[:3]:
            r = minimize(outer, p, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-15, "maxiter": 300})
            if best is None or r.fun < best.fun:
                best = r
        m, s = best.x[0], float(np.exp(best.x[1]))
        (a, d, c), _ = self._inner((k - m) / s, w, wt, s, wmax, exact=True)
        b = c / s
        rho = d / c if c > 1e-12 else 0.0
        p0 = np.array([a, b, np.clip(rho, -0.999, 0.999), m, s])

        # polish con penalità butterfly e vincoli di Lee/positività (+ calendar verso la precedente)
        kg = np.linspace(min(k.min() - 1.0, -2.0), max(k.max() + 1.0, 1.5), self.grid_points)
        sw = np.sqrt(wt)
        if prev is not None:
            lo = min(k.min(), prev.k_range[0]) - DATA_MARGIN
            hi = max(k.max(), prev.k_range[1]) + DATA_MARGIN
            kc = np.linspace(lo, hi, 161)
            w_floor = prev.total_var(kc) + CAL_EPS * max(T - prev.T, 0.0)

        def res(p):
            a_, b_, r_, m_, s_ = p
            fit = svi_raw(k, *p)
            out = [(fit - w) * sw / max(T, 1e-4)]
            ww, w1, w2 = svi_derivs(kg, *p)
            g = durrleman_g(np.maximum(ww, 1e-12), w1, w2, kg)
            out.append(self.pen * np.minimum(g - self.g_margin, 0.0) * 1e-2)
            out.append([self.pen * max(0.0, b_ * (1 + abs(r_)) - 2.0)])            # Lee
            out.append([self.pen * max(0.0, -(a_ + b_ * s_ * np.sqrt(1 - r_ ** 2)))])  # w_min >= 0
            if prev is not None:                                                   # calendar
                out.append(self.cal_pen * np.minimum(svi_raw(kc, *p) - w_floor, 0.0) / max(T, 1e-4))
            return np.concatenate([np.atleast_1d(o) for o in out])

        lb = [-wmax, 1e-6, -0.999, k.min() - 1.0, 1e-4]
        ub = [wmax, 2.0, 0.999, k.max() + 1.0, 5.0]
        starts = [np.clip(p0, np.array(lb) + 1e-9, np.array(ub) - 1e-9)]
        if prev is not None:
            # seconda partenza: la fetta precedente alzata del salto di varianza ATM (rispetta il calendar)
            pp = np.array(prev.p, float).copy()
            pp[0] += max(float(np.interp(0.0, np.sort(k), w[np.argsort(k)])) - float(prev.total_var(0.0)), 0.0)
            starts.append(np.clip(pp, np.array(lb) + 1e-9, np.array(ub) - 1e-9))
        best = None
        for s0 in starts:
            try:
                sol = least_squares(res, s0, bounds=(lb, ub), method="trf", max_nfev=400 if prev is None else 800)
            except ValueError:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
        p = best.x if best is not None else starts[0]
        self.p = p
        self.params = dict(zip(["a", "b", "rho", "m", "sigma"], map(float, p)))
        ww, w1, w2 = svi_derivs(kg, *p)
        self.fit_info_extra = {"min_g": float(np.nanmin(durrleman_g(ww, w1, w2, kg)))}
        if prev is not None:
            self.fit_info_extra["min_calendar_dw"] = float(np.min(svi_raw(kc, *p) - prev.total_var(kc)))
        self.k_range = (float(k.min()), float(k.max()))
        self._finalize(k, iv, wt)
        self.fit_info.update(self.fit_info_extra)
        return self

    def total_var(self, k):
        return np.maximum(svi_raw(k, *self.p), 1e-10)
