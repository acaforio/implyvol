"""Interfaccia comune dei modelli di smile (per singola scadenza).

Tutti i modelli lavorano in log-moneyness forward k = ln(K/F) e varianza totale
w(k) = sigma(k)^2 * T, che è la variabile "naturale" per l'interpolazione in
tempo e per i controlli di non-arbitraggio.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class SliceModel(ABC):
    name: str = "base"
    description: str = ""
    arbitrage_free_by_construction: bool = False

    def __init__(self):
        self.T: float | None = None
        self.F: float | None = None
        self.params: dict = {}
        self.k_range: tuple[float, float] = (np.nan, np.nan)
        self.fit_info: dict = {}

    @abstractmethod
    def fit(self, k: np.ndarray, iv: np.ndarray, T: float, weights: np.ndarray | None = None,
            F: float | None = None) -> "SliceModel":
        ...

    @abstractmethod
    def total_var(self, k) -> np.ndarray:
        """Varianza totale con l'estrapolazione 'naturale' del modello."""

    def vol(self, k) -> np.ndarray:
        return np.sqrt(np.maximum(self.total_var(k), 1e-12) / self.T)

    def _finalize(self, k, iv, weights):
        self.k_range = (float(np.min(k)), float(np.max(k)))
        fit_iv = self.vol(k)
        err = fit_iv - iv
        w = np.ones_like(iv) if weights is None else weights
        self.fit_info = {
            "n": int(len(k)),
            "rmse_vol": float(np.sqrt(np.mean(err ** 2))),
            "wrmse_vol": float(np.sqrt(np.sum(w * err ** 2) / np.sum(w))),
            "max_abs_err_vol": float(np.max(np.abs(err))),
        }
        return self


def norm_weights(weights, n):
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, float)
    w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
    if w.sum() == 0:
        return np.ones(n)
    return w / w.mean()
