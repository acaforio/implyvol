"""Costruzione dei punti di volatilità implicita dalla catena di settlement.

Prassi di mercato:
- si usano le opzioni OTM rispetto al forward (put per K<F, call per K>=F): hanno
  solo valore temporale e quindi la vol implicita è più stabile e meno sensibile
  agli errori sul forward/DF;
- si scartano i prezzi troppo vicini al tick (con 0.1 punti di tick un prezzo di
  0.2 ha un errore relativo del 25%: la vol implicita sarebbe rumore);
- si scartano prezzi fuori dai limiti di non-arbitraggio (vol non definita);
- ogni punto riceve un peso = vega × fattore di liquidità (OI/volume).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from . import black
from .data.eurex import expiry_time


@dataclass
class QuoteFilters:
    min_price_ticks: float = 5.0     # prezzo minimo = n * tick
    otm_only: bool = True
    min_vega: float = 0.05           # vega minima (punti indice per 1 punto di vol)
    k_range: tuple = (-1.2, 0.8)     # log-moneyness ammessa
    min_T: float = 7 / 365           # esclude scadenze troppo vicine (rumore di fine vita)


def build_iv_points(chain: pd.DataFrame, fwd: pd.DataFrame, busdate: date, tick: float = 0.1,
                    filters: QuoteFilters | None = None, spot: float | None = None) -> pd.DataFrame:
    flt = filters or QuoteFilters()
    fw = fwd.set_index("expiry")
    df = chain.copy()
    df = df[df["settle"] > 0].copy()
    df["T"] = [expiry_time(busdate, e) for e in df["expiry"]]
    df["F"] = df["expiry"].map(fw["F"])
    df["DF"] = df["expiry"].map(fw["DF"])
    df["k"] = np.log(df["strike"] / df["F"])
    df["moneyness"] = df["strike"] / df["F"]
    if spot:
        df["moneyness_spot"] = df["strike"] / spot
    df["iv"] = black.implied_vol(df["settle"].to_numpy(), df["F"].to_numpy(), df["strike"].to_numpy(),
                                 df["T"].to_numpy(), df["DF"].to_numpy(), df["cp"].to_numpy())
    df["vega"] = black.vega_raw(df["F"].to_numpy(), df["strike"].to_numpy(), df["T"].to_numpy(),
                                np.nan_to_num(df["iv"].to_numpy(), nan=0.2), df["DF"].to_numpy()) / 100.0
    df["otm"] = np.where(df["cp"] == "C", df["strike"] >= df["F"], df["strike"] < df["F"])

    reason = np.full(len(df), "", dtype=object)
    reason[df["iv"].isna().to_numpy()] = "vol non definita (prezzo fuori limiti)"
    small = (df["settle"] < flt.min_price_ticks * tick).to_numpy()
    reason[(reason == "") & small] = f"prezzo < {flt.min_price_ticks:g} tick"
    if flt.otm_only:
        reason[(reason == "") & ~df["otm"].to_numpy()] = "ITM (si usa l'OTM)"
    reason[(reason == "") & (df["vega"] < flt.min_vega).to_numpy()] = "vega troppo bassa"
    kr = ((df["k"] < flt.k_range[0]) | (df["k"] > flt.k_range[1])).to_numpy()
    reason[(reason == "") & kr] = "fuori range di moneyness"
    reason[(reason == "") & (df["T"] < flt.min_T).to_numpy()] = "scadenza troppo vicina"
    df["reason"] = reason
    df["used"] = df["reason"] == ""

    liq = 1.0 + 0.5 * (df["open_interest"] > 0) + 0.5 * (df["volume"] > 0)
    df["liquidity"] = np.select([df["volume"] > 0, df["open_interest"] > 0], ["scambiato", "con OI"], "solo settlement")
    df["weight"] = df["vega"].clip(lower=0) * liq
    df["total_var"] = df["iv"] ** 2 * df["T"]
    return df.reset_index(drop=True)


def call_put_iv_gap(points: pd.DataFrame) -> pd.DataFrame:
    """Differenza IV call-put sullo stesso strike: misura di coerenza forward/DF (dovrebbe essere ~0)."""
    p = points.pivot_table(index=["expiry", "strike"], columns="cp", values="iv")
    if "C" in p and "P" in p:
        p["gap"] = p["C"] - p["P"]
    return p.reset_index()
