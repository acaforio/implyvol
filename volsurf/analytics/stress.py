"""Scenari di stress della superficie e dello spot."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import black
from ..surface import tenor_to_years

DEFINITION = """**Scenari di stress.** La superficie viene deformata con shock in punti di volatilità:
- **parallelo**: *additivo* (Δσ uguale ovunque) oppure *proporzionale* (σ' = σ·(1 + Δ/σ_ATM,1Y): stessa variazione
  ATM a 1 anno ma in proporzione al livello di ogni punto; preserva esattamente l'assenza di calendar arbitrage
  perché moltiplica tutta la varianza totale per lo stesso fattore). Uno shock additivo negativo su una term
  structure localmente decrescente può invertire la varianza totale tra scadenze vicine (calendar arbitrage);
- **skew (rotazione)** in moneyness standardizzata x = k/√T: Δσ = s·tanh(x/ln 0,9)/tanh(1): +s punti al 90% di
  moneyness sulla scadenza 1 anno, meno sulle scadenze lunghe (dove lo skew in vol è naturalmente più piatto),
  limitato a ±1,3·s sulle ali (uno shock lineare illimitato porterebbe le vol delle ali a zero);
- **term structure**: Δσ(T) = t·√(0,25/T) (limitato a 3t): shock pieno a 3 mesi che decade con la radice
  della maturity (le vol brevi si muovono di più);
- **spot**: l'indice si muove di x%; con *sticky strike* la vol di ogni strike resta invariata, con *sticky
  moneyness* lo smile si sposta con il forward (la vol di uno strike fisso cambia lungo lo skew).
- **storico**: si applica la variazione osservata tra due date (Δvol per tenor×moneyness e Δ spot).
L'effetto è misurato come Δvol e Δprezzo (punti indice e valuta per contratto) su una griglia di opzioni;
dopo lo shock si ricontrolla l'assenza di arbitraggio (uno shock troppo forte sullo skew può generarne)."""


@dataclass
class Scenario:
    name: str = "custom"
    parallel: float = 0.0       # punti di vol
    skew: float = 0.0           # punti di vol al 90%
    term: float = 0.0           # punti di vol a 3M
    spot_pct: float = 0.0       # variazione % dell'indice
    regime: str = "sticky_moneyness"  # | sticky_strike
    hist_delta: object = None   # callable(k, T) -> Δvol in punti
    parallel_mode: str = "additivo"  # | proporzionale


PRESETS = {
    "Crollo (−20%, vol +10, skew +3)": Scenario("crollo", 10, 3, 4, -20, "sticky_strike"),
    "Correzione (−10%, vol +5)": Scenario("correzione", 5, 1.5, 2, -10, "sticky_strike"),
    "Rally (+10%, vol −3 proporzionale)": Scenario("rally", -3, -0.5, -1, 10, "sticky_moneyness",
                                                   parallel_mode="proporzionale"),
    "Vol +5 parallelo": Scenario("vol+5", 5),
    "Skew +3": Scenario("skew+3", 0, 3),
    "Term structure: breve +5": Scenario("term+5", 0, 0, 5),
}


class ShockedSurface:
    """Wrapper della VolSurface con shock applicati (stessa interfaccia per prezzi e controlli)."""

    def __init__(self, base, sc: Scenario):
        self.base = base
        self.sc = sc
        self.shift = 1 + sc.spot_pct / 100.0
        self.curve = _ShiftedCurve(base.curve, self.shift)
        self.spot = base.spot * self.shift if base.spot else None
        self.atm_ref = float(base.vol_k(0.0, 1.0))

    def __getattr__(self, name):
        return getattr(self.base, name)

    def dvol(self, k, T):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        x = k / np.sqrt(np.maximum(T, 1e-4))
        d = self.sc.skew * np.tanh(x / np.log(0.9)) / np.tanh(1.0)
        d = d + self.sc.term * np.minimum(np.sqrt(0.25 / np.maximum(T, 1e-4)), 3)
        if self.sc.parallel_mode != "proporzionale":
            d = d + self.sc.parallel
        if self.sc.hist_delta is not None:
            d = d + self.sc.hist_delta(k, T)
        return d / 100.0

    def vol_k(self, k, T):
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        if self.sc.regime == "sticky_strike":
            k0 = k + np.log(self.shift)  # stesso strike assoluto: k rispetto al vecchio forward
        else:
            k0 = k
        v = self.base.vol_k(k0, T)
        if self.sc.parallel_mode == "proporzionale":
            v = v * max(1 + self.sc.parallel / 100.0 / self.atm_ref, 0.05)
        return np.maximum(v + self.dvol(k, T), 0.005)

    def total_var(self, k, T):
        T = np.asarray(T, float)
        return self.vol_k(k, T) ** 2 * T

    def strike_of(self, T, strike=None, moneyness=None, base=None):
        base = base or self.base.settings.moneyness_base
        F = float(self.curve.forward(T))
        if strike is not None:
            return np.asarray(strike, float), F
        ref = F if base == "forward" or not self.spot else self.spot
        return np.asarray(moneyness, float) * ref, F


class _ShiftedCurve:
    def __init__(self, c, s):
        self.c, self.s = c, s

    def forward(self, T):
        return self.c.forward(T) * self.s

    def df(self, T):
        return self.c.df(T)

    def rate(self, T):
        return self.c.rate(T)


def hist_delta_from(vsA, vsB):
    """Shock storico: Δvol(k, T) = vol_B(k,T) − vol_A(k,T) (in punti)."""
    return lambda k, T: (vsB.vol_k(k, T) - vsA.vol_k(k, T)) * 100


def run(vs, sc: Scenario, tenors=None, mny=None, multiplier=10.0) -> dict:
    tenors = tenors or ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y"]
    mny = np.asarray(mny if mny is not None else [0.8, 0.9, 1.0, 1.1, 1.2], float)
    sh = ShockedSurface(vs, sc)
    dv, dpc, dpp = [], [], []
    for t in tenors:
        T = tenor_to_years(t)
        F0 = float(vs.curve.forward(T))
        DF = float(vs.curve.df(T))
        K = mny * F0                      # strike fissati sul forward di oggi
        v0 = vs.vol_k(np.log(K / F0), np.full_like(K, T))
        F1 = float(sh.curve.forward(T))
        v1 = sh.vol_k(np.log(K / F1), np.full_like(K, T))
        dv.append((v1 - v0) * 100)
        dpc.append(black.price(F1, K, T, v1, DF, "C") - black.price(F0, K, T, v0, DF, "C"))
        dpp.append(black.price(F1, K, T, v1, DF, "P") - black.price(F0, K, T, v0, DF, "P"))
    cols = [f"{m:.0%}" for m in mny]
    return {"shocked": sh, "ccy": getattr(vs, "currency", "EUR"),
            "dvol": pd.DataFrame(dv, index=tenors, columns=cols),
            "dcall": pd.DataFrame(dpc, index=tenors, columns=cols),
            "dput": pd.DataFrame(dpp, index=tenors, columns=cols),
            "dcall_cash": pd.DataFrame(dpc, index=tenors, columns=cols) * multiplier,
            "dput_cash": pd.DataFrame(dpp, index=tenors, columns=cols) * multiplier}


def explain(sc: Scenario, res: dict, arb_summary: dict | None = None) -> str:
    dv = res["dvol"]
    dp = res["dput_cash"]
    ccy = res.get("ccy", "EUR")
    lines = [f"Scenario **{sc.name}**: spot {sc.spot_pct:+.0f}% ({'sticky strike' if sc.regime == 'sticky_strike' else 'sticky moneyness'}), "
             f"vol parallela {sc.parallel:+.1f} ({sc.parallel_mode}), skew {sc.skew:+.1f}, term {sc.term:+.1f} punti."]
    lines.append(f"Variazione di vol sulla griglia (strike fissi): da {dv.min().min():+.1f} a {dv.max().max():+.1f} punti; "
                 f"ATM 1Y {dv.loc['1Y', '100%'] if '1Y' in dv.index and '100%' in dv.columns else float('nan'):+.1f} punti.")
    worst = dp.stack().idxmax()
    lines.append(f"La put che guadagna di più è {worst[0]} / {worst[1]}: {dp.loc[worst]:+,.0f} {ccy} per contratto; "
                 f"la call ATM 1Y varia di {res['dcall_cash'].loc['1Y', '100%'] if '1Y' in dv.index else float('nan'):+,.0f} {ccy}.")
    if sc.regime == "sticky_strike" and sc.spot_pct:
        lines.append("Con sticky strike, dopo un ribasso le opzioni ATM 'scivolano' su strike con vol più alta lungo lo "
                     "skew: la vol ATM sale anche senza shock di vol esplicito.")
    if sc.regime == "sticky_strike" and abs(sc.spot_pct) >= 10:
        lines.append("Nota: con movimenti ampi dello spot la dinamica sticky strike non garantisce l'assenza di "
                     "arbitraggio (le scadenze lunghe 'leggono' lo smile molto più in là nell'ala): eventuali violazioni "
                     "butterfly sulle scadenze lunghe sono un limite dell'ipotesi, non del modello di partenza.")
    if arb_summary is not None:
        n = arb_summary["butterfly_n"] + arb_summary["calendar_n"]
        lines.append("Dopo lo shock la superficie **resta priva di arbitraggio**." if n == 0 else
                     f"⚠️ Dopo lo shock compaiono {n} violazioni di arbitraggio: lo scenario è finanziariamente "
                     "incoerente in quei punti (ridurre lo shock di skew o usare uno shock proporzionale).")
    return "\n\n".join(lines)
