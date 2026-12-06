"""Volatilità realizzata vs implicita: cono di volatilità, premio per il rischio di varianza, beta spot-vol."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFINITION = """**Volatilità realizzata** close-to-close: σ_real = √(252/n · Σ r_t²) con r_t = ln(S_t/S_{t−1}),
su finestre di 10, 21, 63, 126, 252 giorni (≈ 2 settimane, 1, 3, 6, 12 mesi).
- **Cono di volatilità**: per ogni finestra, distribuzione storica (min, percentili, max) della vol realizzata;
  la vol implicita del tenor corrispondente collocata nel cono dice se le opzioni sono "care" o "a buon mercato"
  rispetto alla storia.
- **Premio per il rischio di varianza (VRP)**: vol implicita (ATM o var swap) − vol realizzata. È tipicamente
  positivo: chi vende volatilità chiede un premio per il rischio di crash.
- **Beta spot-vol**: regressione Δσ_ATM = α + β·r (variazione giornaliera della vol ATM sui rendimenti):
  β < 0 è la normale correlazione negativa tra indice e volatilità ("leverage effect").
- **Fonte spot**: file pubblico STOXX (ultimi ~3 mesi, accumulato in cache), chiusura del sottostante pubblicata da
  Eurex (per indici non STOXX, es. SMI) o storico caricato da CSV. Lo storico cresce con le date in cache."""

WINDOWS = {"10g": 10, "1M (21g)": 21, "3M (63g)": 63, "6M (126g)": 126, "1Y (252g)": 252}
WIN_TENOR = {"1M (21g)": "1M", "3M (63g)": "3M", "6M (126g)": "6M", "1Y (252g)": "1Y"}


def realized(spot: pd.Series) -> pd.DataFrame:
    r = np.log(spot).diff().dropna()
    out = {}
    for name, n in WINDOWS.items():
        if len(r) >= n:
            out[name] = np.sqrt((r ** 2).rolling(n).mean() * 252)
    return pd.DataFrame(out)


def cone(rv: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in rv.columns:
        s = rv[c].dropna()
        if s.empty:
            continue
        rows.append({"finestra": c, "n oss.": len(s), "min": s.min(), "10%": s.quantile(0.1), "25%": s.quantile(0.25),
                     "mediana": s.median(), "75%": s.quantile(0.75), "90%": s.quantile(0.9), "max": s.max(),
                     "attuale": s.iloc[-1]})
    return pd.DataFrame(rows).set_index("finestra") * 1 if rows else pd.DataFrame()


def vrp(cone_df: pd.DataFrame, implied: dict) -> pd.DataFrame:
    """implied: {"1M": (atm, varswap), ...} in decimali."""
    rows = []
    for w, t in WIN_TENOR.items():
        if w in cone_df.index and t in implied:
            atm, vs_ = implied[t]
            rv = cone_df.loc[w, "attuale"]
            pct = None
            rows.append({"tenor": t, "vol implicita ATM %": atm * 100, "var swap %": vs_ * 100,
                         "realizzata %": rv * 100, "VRP ATM (pti)": (atm - rv) * 100,
                         "VRP var swap (pti)": (vs_ - rv) * 100,
                         "posizione nel cono": _pct_in_cone(cone_df.loc[w], atm)})
    return pd.DataFrame(rows)


def _pct_in_cone(row, x):
    qs = [("min", 0), ("10%", 10), ("25%", 25), ("mediana", 50), ("75%", 75), ("90%", 90), ("max", 100)]
    vals = [row[k] for k, _ in qs]
    ps = [p for _, p in qs]
    if x <= vals[0]:
        return "sotto il minimo"
    if x >= vals[-1]:
        return "sopra il massimo"
    return f"~{np.interp(x, vals, ps):.0f}° percentile"


def spot_vol_beta(spot: pd.Series, atm_series: pd.Series) -> dict | None:
    df = pd.concat([np.log(spot).diff().rename("r"), atm_series.diff().rename("dvol")], axis=1).dropna()
    if len(df) < 8:
        return None
    X = np.column_stack([np.ones(len(df)), df["r"]])
    c, *_ = np.linalg.lstsq(X, df["dvol"], rcond=None)
    fit = X @ c
    r2 = 1 - np.sum((df["dvol"] - fit) ** 2) / np.sum((df["dvol"] - df["dvol"].mean()) ** 2)
    return {"beta": c[1], "alpha": c[0], "R2": r2, "n": len(df), "corr": df["r"].corr(df["dvol"]),
            "Δvol per −1% (pti)": -c[1] * 0.01 * 100}


def explain(cone_df, vrp_df, beta, n_spot: int, stick=None) -> str:
    lines = []
    if n_spot < 70:
        lines.append(f"⚠️ Storico spot di soli {n_spot} giorni: le finestre lunghe (6M, 1Y) non sono calcolabili e il "
                     "cono è poco rappresentativo. Caricare uno storico più lungo (CSV) per un'analisi robusta.")
    if not cone_df.empty:
        c = cone_df["attuale"] * 100
        lines.append("Vol realizzata attuale: " + ", ".join(f"{k} {v:.1f}%" for k, v in c.items()) + ".")
    if vrp_df is not None and not vrp_df.empty:
        v = vrp_df.set_index("tenor")
        lines.append("Premio per il rischio di varianza (implicita ATM − realizzata): "
                     + ", ".join(f"{t} {r['VRP ATM (pti)']:+.1f} pti ({r['posizione nel cono']})" for t, r in v.iterrows()) + ".")
        if (v["VRP ATM (pti)"] > 0).all():
            lines.append("Il VRP è positivo su tutti i tenor: le opzioni prezzano più volatilità di quella realizzata, "
                         "situazione normale (premio per il rischio di crash).")
        elif (v["VRP ATM (pti)"] < 0).any():
            lines.append("Su alcuni tenor la realizzata supera l'implicita: il mercato si è mosso più di quanto prezzato "
                         "(tipico dopo uno shock o con vol implicite 'compresse').")
    if beta:
        lines.append(f"Beta spot-vol (vol ATM 3M): {beta['beta']:.2f} (R² {beta['R2']:.2f}, {beta['n']} osservazioni): "
                     f"un calo dell'indice dell'1% si associa in media a {beta['Δvol per −1% (pti)']:+.2f} punti di vol "
                     f"({'correlazione negativa normale' if beta['beta'] < 0 else 'correlazione anomala positiva'}).")
    if stick is not None:
        lines.append(f"Rapporto di stickiness medio dello skew: {stick:.2f} (0 = sticky moneyness, 1 = sticky strike).")
    return "\n\n".join(lines)
