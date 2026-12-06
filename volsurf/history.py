"""Analisi delle variazioni della superficie tra due date o su una serie di date.

Il confronto è fatto a **maturity costante** (tenor 1M, 3M, ...) e **moneyness forward
costante**, perché le scadenze quotate "scorrono" nel tempo: confrontare la stessa
scadenza in due giorni diversi mescola l'effetto del tempo che passa (roll-down).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .surface import tenor_to_years

TENORS = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y"]
MNY = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2]

DEFINITION = """**Variazioni della superficie tra due date.** Si confrontano le superfici calibrate con lo stesso
metodo su una griglia a *tenor costante* (1M…5Y) e *moneyness forward costante* (K/F), in punti di volatilità.
Indicatori per tenor:
- **ATM**: σ(K=F);  **skew**: σ(90%) − σ(110%);  **curvatura**: [σ(90%)+σ(110%)]/2 − σ(100%);
- **term structure**: σ_ATM(1Y) − σ_ATM(3M);  **forward** e **dividendi impliciti** (PV);
- **scomposizione**: la variazione di ogni tenor è regredita su {1, k, k²} → componenti di *livello*, *inclinazione*, *curvatura*;
- **sticky strike vs sticky moneyness**: con Δln F la variazione del forward, se lo smile resta fermo sugli strike
  (sticky strike) la vol ATM si muove lungo lo skew: Δσ_ATM ≈ S·Δln F con S=∂σ/∂k (pendenza dello smile ATM);
  se resta fermo in moneyness (sticky moneyness) Δσ_ATM ≈ 0. Il **rapporto di stickiness** R = Δσ_ATM / (S·Δln F)
  vale ~1 per sticky strike, ~0 per sticky moneyness, ~2 per dinamica "local vol" (sticky implied tree)."""


def tenor_grid(vs, tenors=None, mny=None) -> pd.DataFrame:
    tenors = tenors or TENORS
    mny = np.asarray(mny or MNY, float)
    k = np.log(mny)
    rows = [vs.vol_k(k, np.full_like(k, tenor_to_years(t))) for t in tenors]
    return pd.DataFrame(rows, index=tenors, columns=[f"{m:.0%}" for m in mny])


def indicators(vs, tenors=None) -> pd.DataFrame:
    tenors = tenors or TENORS
    out = []
    for t in tenors:
        T = tenor_to_years(t)
        v = {m: float(vs.vol_k(np.log(m), T)) for m in (0.9, 1.0, 1.1)}
        h = 0.01
        slope = float((vs.vol_k(h, T) - vs.vol_k(-h, T)) / (2 * h))
        F = float(vs.curve.forward(T))
        out.append({"tenor": t, "T": T, "atm": v[1.0], "skew_90_110": v[0.9] - v[1.1],
                    "curvatura": (v[0.9] + v[1.1]) / 2 - v[1.0], "pendenza_dsigma_dk": slope, "forward": F,
                    "div_pv": (vs.spot - float(vs.curve.df(T)) * F) if vs.spot else np.nan})
    df = pd.DataFrame(out).set_index("tenor")
    if "1Y" in df.index and "3M" in df.index:
        df.attrs["term_1Y_3M"] = df.loc["1Y", "atm"] - df.loc["3M", "atm"]
    return df


def compare(vsA, vsB, tenors=None, mny=None) -> dict:
    """Confronto A (data iniziale) -> B (data finale)."""
    tenors = tenors or TENORS
    gA, gB = tenor_grid(vsA, tenors, mny), tenor_grid(vsB, tenors, mny)
    dgrid = (gB - gA) * 100
    iA, iB = indicators(vsA, tenors), indicators(vsB, tenors)
    d = pd.DataFrame({
        "ATM A %": iA["atm"] * 100, "ATM B %": iB["atm"] * 100, "Δ ATM (pti)": (iB["atm"] - iA["atm"]) * 100,
        "Δ skew 90-110 (pti)": (iB["skew_90_110"] - iA["skew_90_110"]) * 100,
        "Δ curvatura (pti)": (iB["curvatura"] - iA["curvatura"]) * 100,
        "Δ forward": iB["forward"] - iA["forward"], "Δ ln F %": np.log(iB["forward"] / iA["forward"]) * 100,
        "Δ PV dividendi": iB["div_pv"] - iA["div_pv"],
    })
    # scomposizione livello / inclinazione / curvatura
    k = np.log(np.asarray(mny or MNY, float))
    X = np.column_stack([np.ones_like(k), k, k * k])
    comp = []
    for t in tenors:
        c, *_ = np.linalg.lstsq(X, dgrid.loc[t].to_numpy(), rcond=None)
        fit = X @ c
        ss = np.sum((dgrid.loc[t].to_numpy() - dgrid.loc[t].mean()) ** 2)
        comp.append({"tenor": t, "livello (pti)": c[0], "inclinazione (pti per unità di k)": c[1],
                     "curvatura (pti per k²)": c[2],
                     "R²": 1 - np.sum((dgrid.loc[t].to_numpy() - fit) ** 2) / ss if ss > 1e-12 else 1.0})
    comp = pd.DataFrame(comp).set_index("tenor")
    # sticky strike vs sticky moneyness
    st = []
    for t in tenors:
        T = tenor_to_years(t)
        FA, FB = float(vsA.curve.forward(T)), float(vsB.curve.forward(T))
        dlnF = np.log(FB / FA)
        S = iA.loc[t, "pendenza_dsigma_dk"]
        d_atm = iB.loc[t, "atm"] - iA.loc[t, "atm"]
        # vol allo stesso strike assoluto K=F_A
        same_strike = float(vsB.vol_k(np.log(FA / FB), T)) - float(vsA.vol_k(0.0, T))
        # sticky strike: sigma_B(K=F_B) = sigma_A(K=F_B) = sigma_A(k=dlnF) ≈ sigma_ATM_A + S*dlnF
        pred_ss = S * dlnF
        R = d_atm / pred_ss if abs(pred_ss) > 1e-5 else np.nan
        st.append({"tenor": t, "Δ ln F %": dlnF * 100, "Δ vol stesso strike (pti)": same_strike * 100,
                   "Δ vol stessa moneyness (pti)": d_atm * 100,
                   "Δ ATM previsto sticky strike (pti)": pred_ss * 100, "rapporto R": R})
    st = pd.DataFrame(st).set_index("tenor")
    return {"grid_A": gA * 100, "grid_B": gB * 100, "delta_grid": dgrid, "indicators": d,
            "components": comp, "stickiness": st,
            "term_A": iA.attrs.get("term_1Y_3M"), "term_B": iB.attrs.get("term_1Y_3M")}


def explain_compare(res: dict, dateA: date, dateB: date) -> str:
    d = res["indicators"]
    dg = res["delta_grid"]
    lines = []
    mean = dg.to_numpy().mean()
    big = dg.abs().stack().idxmax()
    lines.append(f"Dal {dateA} al {dateB} la superficie si è mossa in media di **{mean:+.2f} punti di vol**; "
                 f"la variazione più ampia è a {big[0]} / {big[1]} ({dg.loc[big]:+.2f} pti).")
    atm = d["Δ ATM (pti)"]
    if (atm > 0).all() or (atm < 0).all():
        lines.append(f"La vol ATM si è mossa nella **stessa direzione su tutti i tenor** "
                     f"({'rialzo' if atm.mean() > 0 else 'ribasso'}), "
                     f"più sul {'breve' if abs(atm.iloc[0]) > abs(atm.iloc[-1]) else 'lungo'} termine "
                     f"({atm.iloc[0]:+.2f} pti su {atm.index[0]} contro {atm.iloc[-1]:+.2f} su {atm.index[-1]}).")
    else:
        lines.append("La vol ATM si è mossa in direzioni diverse tra breve e lungo termine (rotazione della term structure).")
    sk = d["Δ skew 90-110 (pti)"]
    lines.append(f"Lo skew 90-110 è variato tra {sk.min():+.2f} e {sk.max():+.2f} pti "
                 f"({'più ripido' if sk.mean() > 0.05 else 'più piatto' if sk.mean() < -0.05 else 'sostanzialmente invariato'}).")
    if res.get("term_A") is not None and res.get("term_B") is not None:
        lines.append(f"Term structure 1Y−3M: da {res['term_A'] * 100:+.2f} a {res['term_B'] * 100:+.2f} pti.")
    comp = res["components"]
    dom = comp[["livello (pti)"]].abs().mean().iloc[0]
    lines.append(f"Scomposizione: la componente di **livello** media è {comp['livello (pti)'].mean():+.2f} pti; "
                 f"l'inclinazione media {comp['inclinazione (pti per unità di k)'].mean():+.2f} pti per unità di k. "
                 + ("Il movimento è soprattutto uno spostamento parallelo." if dom > 2 * abs(comp['inclinazione (pti per unità di k)'].mean()) * 0.1
                    else "Il movimento ha una forte componente di rotazione dello smile."))
    st = res["stickiness"]["rapporto R"].dropna()
    dlnf = res["stickiness"]["Δ ln F %"].abs().mean()
    if dlnf < 0.3 or st.empty:
        lines.append("Il forward si è mosso poco: il rapporto di stickiness non è significativo.")
    else:
        r = st.median()
        regime = ("**sticky moneyness** (lo smile si sposta con il sottostante)" if abs(r) < 0.5 else
                  "**sticky strike** (lo smile resta fermo sugli strike)" if r < 1.5 else
                  "**più che sticky strike** (dinamica tipo vol locale / mercato in stress)")
        lines.append(f"Rapporto di stickiness mediano R={r:.2f}: dinamica {regime}.")
    fw = d["Δ forward"]
    lines.append(f"Forward: variazione tra {fw.min():+.1f} e {fw.max():+.1f} punti indice"
                 + (f"; PV dividendi tra {d['Δ PV dividendi'].min():+.1f} e {d['Δ PV dividendi'].max():+.1f}."
                    if d["Δ PV dividendi"].notna().any() else "."))
    return "\n\n".join(lines)


def series(surfaces: dict, tenors=None) -> pd.DataFrame:
    """Serie storiche di ATM, skew, curvatura, forward per tenor."""
    rows = []
    for d, vs in sorted(surfaces.items()):
        ind = indicators(vs, tenors)
        for t, r in ind.iterrows():
            rows.append({"date": pd.Timestamp(d), "tenor": t, **r.to_dict()})
    return pd.DataFrame(rows)


def pca(surfaces: dict, tenors=None, mny=None, n_comp=3) -> dict:
    """PCA delle variazioni giornaliere della superficie (griglia tenor x moneyness)."""
    tenors = tenors or TENORS
    dates = sorted(surfaces)
    grids = [tenor_grid(surfaces[d], tenors, mny) for d in dates]
    cols = grids[0].stack().index
    X = np.array([g.stack().to_numpy() for g in grids]) * 100
    dX = np.diff(X, axis=0)
    if dX.shape[0] < 3:
        raise ValueError("Servono almeno 4 date per la PCA")
    dXc = dX - dX.mean(0)
    U, s, Vt = np.linalg.svd(dXc, full_matrices=False)
    var = s ** 2 / np.sum(s ** 2)
    loads = {f"PC{i + 1}": pd.Series(Vt[i], index=cols).unstack() for i in range(min(n_comp, len(s)))}
    scores = pd.DataFrame(U[:, :n_comp] * s[:n_comp], index=pd.to_datetime(dates[1:]),
                          columns=[f"PC{i + 1}" for i in range(min(n_comp, len(s)))])
    return {"explained": pd.Series(var[:n_comp], index=scores.columns), "loadings": loads, "scores": scores,
            "n_obs": dX.shape[0]}


def explain_pca(res: dict) -> str:
    e = res["explained"]
    lines = [f"Su {res['n_obs']} variazioni giornaliere, le prime componenti spiegano: "
             + ", ".join(f"{k} {v:.0%}" for k, v in e.items()) + "."]
    for name, L in res["loadings"].items():
        v = L.to_numpy()
        same_sign = (np.sign(v) == np.sign(v.mean())).mean()
        if same_sign > 0.9:
            kind = "**livello** (tutti i punti si muovono insieme)"
        else:
            by_m = L.mean(0).to_numpy()
            by_t = L.mean(1).to_numpy()
            kind = ("**skew** (ali opposte)" if np.sign(by_m[0]) != np.sign(by_m[-1]) else
                    "**term structure** (breve contro lungo)" if np.sign(by_t[0]) != np.sign(by_t[-1]) else
                    "**curvatura**")
        lines.append(f"{name}: componente di {kind}.")
    if res["n_obs"] < 20:
        lines.append("Attenzione: con meno di 20 osservazioni la PCA è indicativa; lo storico in cache cresce ogni giorno.")
    return "\n\n".join(lines)
