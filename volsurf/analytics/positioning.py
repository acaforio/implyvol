"""Open interest e volumi: distribuzione, put/call ratio, variazioni, max pain."""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFINITION = """**Open interest (OI) e volumi.** L'OI è il numero di contratti aperti a fine giornata (ogni contratto
vale moltiplicatore × indice, es. 10 EUR per OEDV e OESX, 5 EUR per ODAX, 10 CHF per OSMI); il volume è il
numero di contratti scambiati nel giorno.
- **Put/call ratio** = OI put / OI call (o volumi): > 1 indica prevalenza di protezioni/vendite di put.
- **ΔOI** tra due date: positivo = nuove posizioni aperte, negativo = posizioni chiuse/scadute.
- **Max pain**: livello dell'indice a scadenza che minimizza il valore intrinseco complessivo pagato ai
  detentori delle opzioni aperte, min_S Σ OIc·max(S−K,0) + Σ OIp·max(K−S,0). È una statistica descrittiva del
  posizionamento, **non** una previsione.
- Sui prodotti poco liquidi (es. OEDV) i settlement sono spesso privi di scambi: l'OI racconta dove sono
  concentrate le posizioni (in gran parte blocchi/OTC registrati in borsa), più che il flusso giornaliero."""


def oi_matrix(chain: pd.DataFrame, value="open_interest") -> dict:
    out = {}
    for cp in ("C", "P"):
        out[cp] = chain[chain["cp"] == cp].pivot_table(index="strike", columns="expiry", values=value,
                                                         aggfunc="sum", fill_value=0)
    out["tot"] = out["C"].add(out["P"], fill_value=0)
    return out


def by_expiry(chain: pd.DataFrame) -> pd.DataFrame:
    g = chain.groupby(["expiry", "cp"])[["open_interest", "volume"]].sum().unstack("cp").fillna(0)
    df = pd.DataFrame({
        "OI call": g[("open_interest", "C")], "OI put": g[("open_interest", "P")],
        "Vol call": g[("volume", "C")], "Vol put": g[("volume", "P")],
    })
    df["P/C OI"] = np.where(df["OI call"] > 0, df["OI put"] / df["OI call"].replace(0, np.nan), np.nan)
    df["P/C volume"] = np.where(df["Vol call"] > 0, df["Vol put"] / df["Vol call"].replace(0, np.nan), np.nan)
    df["OI totale"] = df["OI call"] + df["OI put"]
    df["nozionale OI (mln)"] = np.nan   # in valuta del contratto: lo riempie chi conosce spot e moltiplicatore
    return df


def max_pain(chain: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for e, g in chain.groupby("expiry"):
        c = g[g["cp"] == "C"]
        p = g[g["cp"] == "P"]
        if g["open_interest"].sum() == 0:
            continue
        Ks = np.sort(g["strike"].unique())
        pay = []
        for S in Ks:
            pay.append((c["open_interest"] * np.maximum(S - c["strike"], 0)).sum()
                       + (p["open_interest"] * np.maximum(p["strike"] - S, 0)).sum())
        pay = np.array(pay)
        top_c = c.nlargest(1, "open_interest")
        top_p = p.nlargest(1, "open_interest")
        rows.append({"expiry": e, "max pain": Ks[np.argmin(pay)],
                     "strike call con più OI": top_c["strike"].iloc[0] if len(top_c) else np.nan,
                     "OI call max": top_c["open_interest"].iloc[0] if len(top_c) else 0,
                     "strike put con più OI": top_p["strike"].iloc[0] if len(top_p) else np.nan,
                     "OI put max": top_p["open_interest"].iloc[0] if len(top_p) else 0})
    return pd.DataFrame(rows)


def delta_oi(chainA: pd.DataFrame, chainB: pd.DataFrame) -> pd.DataFrame:
    key = ["expiry", "cp", "strike"]
    a = chainA.set_index(key)["open_interest"]
    b = chainB.set_index(key)["open_interest"]
    d = b.subtract(a, fill_value=0).rename("ΔOI").reset_index()
    d = d[d["ΔOI"] != 0]
    return d.sort_values("ΔOI", key=np.abs, ascending=False)


def explain(chain, bye: pd.DataFrame, mp: pd.DataFrame, spot=None, doi=None, multiplier=10.0,
            ccy: str = "EUR", exchange: str = "Eurex") -> str:
    tot_c, tot_p = bye["OI call"].sum(), bye["OI put"].sum()
    vol = bye["Vol call"].sum() + bye["Vol put"].sum()
    lines = [f"OI complessivo: **{tot_c:,.0f} call** e **{tot_p:,.0f} put** (P/C {tot_p / max(tot_c, 1):.2f}); "
             f"volume del giorno {vol:,.0f} contratti."]
    top = bye["OI totale"].idxmax()
    lines.append(f"La scadenza con più posizioni aperte è **{top}** ({bye.loc[top, 'OI totale']:,.0f} contratti, "
                 f"{bye.loc[top, 'OI totale'] / max(bye['OI totale'].sum(), 1):.0%} del totale).")
    if spot:
        notional = (tot_c + tot_p) * multiplier * spot / 1e6
        lines.append(f"Nozionale sottostante dell'OI ≈ {notional:,.0f} mln {ccy} (OI × {multiplier:g} × indice).")
    if not mp.empty:
        r = mp[mp["expiry"] == top]
        if len(r):
            r = r.iloc[0]
            lines.append(f"Su {top}: max pain {r['max pain']:.0f}; strike con più OI: call {r['strike call con più OI']:.0f}, "
                         f"put {r['strike put con più OI']:.0f}" + (f" (indice a {spot:.0f})." if spot else "."))
    if vol == 0:
        lines.append(f"Nessuno scambio a schermo nel giorno: i settlement sono prezzi teorici {exchange}, l'OI resta il "
                     "dato informativo sul posizionamento.")
    if doi is not None and not doi.empty:
        big = doi.iloc[0]
        lines.append(f"Variazione di OI più ampia: {big['ΔOI']:+,.0f} contratti su {big['cp']} {big['strike']:.0f} "
                     f"{big['expiry']} ({'nuove posizioni' if big['ΔOI'] > 0 else 'chiusure/scadenze'}).")
    return "\n\n".join(lines)
