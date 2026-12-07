"""Esposizioni aggregate gamma/vega/delta sull'open interest (GEX)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import black
from ..data.eurex import expiry_time

DEFINITION = """**Esposizioni aggregate sull'open interest.** Per ogni opzione aperta si calcolano le greche Black-76
con la vol della superficie e si moltiplicano per OI × moltiplicatore m del contratto (es. 10 EUR per punto per OESX,
5 EUR per ODAX, 10 CHF per OSMI). Gli importi sono nella valuta del contratto:
- **Gamma (GEX)** per 1% di movimento dell'indice: Γ·OI·m·S²·1%, cioè di quanto cambia il delta (in valuta) se
  l'indice si muove dell'1%;
- **Vega** per 1 punto di volatilità; **Delta** nozionale (Δ·OI·m·S).
- **Segno**: il mercato non pubblica chi è lungo o corto. Si mostrano (a) l'esposizione **assoluta** (quanta
  gamma è aperta, a prescindere dal lato) e (b) l'esposizione con una **convenzione dichiarata** sulla posizione
  dei dealer: "dealer long call / short put" (convenzione GEX diffusa: i clienti vendono call coperte e comprano
  put) oppure "dealer short call / long put". **È un'ipotesi**, non un dato.
- **Profilo e gamma flip**: la gamma aggregata ricalcolata per livelli diversi dell'indice (vol sticky-moneyness);
  il *gamma flip* è il livello dove la gamma netta (con la convenzione scelta) cambia segno: sopra, le coperture
  dei dealer tendono a smorzare i movimenti; sotto, ad amplificarli."""

CONVENTIONS = {
    "dealer long call / short put": (1.0, -1.0),
    "dealer short call / long put": (-1.0, 1.0),
}


def compute(chain: pd.DataFrame, vs, busdate, spot: float | None, multiplier: float = 10.0) -> pd.DataFrame:
    df = chain[(chain["open_interest"] > 0)].copy()
    df["T"] = [expiry_time(busdate, e) for e in df["expiry"]]
    df = df[df["T"] > 0]
    F = vs.curve.forward(df["T"].to_numpy())
    DF = vs.curve.df(df["T"].to_numpy())
    k = np.log(df["strike"].to_numpy() / F)
    iv = vs.vol_k(k, df["T"].to_numpy())
    g = black.greeks(F, df["strike"].to_numpy(), df["T"].to_numpy(), iv, DF, df["cp"].to_numpy())
    S = spot or F
    df["iv"] = iv
    df["F"] = F
    df["gamma_cash_1pct"] = g["gamma"] * df["open_interest"] * multiplier * np.asarray(S) ** 2 * 0.01
    df["vega_cash_1pt"] = g["vega"] * df["open_interest"] * multiplier
    df["delta_cash"] = g["delta_disc"] * df["open_interest"] * multiplier * np.asarray(S)
    return df


def aggregate(expo: pd.DataFrame, convention: str) -> dict:
    sc, sp = CONVENTIONS[convention]
    sign = np.where(expo["cp"] == "C", sc, sp)
    e = expo.assign(gamma_net=expo["gamma_cash_1pct"] * sign, vega_net=expo["vega_cash_1pt"] * sign,
                    delta_net=expo["delta_cash"] * sign)
    by_strike = e.groupby("strike")[["gamma_cash_1pct", "gamma_net", "vega_cash_1pt", "vega_net"]].sum()
    by_exp = e.groupby("expiry")[["gamma_cash_1pct", "gamma_net", "vega_cash_1pt", "vega_net", "delta_net"]].sum()
    tot = e[["gamma_cash_1pct", "gamma_net", "vega_cash_1pt", "vega_net", "delta_net"]].sum()
    return {"by_strike": by_strike, "by_expiry": by_exp, "total": tot}


def profile(expo: pd.DataFrame, vs, spot: float, convention: str, multiplier: float = 10.0,
            rng=(-0.2, 0.2), n=41) -> pd.DataFrame:
    sc, sp = CONVENTIONS[convention]
    shifts = np.linspace(rng[0], rng[1], n)
    T = expo["T"].to_numpy()
    K = expo["strike"].to_numpy()
    F0 = expo["F"].to_numpy()
    DF = vs.curve.df(T)
    oi = expo["open_interest"].to_numpy()
    sign = np.where(expo["cp"] == "C", sc, sp)
    rows = []
    for s in shifts:
        F = F0 * (1 + s)
        S = spot * (1 + s)
        iv = vs.vol_k(np.log(K / F), T)  # sticky moneyness
        g = black.greeks(F, K, T, iv, DF, expo["cp"].to_numpy())
        gam = g["gamma"] * oi * multiplier * S ** 2 * 0.01
        rows.append({"shift %": s * 100, "indice": S, "gamma assoluta": gam.sum(), "gamma netta": (gam * sign).sum()})
    df = pd.DataFrame(rows)
    sgn = np.sign(df["gamma netta"].to_numpy())
    flips = np.where(np.diff(sgn) != 0)[0]
    df.attrs["flip"] = [float(np.interp(0, [df["gamma netta"].iloc[i], df["gamma netta"].iloc[i + 1]],
                                        [df["indice"].iloc[i], df["indice"].iloc[i + 1]]))
                        if df["gamma netta"].iloc[i] < df["gamma netta"].iloc[i + 1] else
                        float(np.interp(0, [df["gamma netta"].iloc[i + 1], df["gamma netta"].iloc[i]],
                                        [df["indice"].iloc[i + 1], df["indice"].iloc[i]])) for i in flips]
    return df


NO_OPEN_INTEREST = ("Nessuna posizione aperta (open interest nullo su tutte le serie): non ci sono esposizioni da "
                    "aggregare. È il caso dei prodotti senza scambi (es. alcune opzioni settoriali), dove i settlement "
                    "della borsa esistono ma nessuno detiene le opzioni.")


def explain(agg: dict, prof: pd.DataFrame, convention: str, spot: float, ccy: str = "EUR") -> str:
    t = agg["total"]
    bs = agg["by_strike"]
    if bs.empty or not t["gamma_cash_1pct"] > 0:
        return NO_OPEN_INTEREST
    top = bs["gamma_cash_1pct"].idxmax()
    lines = [f"Gamma aperta complessiva (assoluta): **{t['gamma_cash_1pct'] / 1e6:,.2f} mln {ccy} per 1%** di movimento "
             f"dell'indice; vega aperta {t['vega_cash_1pt'] / 1e6:,.2f} mln {ccy} per punto di vol.",
             f"La gamma è concentrata sullo strike **{top:.0f}** ({bs.loc[top, 'gamma_cash_1pct'] / 1e6:,.2f} mln {ccy}/1%), "
             f"{'vicino all' if abs(top / spot - 1) < 0.03 else 'lontano dall'}'indice ({spot:.0f}, distanza {top / spot - 1:+.1%}).",
             f"Con la convenzione *{convention}* la gamma netta dei dealer è "
             f"**{t['gamma_net'] / 1e6:+,.2f} mln {ccy}/1%**: "
             + ("positiva → le coperture tendono a **smorzare** i movimenti (comprano sui ribassi, vendono sui rialzi)."
                if t["gamma_net"] > 0 else
                "negativa → le coperture tendono ad **amplificare** i movimenti (vendono sui ribassi).")]
    flips = prof.attrs.get("flip", [])
    if flips:
        lines.append("Livello/i di gamma flip stimati: " + ", ".join(f"{f:.0f} ({f / spot - 1:+.1%})" for f in flips) + ".")
    else:
        lines.append("Nessun gamma flip nell'intervallo ±20%: il segno della gamma netta non cambia.")
    lines.append("⚠️ Il segno dipende dall'ipotesi sulla posizione dei dealer (non osservabile). Dove gran parte "
                 "dell'OI deriva da blocchi istituzionali/strutturati (es. OEDV) la convenzione va scelta con giudizio.")
    return "\n\n".join(lines)
