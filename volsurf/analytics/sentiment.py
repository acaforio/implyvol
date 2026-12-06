"""Indicatori di sentiment e di flusso dall'open interest e dalla sua dinamica (serie storica degli snapshot).

Tutto è calcolato dagli snapshot EOD Eurex in cache (prezzi di settlement, OI, volumi) e dallo spot:
- per giorno: put/call ratio (OI, volumi, valore dei premi, delta), quota di put OTM, baricentro degli strike,
  put wall / call wall, delta netto dell'OI, skew e term structure grezzi dalle vol implicite, max pain;
- tra due date: classificazione dei flussi (long/short build-up, short covering, long unwinding),
  attività insolita, registro dei blocchi;
- percentile storico di ogni indicatore (dove si colloca oggi rispetto alla finestra disponibile).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .. import black
from ..forwards import fit_forwards
from ..quotes import QuoteFilters, build_iv_points

DEFINITION = """**Sentiment e flussi dall'open interest.** L'open interest (OI) è lo stock di posizioni aperte; la sua
variazione giornaliera (ΔOI) è il **flusso netto** di nuove posizioni (ΔOI > 0) o di chiusure (ΔOI < 0). Indicatori:
- **Put/call ratio (PCR)** sull'OI, sui volumi, sul **valore** (OI × premio) e **delta-adjusted** (Σ|Δ|·OI put /
  Σ Δ·OI call): misura la domanda relativa di protezione. Letto in chiave *contrarian* nella letteratura su mercati
  retail (PCR molto alto = pessimismo diffuso).
- **Quota di put OTM** (K/S < 95%) sull'OI put: domanda di protezione dalle code (tail hedging).
- **Baricentro degli strike** (strike medio pesato per OI, in % dello spot) per call e put, e **put wall /
  call wall** (strike con OI massimo sotto/sopra lo spot entro 1 anno): livelli dove si concentrano le coperture.
- **Delta netto dell'OI** = Σ OI·Δ·moltiplicatore·F (nella valuta del contratto, equivalente in indice), dal punto di vista di chi è
  lungo le opzioni: esposizione direzionale aggregata del mercato delle opzioni.
- **Skew e term structure grezzi** dalle vol implicite dei settlement: skew 3M = vol(90% K/F) − vol(100%);
  inclinazione = vol ATM 1M − vol ATM 1Y (positiva = curva invertita, segnale di stress).
- **Classificazione dei flussi** per serie (scadenza, strike, tipo) tra due date, incrociando ΔOI e la
  variazione della **vol implicita della serie** (pressione netta in acquisto, Bollen–Whaley 2004): *long build-up*
  (OI↑ vol↑, acquisti netti), *short build-up* (OI↑ vol↓, vendite nette), *short covering* (OI↓ vol↑),
  *long unwinding* (OI↓ vol↓). Si usa la vol e non il prezzo perché il prezzo dell'opzione è dominato dal movimento
  del sottostante. Se la vol è invariata si ripiega sul prezzo al netto del delta (Δprezzo − Δ·ΔF).
  Le coppie call+put sullo stesso strike con lo stesso ΔOI sono marcate come **sintetici/conversioni**: sono
  operazioni sul forward (dividendi, repo), non scommesse direzionali né sulla volatilità.
- **Percentile storico**: posizione del valore odierno nella distribuzione dei giorni disponibili (0 = minimo,
  100 = massimo); con circa 2 mesi di storia è un confronto di breve periodo.
**Limiti.** L'OI non dice chi è compratore e chi venditore; sui prodotti poco liquidi (es. OEDV) i volumi a schermo sono quasi nulli e l'OI
cambia per blocchi istituzionali (spesso registrati fuori book), in larga parte legati a emittenti di prodotti
strutturati e alle loro coperture: il "sentiment" che se ne ricava è quello dei grandi operatori, non del retail."""

FLOW_LABELS = {
    ("up", "up"): "long build-up (acquisti netti)",
    ("up", "down"): "short build-up (vendite nette)",
    ("down", "up"): "short covering (ricoperture)",
    ("down", "down"): "long unwinding (chiusura di posizioni lunghe)",
}
SYNTH = "sintetico / conversione (call e put stesso strike)"
READING = {  # lettura direzionale per tipo di opzione
    ("C", FLOW_LABELS[("up", "up")]): "rialzista",
    ("C", FLOW_LABELS[("up", "down")]): "ribassista/neutrale (vendita di call, overwriting)",
    ("C", FLOW_LABELS[("down", "up")]): "rialzista",
    ("C", FLOW_LABELS[("down", "down")]): "ribassista",
    ("P", FLOW_LABELS[("up", "up")]): "ribassista (domanda di protezione)",
    ("P", FLOW_LABELS[("up", "down")]): "rialzista (vendita di put)",
    ("P", FLOW_LABELS[("down", "up")]): "ribassista",
    ("P", FLOW_LABELS[("down", "down")]): "rialzista (chiusura di protezioni)",
}
IV_EPS = 0.0005  # 0.05 punti di vol: sotto questa soglia la vol della serie è considerata invariata


# --------------------------------------------------------------------------- per giorno
def enrich(chain: pd.DataFrame, busdate: date, tick: float = 0.1, spot: float | None = None) -> pd.DataFrame:
    """Catena con T, F, DF, vol implicita e delta per ogni serie (tutti gli strike, anche ITM)."""
    fw = fit_forwards(chain, busdate, tick)
    p = build_iv_points(chain, fw, busdate, tick, QuoteFilters(min_price_ticks=0, otm_only=False, min_vega=0,
                                                               k_range=(-9, 9), min_T=0), spot)
    sig = np.nan_to_num(p["iv"].to_numpy(), nan=0.2)
    g = black.greeks(p["F"].to_numpy(), p["strike"].to_numpy(), p["T"].to_numpy(), np.maximum(sig, 1e-3),
                     p["DF"].to_numpy(), p["cp"].to_numpy())
    p["delta"] = g["delta"]
    return p


def _raw_vol(p: pd.DataFrame, T_target: float, mny: float) -> float:
    """Vol grezza (OTM, prezzo ≥ 5 tick) interpolata linearmente in K/F sulla scadenza più vicina a T_target."""
    q = p[p["otm"] & (p["settle"] >= 0.5) & p["iv"].notna() & (p["T"] > 0.03)]
    if q.empty:
        return np.nan
    Ts = q["T"].unique()
    T = Ts[np.argmin(np.abs(np.log(Ts / T_target)))]
    s = q[q["T"] == T].sort_values("moneyness")
    if not (s["moneyness"].min() <= mny <= s["moneyness"].max()):
        return np.nan
    return float(np.interp(mny, s["moneyness"], s["iv"]))


def day_metrics(p: pd.DataFrame, spot: float | None, multiplier: float = 10.0, front_T: float = 1.0) -> dict:
    C, P = p[p["cp"] == "C"], p[p["cp"] == "P"]
    oic, oip = C["open_interest"].sum(), P["open_interest"].sum()
    vc, vp = C["volume"].sum(), P["volume"].sum()
    valc = (C["open_interest"] * C["settle"]).sum() * multiplier
    valp = (P["open_interest"] * P["settle"]).sum() * multiplier
    dc = (C["open_interest"] * C["delta"]).sum()
    dp = (P["open_interest"] * P["delta"]).sum()
    S = spot or float(p.loc[p["T"].idxmin(), "F"])
    out = {
        "spot": spot, "OI call": oic, "OI put": oip, "OI totale": oic + oip,
        "PCR OI": oip / oic if oic else np.nan,
        "volume call": vc, "volume put": vp, "PCR volume": vp / vc if vc else np.nan,
        "PCR valore": valp / valc if valc else np.nan,
        "PCR delta": abs(dp) / dc if dc else np.nan,
        "delta netto OI (mln)": float((p["open_interest"] * p["delta"] * p["F"]).sum() * multiplier / 1e6),
        "quota put OTM <95%": P.loc[P["strike"] / S < 0.95, "open_interest"].sum() / oip if oip else np.nan,
        "baricentro call (% S)": (C["open_interest"] * C["strike"]).sum() / oic / S * 100 if oic else np.nan,
        "baricentro put (% S)": (P["open_interest"] * P["strike"]).sum() / oip / S * 100 if oip else np.nan,
    }
    fr = p[p["T"] <= front_T]
    pw = fr[(fr["cp"] == "P") & (fr["strike"] < S)].groupby("strike")["open_interest"].sum()
    cw = fr[(fr["cp"] == "C") & (fr["strike"] > S)].groupby("strike")["open_interest"].sum()
    out["put wall"] = float(pw.idxmax()) if len(pw) and pw.max() > 0 else np.nan
    out["call wall"] = float(cw.idxmax()) if len(cw) and cw.max() > 0 else np.nan
    a1m, a1y = _raw_vol(p, 1 / 12, 1.0), _raw_vol(p, 1.0, 1.0)
    out["vol ATM 1M grezza"] = a1m
    out["vol ATM 1Y grezza"] = a1y
    out["skew 3M 90-100 (pti)"] = (_raw_vol(p, 0.25, 0.9) - _raw_vol(p, 0.25, 1.0)) * 100
    out["skew 1Y 90-100 (pti)"] = (_raw_vol(p, 1.0, 0.9) - a1y) * 100
    out["inclinazione 1M−1Y (pti)"] = (a1m - a1y) * 100
    return out


def series(snapshots: dict, spots: dict | None = None, tick: float = 0.1, multiplier: float = 10.0,
           progress=None) -> tuple[pd.DataFrame, dict]:
    """snapshots: {data: chain}. Restituisce (tabella indicatori per data, {data: catena arricchita})."""
    rows, enriched = [], {}
    ds = sorted(snapshots)
    for n, d in enumerate(ds):
        S = (spots or {}).get(d)
        try:
            p = enrich(snapshots[d], d, tick, S)
        except Exception:
            continue
        enriched[d] = p
        rows.append({"data": d, **day_metrics(p, S, multiplier)})
        if progress:
            progress(n + 1, len(ds), d)
    ts = pd.DataFrame(rows).set_index("data")
    ts["ΔOI call"] = ts["OI call"].diff()
    ts["ΔOI put"] = ts["OI put"].diff()
    return ts, enriched


MONITOR = ["PCR OI", "PCR valore", "PCR delta", "quota put OTM <95%", "delta netto OI (mln)",
           "baricentro put (% S)", "baricentro call (% S)", "skew 3M 90-100 (pti)", "skew 1Y 90-100 (pti)",
           "inclinazione 1M−1Y (pti)", "vol ATM 1M grezza"]


def monitor_table(ts: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Valore odierno, variazioni a 1 e 5 giorni, percentile nella storia disponibile."""
    cols = [c for c in (cols or MONITOR) if c in ts]
    last = ts.iloc[-1]
    rows = []
    for c in cols:
        s = ts[c].dropna()
        if s.empty:
            continue
        v = s.iloc[-1]
        rows.append({"indicatore": c, "oggi": v,
                     "Δ 1g": v - s.iloc[-2] if len(s) > 1 else np.nan,
                     "Δ 5g": v - s.iloc[-6] if len(s) > 5 else np.nan,
                     "min": s.min(), "max": s.max(),
                     "percentile": float((s < v).mean() * 100 + (s == v).mean() * 50),
                     "z-score": float((v - s.mean()) / s.std()) if s.std() > 0 else 0.0})
    out = pd.DataFrame(rows)
    out.attrs["date"] = str(last.name)
    return out


# --------------------------------------------------------------------------- tra due date
def flows(pA: pd.DataFrame, pB: pd.DataFrame, spotA=None, spotB=None, multiplier: float = 10.0) -> pd.DataFrame:
    """Flussi per serie tra A e B (serie presenti in B; le scadute in A escono dal confronto)."""
    key = ["expiry", "strike", "cp"]
    a = pA[key + ["open_interest", "settle", "iv", "F"]].rename(
        columns={"open_interest": "OI A", "settle": "prezzo A", "iv": "iv A", "F": "F A"})
    b = pB[key + ["open_interest", "settle", "volume", "delta", "F", "iv"]].rename(
        columns={"open_interest": "OI B", "settle": "prezzo B", "iv": "iv B"})
    m = b.merge(a, on=key, how="left")
    m["OI A"] = m["OI A"].fillna(0)
    m["ΔOI"] = m["OI B"] - m["OI A"]
    m["Δprezzo"] = m["prezzo B"] - m["prezzo A"]
    m["Δvol (pti)"] = (m["iv B"] - m["iv A"]) * 100
    m["Δprezzo netto delta"] = m["Δprezzo"] - m["delta"] * (m["F"] - m["F A"])
    m = m[m["ΔOI"] != 0].copy()

    def lab(o, dv, dp):
        d = "up" if o > 0 else "down"
        if pd.notna(dv) and abs(dv) >= IV_EPS * 100:
            return FLOW_LABELS[(d, "up" if dv > 0 else "down")]
        if pd.notna(dp) and dp != 0:
            return FLOW_LABELS[(d, "up" if dp > 0 else "down")]
        return "nuove posizioni (segnale assente)" if o > 0 else "chiusure (segnale assente)"
    m["flusso"] = [lab(o, dv, dp) for o, dv, dp in zip(m["ΔOI"], m["Δvol (pti)"], m["Δprezzo netto delta"])]
    # sintetici: call e put sulla stessa scadenza/strike con lo stesso ΔOI
    piv = m.pivot_table(index=["expiry", "strike"], columns="cp", values="ΔOI", aggfunc="sum")
    if "C" in piv and "P" in piv:
        both = piv.dropna()
        syn = both[(both["C"] - both["P"]).abs() <= 0.02 * both[["C", "P"]].abs().max(axis=1)].index
        is_syn = pd.MultiIndex.from_frame(m[["expiry", "strike"]]).isin(syn)
        m.loc[is_syn, "flusso"] = SYNTH
    m["lettura"] = [("non direzionale (forward/dividendi/repo)" if f == SYNTH else READING.get((cp, f), "neutrale"))
                    for cp, f in zip(m["cp"], m["flusso"])]
    S = spotB or m["F"].median()
    m["K/S %"] = m["strike"] / S * 100
    m["nozionale ΔOI (mln)"] = m["ΔOI"] * multiplier * S / 1e6
    m["delta ΔOI (mln)"] = m["ΔOI"] * m["delta"] * multiplier * m["F"] / 1e6
    m["nuova serie"] = m["OI A"] == 0
    return m.sort_values("ΔOI", key=np.abs, ascending=False).reset_index(drop=True)


def flow_summary(fl: pd.DataFrame) -> pd.DataFrame:
    if fl.empty:
        return pd.DataFrame()
    g = fl.groupby(["cp", "flusso"]).agg(serie=("ΔOI", "size"), contratti=("ΔOI", "sum"),
                                         **{"nozionale (mln)": ("nozionale ΔOI (mln)", "sum"),
                                            "delta (mln)": ("delta ΔOI (mln)", "sum")}).reset_index()
    g["tipo"] = g["cp"].map({"C": "call", "P": "put"})
    g["lettura"] = [("non direzionale (forward/dividendi/repo)" if f == SYNTH else READING.get((cp, f), "neutrale"))
                    for cp, f in zip(g["cp"], g["flusso"])]
    return g[["tipo", "flusso", "lettura", "serie", "contratti", "nozionale (mln)", "delta (mln)"]]


def block_log(enriched: dict, spots: dict | None = None, min_contracts: float = 500,
              multiplier: float = 10.0) -> pd.DataFrame:
    """Registro giornaliero delle variazioni di OI rilevanti (blocchi) su tutta la storia."""
    ds = sorted(enriched)
    out = []
    for a, b in zip(ds[:-1], ds[1:]):
        fl = flows(enriched[a], enriched[b], (spots or {}).get(a), (spots or {}).get(b), multiplier)
        fl = fl[fl["ΔOI"].abs() >= min_contracts]
        if len(fl):
            fl.insert(0, "data", b)
            out.append(fl)
    if not out:
        return pd.DataFrame()
    cols = ["data", "expiry", "strike", "cp", "K/S %", "ΔOI", "volume", "OI B", "Δvol (pti)", "Δprezzo", "flusso",
            "lettura",
            "nozionale ΔOI (mln)", "delta ΔOI (mln)", "nuova serie"]
    return pd.concat(out)[cols].reset_index(drop=True)


def bucket_flows(fl: pd.DataFrame) -> pd.DataFrame:
    """ΔOI per fascia di scadenza e di moneyness (K/S): dove si stanno spostando le posizioni."""
    if fl.empty:
        return pd.DataFrame()
    f = fl.copy()
    f["fascia K/S"] = pd.cut(f["K/S %"], [0, 80, 90, 95, 105, 110, 120, 1e9],
                             labels=["<80", "80–90", "90–95", "95–105", "105–110", "110–120", ">120"])
    f["anno scadenza"] = pd.to_datetime(f["expiry"]).dt.year.astype(str)
    return f.pivot_table(index="anno scadenza", columns="fascia K/S", values="ΔOI", aggfunc="sum",
                         fill_value=0, observed=False)


# --------------------------------------------------------------------------- spiegazione
def explain(ts: pd.DataFrame, mon: pd.DataFrame, fs: pd.DataFrame | None, fl: pd.DataFrame | None,
            window_days: int, multiplier: float = 10.0, ccy: str = "EUR") -> str:
    L = []
    last = ts.iloc[-1]
    first = ts.iloc[0]
    d0, d1 = ts.index[0], ts.index[-1]
    L.append(f"**Storia disponibile**: {len(ts)} giorni ({d0:%d/%m/%Y} → {d1:%d/%m/%Y}). OI totale "
             f"{last['OI totale']:,.0f} contratti (≈ {last['OI totale'] * multiplier * (last['spot'] or 0) / 1e9:,.1f} mld {ccy} di "
             f"nozionale), {last['OI totale'] / first['OI totale'] - 1:+.1%} nel periodo.")
    traded = (ts["volume call"] + ts["volume put"] > 0).mean()
    vol_med = float((ts["volume call"] + ts["volume put"]).median())
    if traded < 0.8 or vol_med < 0.01 * float(last["OI totale"]):
        L.append(f"**Liquidità**: volumi a schermo in {traded:.0%} dei giorni (mediana {vol_med:,.0f} contratti); l'OI "
                 "si muove per blocchi. Gli indicatori sui volumi (PCR volume) sono poco significativi su questo "
                 "prodotto: contano OI e ΔOI.")
    else:
        L.append(f"**Liquidità**: volumi a schermo in {traded:.0%} dei giorni, mediana {vol_med:,.0f} contratti al giorno "
                 f"({vol_med / float(last['OI totale']):.1%} dell'OI): anche gli indicatori sui volumi (PCR volume) "
                 "sono informativi.")
    m = mon.set_index("indicatore") if not mon.empty else pd.DataFrame()

    def pr(c):
        return m.loc[c, "percentile"] if c in m.index else np.nan
    if "PCR OI" in m.index:
        p = pr("PCR OI")
        tone = ("**alto** rispetto alla storia recente: posizionamento difensivo" if p >= 80 else
                "**basso** rispetto alla storia recente: poca domanda relativa di put" if p <= 20 else
                "nella parte centrale della storia recente")
        L.append(f"**Put/call ratio OI** {last['PCR OI']:.2f} (percentile {p:.0f}): {tone}. In valore dei premi "
                 f"{last['PCR valore']:.2f}, delta-adjusted {last['PCR delta']:.2f}. Un PCR in valore molto sopra quello "
                 "sui contratti indica che le put aperte sono più vicine al denaro o più lunghe delle call.")
    if pd.notna(last.get("quota put OTM <95%")):
        L.append(f"**Protezione dalle code**: il {last['quota put OTM <95%']:.0%} dell'OI put è su strike sotto il 95% "
                 f"dello spot (percentile {pr('quota put OTM <95%'):.0f}). Baricentro put {last['baricentro put (% S)']:.0f}% "
                 f"e call {last['baricentro call (% S)']:.0f}% dello spot.")
    if pd.notna(last.get("put wall")) or pd.notna(last.get("call wall")):
        L.append(f"**Livelli di concentrazione (scadenze ≤ 1 anno)**: put wall {last['put wall']:,.0f}, call wall "
                 f"{last['call wall']:,.0f} (spot {last['spot']:,.0f}). Sono gli strike con più OI: se a ridosso "
                 "della scadenza lo spot è vicino, le coperture dei dealer possono smorzare (gamma lunga) o amplificare "
                 "(gamma corta) i movimenti.")
    if "skew 3M 90-100 (pti)" in m.index:
        L.append(f"**Prezzo della protezione**: skew 3M 90−100 {last['skew 3M 90-100 (pti)']:.2f} pti (percentile "
                 f"{pr('skew 3M 90-100 (pti)'):.0f}); inclinazione 1M−1Y {last['inclinazione 1M−1Y (pti)']:+.2f} pti "
                 + ("(curva **invertita**: domanda di protezione a breve, segnale di stress)." if
                    last["inclinazione 1M−1Y (pti)"] > 0 else "(curva inclinata positivamente: regime normale)."))
    if fs is not None and not fs.empty:
        tot = fs.groupby("tipo")["contratti"].sum()
        nd = fs[fs["flusso"] != SYNTH]
        dom = (nd if len(nd) else fs).loc[(nd if len(nd) else fs)["contratti"].abs().idxmax()]
        L.append(f"**Flussi negli ultimi {window_days} giorni**: ΔOI call {tot.get('call', 0):+,.0f}, put "
                 f"{tot.get('put', 0):+,.0f} contratti. Movimento direzionale principale: {dom['tipo']} – "
                 f"{dom['flusso']} ({dom['contratti']:+,.0f} contratti, lettura: {dom['lettura']}).")
    if fl is not None and not fl.empty and (fl["flusso"] == SYNTH).any():
        sy = fl[fl["flusso"] == SYNTH]
        L.append(f"**Sintetici/conversioni**: {sy['ΔOI'].abs().sum() / 2:,.0f} contratti per gamba su coppie call+put "
                 f"sullo stesso strike "
                 f"({sy['ΔOI'].abs().sum() / fl['ΔOI'].abs().sum():.0%} del ΔOI lordo del periodo). Sono scambi sul "
                 "forward – tipici per negoziare dividendi impliciti e repo – e non "
                 "dicono nulla su direzione o volatilità: per questo sono esclusi dalla lettura direzionale.")
    if fl is not None and not fl.empty:
        top = fl.iloc[0]
        L.append(f"**Blocco più grande**: {top['cp']} {top['strike']:,.0f} ({top['K/S %']:.0f}% dello spot) scadenza "
                 f"{top['expiry']}, ΔOI {top['ΔOI']:+,.0f} contratti (≈ {top['nozionale ΔOI (mln)']:+,.0f} mln {ccy} "
                 f"di nozionale){' – serie nuova' if top['nuova serie'] else ''}.")
    L.append("**Come leggerli**: nessun indicatore preso da solo è un segnale operativo. Su un indice usato come "
             "sottostante di certificati (autocallable, reverse convertible) molte put OTM sono **vendute dagli "
             "investitori** tramite i prodotti e coperte dagli emittenti: un PCR alto può riflettere l'emissione di "
             "strutturati più che il timore di un ribasso. Conviene leggerli insieme: PCR + skew + flussi per scadenza.")
    return "\n\n".join(L)
