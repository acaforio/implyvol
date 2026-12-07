"""Curve implicite (tassi, forward, dividendi) e confronto con fonti esterne.

Fonti:
- opzioni (parità put-call)            -> F(T), DF(T), tasso implicito, PV dividendi, dividend yield
- future sull'indice (es. FEDV, FESX)  -> F(T) di mercato (scadenze trimestrali vicine)
- future sui dividendi (es. FD3D, FEXD)-> dividendi LORDI attesi per anno (e cumulati trimestrali)
- curva di sconto esterna della valuta (data/rates.py: BCE AAA ed €STR per EUR, Confederazione e SARON per CHF)

Le colonne hanno nomi neutri e stabili per tutti i prodotti ("curva esterna", "overnight", "future"), così gli export
non cambiano tra sottostanti; `relabel` li sostituisce con i nomi specifici (es. "BCE AAA", "SARON", "FESX") per la
visualizzazione.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .data.eurex import expiry_time
from .forwards import ForwardCurve
from .surface import tenor_to_years

DEFINITION = """**Curve implicite e fonti esterne.**
- **Dalle opzioni** (parità put-call, C − P = DF·(F − K)) per ogni scadenza: fattore di sconto DF e tasso zero
  implicito r = −ln DF / T; forward F (contiene già i dividendi attesi); **PV dei dividendi** = S − DF·F;
  **dividend yield** continuo equivalente q = r − ln(F/S)/T. Il tasso implicito è quello usato da Eurex per scontare i
  premi nel settlement: non è necessariamente un tasso risk-free.
- **Future sull'indice**: prezzo di mercato del forward sulle scadenze quotate; deve coincidere con il forward
  delle opzioni (verifica di coerenza).
- **Future sui dividendi** (se esistono per l'indice): somma dei dividendi **lordi** (in punti indice) con data di stacco nel periodo
  annuale (dal giorno dopo la scadenza di dicembre dell'anno precedente alla scadenza di dicembre dell'anno); le
  scadenze trimestrali del primo anno sono **cumulate** dall'inizio del periodo (danno la stagionalità).
- **Curva esterna della valuta**: per EUR i tassi spot AAA dell'area euro (BCE, Svensson, continui) ed €STR; per CHF i
  tassi spot delle obbligazioni della Confederazione (BNS) e SARON. È un riferimento risk-free indipendente.
- **Rapporto dividendi impliciti / future**: dividendi del periodo ricavati dai forward delle opzioni
  [PV(T₂) − PV(T₁)] / DF(t_pagamento), diviso per il future sui dividendi dello stesso periodo. È < 1 perché il forward
  riflette ciò che incassa chi fa l'arbitraggio (dividendi **netti** di ritenute fiscali) e il costo di prestito/
  finanziamento del sottostante (**repo**); con i soli dati pubblici le due componenti non sono separabili.
- **Repo implicito**: con dividendi lordi dai future e sconto con la curva esterna, b = r_ext − ln(F / (S − PV(D)))/T è
  lo spread di finanziamento che riconcilia forward, spot e dividendi (include l'effetto fiscale se si usano dividendi
  lordi).
- **Indici total return** (es. DAX): i dividendi sono reinvestiti nell'indice, quindi il forward non scende allo stacco.
  Il "dividend yield" implicito q = r − ln(F/S)/T non misura i dividendi ma il costo di prestito/repo del paniere e la
  differenza tra i dividendi reinvestiti dall'indice e quelli incassati da chi copre (ritenute)."""


@dataclass
class ExternalData:
    futures: pd.DataFrame | None = None
    futures_header: dict | None = None
    div_futures: pd.DataFrame | None = None
    rates: object | None = None            # data.rates.RateCurve della valuta del prodotto
    eurex_spot: float | None = None       # chiusura del sottostante pubblicata dalla borsa (o importata)
    currency: str = "EUR"
    exchange: str = "Eurex"               # borsa delle opzioni, per i testi
    index_futures_code: str = ""
    div_futures_code: str = ""
    total_return: bool = False


def _curve(rates):
    """La curva esterna se ha una struttura per scadenza, altrimenti None."""
    return rates if rates is not None and getattr(rates, "has_curve", True) else None


def labeler(ext: "ExternalData | None"):
    """Funzione che traduce un nome di colonna neutro nel nome specifico del prodotto (per tabelle e grafici)."""
    rep = []
    rc = ext.rates if ext is not None else None
    if rc is not None:
        rep += [("curva esterna", rc.curve_short), ("overnight", rc.overnight_name)]
    if ext is not None and ext.index_futures_code:
        rep += [("F future", f"F future ({ext.index_futures_code})")]

    def f(name: str) -> str:
        for a, b in rep:
            name = name.replace(a, b)
        return name
    return f


def relabel(df: pd.DataFrame, ext: "ExternalData | None") -> pd.DataFrame:
    """Copia della tabella con i nomi di colonna specifici del prodotto (es. 'tasso BCE AAA', 'F future (FESX)')."""
    return df.rename(columns=labeler(ext))


# --------------------------------------------------------------------------- tabelle
def rates_table(fwd_pcp: pd.DataFrame, rates) -> pd.DataFrame:
    t = fwd_pcp[["expiry", "T", "DF", "rate"]].rename(columns={"DF": "DF opzioni", "rate": "tasso opzioni"}).copy()
    rc = _curve(rates)
    if rc is not None:
        t["tasso curva esterna"] = rc.zero(t["T"].to_numpy())
        t["DF curva esterna"] = rc.df(t["T"].to_numpy())
        t["spread opzioni − curva esterna (bp)"] = (t["tasso opzioni"] - t["tasso curva esterna"]) * 1e4
    if rates is not None and rates.overnight is not None:
        t["spread opzioni − overnight (bp)"] = (t["tasso opzioni"] - rates.overnight) * 1e4
    return t


def forward_table(fwd: pd.DataFrame, futures: pd.DataFrame | None, spot: float | None) -> pd.DataFrame:
    t = fwd[["expiry", "T", "F"]].rename(columns={"F": "F opzioni"}).copy()
    if futures is not None and not futures.empty:
        fut = futures.set_index("expiry")
        t["F future"] = t["expiry"].map(fut["settle"])
        t["Δ opzioni − future (pti)"] = t["F opzioni"] - t["F future"]
        t["OI future"] = t["expiry"].map(fut["open_interest"])
    if spot:
        t["base F/S − 1"] = t["F opzioni"] / spot - 1
        t["carry annuo ln(F/S)/T"] = np.log(t["F opzioni"] / spot) / t["T"]
    return t


def dividend_table(fwd: pd.DataFrame, spot: float | None, rates) -> pd.DataFrame:
    t = fwd[["expiry", "T", "F", "DF", "rate"]].copy()
    if not spot:
        return t
    t["PV dividendi (DF opzioni)"] = spot - t["DF"] * t["F"]
    t["div. yield (DF opzioni)"] = t["rate"] - np.log(t["F"] / spot) / t["T"]
    rc = _curve(rates)
    if rc is not None:
        dfe = rc.df(t["T"].to_numpy())
        re_ = rc.zero(t["T"].to_numpy())
        t["PV dividendi (DF curva esterna)"] = spot - dfe * t["F"]
        t["div. yield (curva esterna)"] = re_ - np.log(t["F"] / spot) / t["T"]
    return t.drop(columns=["F", "DF", "rate"])


def _season_weights(divfut: pd.DataFrame | None):
    """Profilo stagionale (quota per trimestre) dai future trimestrali cumulati del primo anno."""
    default = np.array([0.02, 0.70, 0.15, 0.13])
    if divfut is None or divfut.empty:
        return default
    d = divfut.set_index("expiry")["settle"]
    dec = [e for e in d.index if e.month == 12]
    if len(dec) < 2:
        return default
    y = dec[1].year  # primo anno pieno
    q = [d.get(e) for e in sorted(d.index) if e.year == y]
    qs = sorted((e, v) for e, v in d.items() if e.year == y)
    if len(qs) < 4:
        return default
    cum = np.array([v for _, v in qs], float)
    w = np.diff(np.r_[0.0, cum])
    if (w < 0).any() or cum[-1] <= 0:
        return default
    return w / cum[-1]


PAY_MONTH_DAY = [(2, 15), (5, 15), (8, 15), (11, 15)]  # pagamento convenzionale a metà trimestre


def dividend_schedule(divfut: pd.DataFrame | None, busdate: date, horizon_years: int = 10) -> pd.DataFrame:
    """Dividendi lordi attesi per trimestre (punti indice) dai future annuali con stagionalità; oltre l'ultimo
    anno quotato si mantiene costante l'ultimo valore."""
    if divfut is None or divfut.empty:
        return pd.DataFrame(columns=["date", "dividend", "source"])
    d = divfut.set_index("expiry")["settle"]
    annual = {e.year: v for e, v in d.items() if e.month == 12}
    w = _season_weights(divfut)
    rows = []
    last_year = max(annual)
    for y in range(busdate.year + 1, busdate.year + horizon_years + 1):
        amt = annual.get(y, annual[last_year])
        src = "future" if y in annual else "estrapolato (ultimo anno quotato)"
        for q, (m, dd) in enumerate(PAY_MONTH_DAY):
            rows.append({"date": date(y, m, dd), "dividend": amt * w[q], "source": src, "year": y})
    return pd.DataFrame(rows)


def period_dividends(fwd: pd.DataFrame, divfut: pd.DataFrame | None, spot: float | None, rates=None,
                     busdate: date | None = None) -> pd.DataFrame:
    """Dividendi per periodo: impliciti dai forward delle opzioni vs future sui dividendi."""
    if not spot or divfut is None or divfut.empty:
        return pd.DataFrame()
    f = fwd.set_index("expiry")
    pv = spot - f["DF"] * f["F"]
    d = divfut.set_index("expiry")["settle"]
    rows = []
    exps = sorted(f.index)
    for e in sorted(d.index):
        if e not in f.index:
            continue
        # inizio periodo: scadenza di dicembre precedente (o oggi se è il periodo in corso)
        prev = [x for x in exps if x.month == 12 and x.year == e.year - 1]
        if e.month == 12 and not prev:
            rows.append({"periodo": f"fino a {e}", "future (lordi)": d[e], "impliciti opzioni": np.nan,
                         "rapporto": np.nan, "nota": "anno in corso: il future include dividendi già pagati"})
            continue
        start = prev[0] if prev else None
        if start is None:
            continue
        pv0 = pv[start]
        mid = date(e.year, 5, 15) if e.month >= 6 else date(e.year, 2, 15)
        Tm = expiry_time(busdate, mid) if busdate else (f.loc[e, "T"] + f.loc[start, "T"]) / 2
        dfm = float(np.exp(np.interp(Tm, f["T"], np.log(f["DF"]))))
        implied = (pv[e] - pv0) / dfm
        rows.append({"periodo": f"{start} → {e}", "future (lordi)": d[e], "impliciti opzioni": implied,
                     "rapporto": implied / d[e] if d[e] >= 5 else np.nan,
                     "nota": "cumulato trimestrale" if e.month != 12 else "anno pieno"})
    return pd.DataFrame(rows)


def implied_repo(fwd: pd.DataFrame, spot: float | None, rates, sched: pd.DataFrame, busdate: date,
                 ratio: float = 1.0) -> pd.DataFrame:
    """Spread di finanziamento b tale che F = (S − PV(ratio·D)) · exp((r_ext − b)·T), con r_ext la curva esterna."""
    rc = _curve(rates)
    if not spot or rc is None or sched is None or sched.empty:
        return pd.DataFrame()
    rows = []
    t_div = np.array([expiry_time(busdate, d) for d in sched["date"]])
    D = sched["dividend"].to_numpy() * ratio
    f0 = fwd.sort_values("T")
    first = f0.iloc[0]
    resid0 = max(spot - first["DF"] * first["F"], 0.0)  # dividendi residui prima della prima scadenza
    for _, r in f0.iterrows():
        T = r["T"]
        m = t_div <= T
        pvd = resid0 + float(np.sum(D[m] * rc.df(t_div[m])))
        rz = float(rc.zero(T))
        if spot - pvd <= 0:
            continue
        b = rz - np.log(r["F"] / (spot - pvd)) / T
        theta = (spot - r["F"] * float(rc.df(T))) / pvd if pvd > 1 else np.nan
        rows.append({"expiry": r["expiry"], "T": T, "PV dividendi future": pvd, "tasso curva esterna": rz,
                     "tasso repo implicito": rz - b, "spread repo b (bp)": b * 1e4,
                     "quota netta implicita (repo = curva esterna)": theta * ratio if pd.notna(theta) else np.nan})
    return pd.DataFrame(rows)


def pillar_curves(fwd: pd.DataFrame, spot: float | None, rates, tenors=None) -> pd.DataFrame:
    """Curva continua su tenor standard: F, DF, tasso, dividend yield, PV dividendi (+ curva esterna)."""
    rc = _curve(rates)
    tenors = tenors or ["1M", "3M", "6M", "9M", "1Y", "18M", "2Y", "3Y", "4Y", "5Y", "6Y", "7Y"]
    fc = ForwardCurve(fwd, spot)
    rows = []
    for t in tenors:
        T = tenor_to_years(t)
        F, DF = float(fc.forward(T)), float(fc.df(T))
        r = -np.log(DF) / T
        row = {"tenor": t, "T": T, "forward": F, "DF opzioni": DF, "tasso opzioni": r}
        if spot:
            row["div. yield"] = r - np.log(F / spot) / T
            row["PV dividendi"] = spot - DF * F
        if rc is not None:
            row["tasso curva esterna"] = float(rc.zero(T))
            if spot:
                row["div. yield (sconto curva esterna)"] = row["tasso curva esterna"] - np.log(F / spot) / T
        rows.append(row)
    return pd.DataFrame(rows)


def parity_consistency(points: pd.DataFrame, tick: float = 0.1) -> dict:
    """Coerenza call/put: |IV call − IV put| sullo stesso strike, dove entrambi i prezzi superano 5 tick.
    Con forward e sconto corretti deve essere ~0: misura indiretta della bontà di F e DF."""
    p = points[points["settle"] >= 5 * tick].pivot_table(index=["expiry", "strike"], columns="cp", values="iv")
    if "C" not in p or "P" not in p:
        return {}
    g = (p["C"] - p["P"]).abs().dropna() * 100
    return {"mediana |IVc−IVp| (pti)": float(g.median()), "95° percentile (pti)": float(g.quantile(0.95)),
            "n strike": int(g.size)}


# --------------------------------------------------------------------------- spiegazione
def explain(rt, ft, pdv, repo, spot_ref, ext: ExternalData, discount_label: str, consistency=None,
            spot_label: str = "STOXX") -> str:
    """spot_ref: spot della fonte principale (spot_label, es. STOXX) da confrontare con la chiusura della borsa."""
    ex = ext.exchange
    L = []
    rc = ext.rates
    fut = ext.index_futures_code or "sull'indice"
    dfut = ext.div_futures_code or "sui dividendi"
    if spot_ref and ext.eurex_spot and spot_label.lower() not in ("eurex", ex.lower()) \
            and not spot_label.lower().startswith("chiusura"):
        L.append(f"**Spot**: {spot_label} {spot_ref:,.2f}, {ex} {ext.eurex_spot:,.2f} "
                 f"({'coincidenti' if abs(spot_ref - ext.eurex_spot) < 0.01 else f'differenza {spot_ref - ext.eurex_spot:+.2f}'}).")
    elif ext.eurex_spot:
        L.append(f"**Spot**: chiusura del sottostante pubblicata da Eurex {ext.eurex_spot:,.2f} (unica fonte pubblica "
                 "gratuita disponibile per questo sottostante; si può forzare o importare uno storico da CSV)."
                 if ex == "Eurex" else
                 f"**Spot**: chiusura del sottostante importata con i settlement {ex} {ext.eurex_spot:,.2f} (si può "
                 "forzare o importare uno storico da CSV).")
    if "tasso curva esterna" in rt:
        s = rt["spread opzioni − curva esterna (bp)"]
        name = rc.curve_short
        L.append(f"**Tassi**: il tasso implicito nelle opzioni va da {rt['tasso opzioni'].min():.2%} a "
                 f"{rt['tasso opzioni'].max():.2%}; la curva {name} ({rc.curve_date}) da {rt['tasso curva esterna'].min():.2%} a "
                 f"{rt['tasso curva esterna'].max():.2%}. Spread medio {s.mean():+.0f} bp (tra {s.min():+.0f} e {s.max():+.0f}). "
                 + (f"Il tasso di sconto del settlement {ex} è vicino alla curva governativa {name}."
                    if abs(s.mean()) < 25 else
                    f"Il tasso di sconto del settlement {ex} si discosta dalla curva {name}: riflette una curva "
                    f"interbancaria/swap o un'ipotesi di {ex}. Per il pricing va scelto coerentemente (vedi selettore "
                    "'Sconto')."))
    if rc is not None and rc.overnight is not None:
        L.append(f"{rc.overnight_name} overnight {rc.overnight:.3%} ({rc.overnight_date}).")
    if rc is None:
        L.append(f"Nessuna curva di sconto esterna disponibile per {ext.currency}: si usa solo lo sconto implicito.")
    if "Δ opzioni − future (pti)" in ft and ft["Δ opzioni − future (pti)"].notna().any():
        dd = ft["Δ opzioni − future (pti)"].dropna()
        L.append(f"**Forward**: sulle {len(dd)} scadenze con future {fut} la differenza tra forward delle opzioni e "
                 f"prezzo del future è al massimo {dd.abs().max():.2f} punti: "
                 + ("**coerenza piena** tra mercato delle opzioni e dei future (lo stesso forward)." if dd.abs().max() < 1 else
                    "differenza significativa: verificare i settlement o il DF usato."))
    if ext.total_return:
        L.append("**Indice total return**: i dividendi sono reinvestiti nell'indice, quindi il forward cresce circa al "
                 "tasso di finanziamento e il 'dividend yield' implicito non misura dividendi: è il costo di prestito/"
                 "repo del paniere più l'effetto delle ritenute sui dividendi reinvestiti. Valori vicini a zero sono "
                 "attesi; le sezioni sui future sui dividendi non si applicano.")
    if pdv is not None and not pdv.empty and pdv["rapporto"].notna().any():
        r = pdv.dropna(subset=["rapporto"])
        full = r[r["nota"] == "anno pieno"]
        if len(full):
            L.append(f"**Dividendi**: i dividendi impliciti nei forward sono il {full['rapporto'].median():.0%} (mediana; "
                     f"tra {full['rapporto'].min():.0%} e {full['rapporto'].max():.0%}) dei dividendi lordi prezzati dai "
                     f"future {dfut}. Lo scarto è tipico: il forward incorpora i dividendi **netti** di ritenuta per chi fa "
                     "l'arbitraggio e il costo di repo/prestito del sottostante; per un indice con titoli di più paesi una "
                     "ritenuta media del 15–30% spiega gran parte della differenza.")
            med = full["rapporto"].median()
            out = r[(r["rapporto"] - med).abs() > 0.06]
            if len(out):
                L.append("Periodi anomali: " + ", ".join(f"{p} ({x:.0%})" for p, x in zip(out["periodo"], out["rapporto"]))
                         + " – i settlement di scadenze intermedie poco liquide (giugno/settembre) possono non "
                           "incorporare correttamente i dividendi del periodo: il controllo qualità li segnala, e per un "
                           "pricer conviene usare una curva dividendi lisciata.")
        q = r[r["nota"] == "cumulato trimestrale"]
        if len(q):
            L.append("Stagionalità (cumulati trimestrali dal future): " +
                     ", ".join(f"{p.split('→')[-1].strip()}: {v:.1f}" for p, v in zip(q["periodo"], q["future (lordi)"]))
                     + " punti indice.")
    if repo is not None and not repo.empty:
        L.append(f"**Repo implicito** (dividendi lordi dei future, sconto con la curva {rc.curve_short}): spread b tra "
                 f"{repo['spread repo b (bp)'].min():+.0f} e {repo['spread repo b (bp)'].max():+.0f} bp. Un valore molto "
                 "negativo indica che i dividendi lordi sono troppo alti rispetto a quanto incorporato nel forward "
                 "(effetto fiscale), non un repo reale negativo.")
    if consistency:
        L.append("**Coerenza call/put per curva di sconto** (mediana |IV call − IV put| sugli stessi strike): "
                 + ", ".join(f"{k} {v['mediana |IVc−IVp| (pti)']:.2f} pti" for k, v in consistency.items() if v)
                 + ". Lo sconto implicito (parità put-call) è per costruzione quello che rende coerenti call e put; una "
                 "curva esterna diversa introduce uno scarto tra le due vol.")
    ois = rc.overnight_name if rc is not None else "OIS"
    L.append(f"**Uso per il pricing**: per prodotti coperti con opzioni/future quotati usare il **forward delle opzioni** "
             f"(coincide con il future); scontare i flussi con la propria curva (OIS/{ois} o funding)"
             + ("" if ext.total_return or not ext.div_futures_code else "; usare i future sui dividendi per il rischio dividendi")
             + f". Sconto attualmente usato per le vol implicite: **{discount_label}**.")
    return "\n\n".join(L)
