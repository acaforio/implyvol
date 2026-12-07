"""Sezione "Investimento": cosa si aspetta il mercato, con quale asimmetria, quando e a quale prezzo.

Riunisce in un percorso unico le misure utili a chi deve prendere decisioni (asset allocation, view direzionale,
copertura). Riusa i moduli esistenti (densità, var swap, realizzata, sentiment) e aggiunge:
- risk reversal e butterfly 25Δ (conversione delta → strike sulla superficie e sui settlement grezzi);
- movimento atteso per scadenza (±1σ, straddle ATM) e cono implicito dei prezzi;
- densità risk-neutral confrontata con la lognormale alla stessa vol ATM, probabilità e prezzi delle digitali;
- varianza forward tra scadenze consecutive per isolare eventi;
- costo delle coperture (put, put spread, collar) e lettura dello skew;
- confronto tra la view dell'utente (probabilità, ampiezza) e quella implicita;
- sintesi del regime con percentili sulla storia in cache.

Tutte le misure sono risk-neutral: includono il premio per il rischio e non sono probabilità reali (vedi GUIDE).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri

from .. import black
from ..surface import tenor_to_years
from . import density, realized, sentiment, varswap

TENORS = ["1M", "2M", "3M", "6M", "9M", "1Y", "2Y", "3Y", "5Y"]
D25 = 0.25

# ============================================================================ testi
GUIDE = """**Guida alla lettura**

Le misure di questa sezione descrivono **cosa prezza il mercato oggi**: ampiezza attesa dei movimenti, asimmetria,
calendario del rischio e costo della protezione. Sono più **coincidenti** che anticipatrici: descrivono lo stato,
non sono segnali di trading.

1. **Probabilità risk-neutral ≠ probabilità reali.** La densità implicita include il premio per il rischio: la coda
   sinistra pesante è in parte **avversione al rischio** (chi compra protezione paga più del valore atteso), non solo
   una maggiore probabilità di crollo.
2. **Confronto con la lognormale, non con la normale.** Il riferimento neutro è Black-76 con la vol ATM: è già
   asimmetrico nei prezzi. Lo scarto dalla lognormale misura quanto lo smile aggiunge.
3. **Il cono misura l'ampiezza, non la direzione.** ±1σ dice quanto può muoversi l'indice, non verso dove; per la
   direzione servono probabilità, skew e risk reversal.
4. **Lo skew degli indici è sempre negativo**: conta il livello rispetto alla propria storia. In un crollo sale
   soprattutto la vol ATM e lo skew in moneyness spesso **si appiattisce**; l'evidenza "skew ripido = segnale
   contrarian" è mista.
5. **VRP negativo** (realizzata sopra implicita) compare soprattutto **subito dopo uno shock**: non significa che la
   protezione sia a sconto, ma che il mercato si è mosso più di quanto prezzato.
6. **Un evento binario** (decisione di banca centrale, elezione) dà una densità a due gobbe e uno smile concavo
   intorno all'ATM, non code simmetriche più spesse; con le sole scadenze mensili l'evento si diluisce nella
   varianza forward della scadenza che lo contiene.
7. **Qualità della lettura**: dipende dalla liquidità del prodotto (vedi la nota sui dati in testa alla sezione). Su
   prodotti poco scambiati i settlement sono in gran parte il modello della borsa; le code oltre gli strike quotati
   dipendono dalla politica sulle ali.
8. **Storia disponibile**: percentili e z-score sono calcolati sulle date in cache; con poche settimane sono
   **indicativi**, non statistici."""

DEF_REGIME = """**Sintesi del regime.** Cinque indicatori letti rispetto alla loro storia in cache (percentile: quota di
giorni con valore inferiore; z-score: distanza dalla media in deviazioni standard):
- **livello**: vol ATM a 1 mese;
- **term structure**: vol ATM 1M − 1Y (positiva = *backwardation*, tensione sul breve; negativa = *contango*, normale);
- **skew**: vol 90% − vol 100% a 3 mesi (prezzo relativo della protezione);
- **risk reversal 25Δ** a 3 mesi: vol della call 25Δ − vol della put 25Δ (più negativo = put più care delle call);
- **VRP** a 1 mese: vol ATM implicita − vol realizzata a 21 giorni.
Per confrontare date diverse si usano **misure grezze** dai settlement (interpolazione sulla scadenza quotata più
vicina), le stesse del pannello Sentiment; i valori sulla superficie calibrata sono riportati a fianco.
È una **descrizione dello stato**, non un segnale predittivo."""

DEF_MOVE = """**Quanto si aspetta il mercato.** Per ogni scadenza T con vol ATM σ (strike = forward F):
- **movimento a 1σ** = σ·√T (in % del forward); **banda ±1σ lognormale**: F·exp(−σ²T/2 ± σ√T);
- **straddle ATM** (call + put con K = F): 2·DF·F·(2N(σ√T/2) − 1); in % del forward è il **punto di pareggio** del
  compratore, ≈ 0.8·σ√T: il movimento che il mercato fa pagare;
- **P(dentro la banda)**: probabilità risk-neutral, con lo smile, di chiudere entro ±1σ (68.3% per la lognormale);
- **cono implicito vs realizzato**: la vol implicita per orizzonte confrontata con la distribuzione storica della
  vol realizzata sulla stessa finestra (cono di volatilità, Burghardt–Lane)."""

DEF_ASYM = """**Con quale asimmetria.**
- **Densità risk-neutral vs lognormale**: la densità implicita (Breeden–Litzenberger, dalla superficie) confrontata
  con la lognormale di Black-76 alla **stessa vol ATM**. Lo scarto è l'effetto dello smile: code e asimmetria in più.
- **Probabilità implicite** P(S_T > L) = −(1/DF)·∂C/∂K e **prezzo della digitale** = DF·P (per 1 di nozionale);
  colonna "lognormale" = stessa probabilità senza smile, con la vol ATM.
- **Risk reversal 25Δ** = σ(call 25Δ) − σ(put 25Δ); **butterfly 25Δ** = (σ(call 25Δ) + σ(put 25Δ))/2 − σ_ATM.
  Delta forward di Black con la vol dello smile allo strike (Δ_call = N(d₁), Δ_put = N(d₁) − 1, d₁ = −k/√w + √w/2):
  lo strike 25Δ si trova risolvendo d₁(k) = ±N⁻¹(0.75) sulla superficie. ATM = strike forward.
  Il RR misura l'**asimmetria** (direzione temuta), il BF la **curvatura** (code in entrambe le direzioni)."""

DEF_TIMING = """**Quando.**
- **Term structure ATM**: crescente con la scadenza (*contango*, regime normale) o decrescente (*backwardation*:
  incertezza concentrata sul breve).
- **Varianza forward** tra scadenze quotate consecutive: σ²_fwd = (w₂ − w₁)/(T₂ − T₁) con w = σ²T a moneyness
  forward costante. È la vol che il mercato prezza **solo per quell'intervallo**: una "gobba" rispetto agli intervalli
  vicini segnala un evento atteso (banca centrale, elezioni, dati macro, stagione dei dividendi).
  Soglia di segnalazione: 1.5 punti di vol o il 10% sopra la media degli intervalli adiacenti."""

DEF_PRICE = """**A quale prezzo.**
- **Premio per il rischio di varianza (VRP)**: vol implicita (ATM o var swap) − vol realizzata sulla finestra
  corrispondente (Carr–Wu). Positivo in media: chi vende volatilità chiede un premio per il rischio di crash.
- **Costo delle coperture** per tenor, strike in % dello spot:
  - **put** K₁: premio, vol pagata e **costo dello skew** (premio con la vol allo strike − premio con la vol ATM);
  - **put spread** K₁/K₂: si compra la put K₁ e si vende la put K₂ < K₁; protezione massima K₁ − K₂. Lo skew
    **favorisce** il verticale: la put venduta è più lontana e ha vol più alta (si vende la vol più cara);
  - **collar** K₁/K_c: put K₁ comprata, call K_c venduta; limita il rialzo sopra K_c. Lo skew è **contro**:
    si vende la call, con vol più bassa di quella della put comprata. **Collar a costo zero**: lo strike della call
    che finanzia la put."""

DEF_APPLICATIONS = """**Applicazioni.**
- **Asset allocation**: lettura del regime (rischio, avversione al rischio, evento) dagli indicatori sopra.
- **View direzionale**: la probabilità che l'utente assegna a un livello confrontata con quella implicita. Se la
  tua probabilità è più alta di quella del mercato, la digitale (o un call/put spread stretto intorno al livello)
  costa meno di quanto vale per te. Va distinta l'**ampiezza** (trade di vol: straddle, se ti aspetti un movimento
  più grande del punto di pareggio) dalla **direzione** (verticali, digitali).
- **Copertura**: confronto tra put, put spread e collar sullo stesso tenor."""

DEFINITIONS = {"regime": DEF_REGIME, "movimento": DEF_MOVE, "asimmetria": DEF_ASYM, "tempo": DEF_TIMING,
               "prezzo": DEF_PRICE, "applicazioni": DEF_APPLICATIONS}


# ============================================================================ 25Δ
def _w(vs, k, T):
    return float(vs.total_var(np.asarray([k], float), np.asarray([T], float))[0])


def strike_for_delta(vs, T: float, delta: float) -> float:
    """Log-moneyness k = ln(K/F) dell'opzione con delta forward `delta` (call > 0, put < 0), con la vol dello smile.
    NaN se non c'è soluzione nell'intervallo k ∈ [−3, 2]."""
    target = ndtri(delta) if delta > 0 else ndtri(1 + delta)   # N(d1) = Δc oppure Δp + 1

    def f(k):
        w = max(_w(vs, k, T), 1e-12)
        return (-k / np.sqrt(w) + np.sqrt(w) / 2) - target

    lo, hi = -3.0, 2.0
    try:
        return float(brentq(f, lo, hi, xtol=1e-10)) if f(lo) * f(hi) < 0 else np.nan
    except ValueError:
        return np.nan


def rr_bf(vs, T: float, delta: float = D25) -> dict:
    kc, kp = strike_for_delta(vs, T, delta), strike_for_delta(vs, T, -delta)
    F = float(vs.curve.forward(T))
    vc = np.sqrt(_w(vs, kc, T) / T) if np.isfinite(kc) else np.nan
    vp = np.sqrt(_w(vs, kp, T) / T) if np.isfinite(kp) else np.nan
    atm = float(vs.vol_k(0.0, T))
    return {"T": T, "F": F, "K put 25Δ": F * np.exp(kp), "K call 25Δ": F * np.exp(kc),
            "put 25Δ % F": np.exp(kp) * 100, "call 25Δ % F": np.exp(kc) * 100,
            "vol put 25Δ %": vp * 100, "vol ATM %": atm * 100, "vol call 25Δ %": vc * 100,
            "RR 25Δ (pti)": (vc - vp) * 100, "BF 25Δ (pti)": ((vc + vp) / 2 - atm) * 100}


def rr_bf_table(vs, tenors=None) -> pd.DataFrame:
    rows = []
    for t in tenors or TENORS:
        T = tenor_to_years(t)
        v = {m: float(vs.vol_k(np.log(m), T)) for m in (0.9, 1.1)}
        rows.append({"tenor": t, **rr_bf(vs, T), "skew 90−110 (pti)": (v[0.9] - v[1.1]) * 100})
    return pd.DataFrame(rows)


def raw_rr_bf(p: pd.DataFrame, T_target: float, delta: float = D25) -> dict:
    """RR e BF 25Δ grezzi dai settlement di una data (catena arricchita da sentiment.enrich): scadenza quotata più
    vicina a T_target, interpolazione lineare della vol in delta sulle put e sulle call OTM."""
    q = p[p["otm"] & (p["settle"] >= 0.5) & p["iv"].notna() & (p["T"] > 0.03)]
    nan = {"RR": np.nan, "BF": np.nan}
    if q.empty:
        return nan
    Ts = q["T"].unique()
    T = Ts[np.argmin(np.abs(np.log(Ts / T_target)))]
    s = q[q["T"] == T]
    c = s[s["cp"] == "C"].sort_values("delta")
    pu = s[s["cp"] == "P"].sort_values("delta")
    if len(c) < 2 or len(pu) < 2:
        return nan
    if not (c["delta"].min() <= delta <= c["delta"].max() and pu["delta"].min() <= -delta <= pu["delta"].max()):
        return nan
    vc = float(np.interp(delta, c["delta"], c["iv"]))
    vp = float(np.interp(-delta, pu["delta"], pu["iv"]))
    atm = sentiment._raw_vol(p, T, 1.0)
    return {"RR": (vc - vp) * 100, "BF": ((vc + vp) / 2 - atm) * 100 if np.isfinite(atm) else np.nan}


# ============================================================================ movimento atteso
def expected_moves(vs, tenors=None) -> pd.DataFrame:
    rows = []
    for t in tenors or TENORS:
        T = tenor_to_years(t)
        F, DF = float(vs.curve.forward(T)), float(vs.curve.df(T))
        s = float(vs.vol_k(0.0, T))
        sd = s * np.sqrt(T)
        lo, hi = F * np.exp(-sd * sd / 2 - sd), F * np.exp(-sd * sd / 2 + sd)
        straddle = 2 * DF * F * (2 * ndtr(sd / 2) - 1)
        p_in = density.prob_level(vs, T, lo)["P(S_T > L)"] - density.prob_level(vs, T, hi)["P(S_T > L)"]
        rows.append({"tenor": t, "T": T, "giorni": int(round(T * 365)), "forward": F, "vol ATM %": s * 100,
                     "movimento 1σ %": sd * 100, "banda −1σ": lo, "banda +1σ": hi,
                     "straddle ATM (pti)": straddle, "pareggio straddle %": straddle / DF / F * 100,
                     "P(dentro ±1σ) %": p_in * 100,
                     "vol var swap %": np.sqrt(varswap.var_strike_surface(vs, T)) * 100})
    return pd.DataFrame(rows)


def cone_comparison(cone_df: pd.DataFrame, vs) -> pd.DataFrame:
    """Cono della realizzata (per finestra) e vol implicita ATM/var swap sull'orizzonte corrispondente."""
    rows = []
    for w, n in realized.WINDOWS.items():
        if cone_df is None or cone_df.empty or w not in cone_df.index or cone_df.loc[w, "n oss."] < 10:
            continue   # finestra senza storia sufficiente
        T = n / 252
        c = cone_df.loc[w]
        atm = float(vs.vol_k(0.0, T))
        rows.append({"finestra": w, "T": T, "min %": c["min"] * 100, "25% %": c["25%"] * 100,
                     "mediana %": c["mediana"] * 100, "75% %": c["75%"] * 100, "max %": c["max"] * 100,
                     "realizzata attuale %": c["attuale"] * 100, "implicita ATM %": atm * 100,
                     "var swap %": np.sqrt(varswap.var_strike_surface(vs, T)) * 100,
                     "implicita nel cono": realized._pct_in_cone(c, atm), "n oss.": int(c["n oss."])})
    return pd.DataFrame(rows)


# ============================================================================ asimmetria
def density_vs_lognormal(vs, T: float) -> pd.DataFrame:
    d = density.rnd(vs, T)
    F = float(vs.curve.forward(T))
    s = float(vs.vol_k(0.0, T))
    sd = s * np.sqrt(T)
    x = (np.log(d["K"] / F) + sd * sd / 2) / sd
    d["lognormale"] = np.exp(-0.5 * x * x) / (d["K"] * sd * np.sqrt(2 * np.pi))
    d["prob_above_lognormale"] = ndtr(-x)
    return d


def tail_table(d: pd.DataFrame, levels=(0.7, 0.8, 0.9, 1.1, 1.2, 1.3)) -> pd.DataFrame:
    """Probabilità delle code a moneyness forward fissa: risk-neutral (smile) contro lognormale (vol ATM)."""
    rows = []
    for m in levels:
        pa = float(np.interp(m, d["moneyness"], d["prob_above"]))
        pl = float(np.interp(m, d["moneyness"], d["prob_above_lognormale"]))
        below = m < 1
        p_rn, p_ln = (1 - pa, 1 - pl) if below else (pa, pl)
        rows.append({"evento": f"S_T {'<' if below else '>'} {m:.0%} F", "risk-neutral %": p_rn * 100,
                     "lognormale %": p_ln * 100, "rapporto": p_rn / p_ln if p_ln > 0 else np.nan})
    return pd.DataFrame(rows)


def probabilities(vs, T: float, levels, spot: float | None = None) -> pd.DataFrame:
    DF = float(vs.curve.df(T))
    F = float(vs.curve.forward(T))
    s = float(vs.vol_k(0.0, T))
    sd = s * np.sqrt(T)
    rows = []
    for L in levels:
        pr = density.prob_level(vs, T, float(L))
        p_ln = float(ndtr((-np.log(L / F) - sd * sd / 2) / sd))
        rows.append({"livello": float(L), "% spot": L / spot * 100 if spot else np.nan, "% forward": L / F * 100,
                     "P(S_T > L) %": pr["P(S_T > L)"] * 100, "P(S_T < L) %": pr["P(S_T < L)"] * 100,
                     "P(S_T > L) lognormale %": p_ln * 100,
                     "digitale call (% nozionale)": DF * pr["P(S_T > L)"] * 100,
                     "digitale put (% nozionale)": DF * pr["P(S_T < L)"] * 100})
    return pd.DataFrame(rows)


# ============================================================================ tempo
def forward_variance(vs, hump_pts: float = 1.5, hump_rel: float = 0.10) -> pd.DataFrame:
    """Vol forward ATM tra scadenze quotate consecutive e segnalazione delle "gobbe" (eventi)."""
    Ts, ex = np.asarray(vs.Ts, float), list(vs.expiries)
    w = np.array([float(vs.total_var(np.array([0.0]), np.array([T]))[0]) for T in Ts])
    rows = []
    for i in range(len(Ts)):
        T0, w0 = (0.0, 0.0) if i == 0 else (Ts[i - 1], w[i - 1])
        fv = (w[i] - w0) / (Ts[i] - T0)
        rows.append({"da": "oggi" if i == 0 else str(ex[i - 1]), "a": str(ex[i]), "T": Ts[i],
                     "vol ATM %": np.sqrt(w[i] / Ts[i]) * 100,
                     "vol forward %": np.sqrt(fv) * 100 if fv > 0 else np.nan})
    df = pd.DataFrame(rows)
    v = df["vol forward %"].to_numpy()
    gob = np.full(len(v), np.nan)
    for i in range(len(v)):
        nb = [v[j] for j in (i - 1, i + 1) if 0 <= j < len(v) and np.isfinite(v[j])]
        if nb and np.isfinite(v[i]):
            gob[i] = v[i] - np.mean(nb)
    df["gobba (pti)"] = gob
    ref = np.nanmean(v) if np.isfinite(v).any() else 0
    df["evento?"] = [bool(np.isfinite(g) and g > max(hump_pts, hump_rel * ref)) for g in gob]
    return df


def term_shape(mv: pd.DataFrame) -> dict:
    a = mv.set_index("tenor")["vol ATM %"]
    get = lambda t: float(a[t]) if t in a.index else np.nan  # noqa: E731
    s1, s3, s12 = get("1M"), get("3M"), get("1Y")
    shape = ("backwardation" if s1 > s12 + 0.25 else "contango" if s1 < s12 - 0.25 else "piatta")
    return {"1M": s1, "3M": s3, "1Y": s12, "1M−3M (pti)": s1 - s3, "3M−1Y (pti)": s3 - s12, "forma": shape}


# ============================================================================ prezzo e coperture
def _price(vs, K, T, cp, sigma=None):
    F, DF = float(vs.curve.forward(T)), float(vs.curve.df(T))
    s = float(vs.vol_k(np.log(K / F), T)) if sigma is None else sigma
    return float(black.price(F, K, T, s, DF, cp)), s


def zero_cost_call(vs, T: float, put_premium: float) -> float:
    """Strike della call venduta che finanzia esattamente la put (collar a costo zero); NaN se non esiste."""
    F = float(vs.curve.forward(T))
    f = lambda K: _price(vs, K, T, "C")[0] - put_premium  # noqa: E731
    lo, hi = F * 0.8, F * 3.0
    try:
        return float(brentq(f, lo, hi, xtol=1e-6 * F)) if f(lo) * f(hi) < 0 else np.nan
    except ValueError:
        return np.nan


def hedge_costs(vs, spot: float, tenors=None, put_k: float = 0.95, spread_k: float = 0.80,
                call_k: float = 1.05) -> pd.DataFrame:
    """Put, put spread e collar per tenor; strike in frazione dello spot, costi in % dello spot."""
    rows = []
    for t in tenors or ["1M", "3M", "6M", "1Y", "2Y"]:
        T = tenor_to_years(t)
        K1, K2, Kc = put_k * spot, spread_k * spot, call_k * spot
        F = float(vs.curve.forward(T))
        p1, s1 = _price(vs, K1, T, "P")
        p1_atm, _ = _price(vs, K1, T, "P", float(vs.vol_k(0.0, T)))
        p2, s2 = _price(vs, K2, T, "P")
        c, sc = _price(vs, Kc, T, "C")
        kz = zero_cost_call(vs, T, p1)
        rows.append({"tenor": t, "T": T,
                     "put % S": p1 / spot * 100, "vol put %": s1 * 100,
                     "costo skew put % S": (p1 - p1_atm) / spot * 100,
                     "put spread % S": (p1 - p2) / spot * 100, "protezione max spread % S": (K1 - K2) / spot * 100,
                     "vol venduta − comprata spread (pti)": (s2 - s1) * 100,
                     "collar % S": (p1 - c) / spot * 100, "vol call venduta %": sc * 100,
                     "vol venduta − comprata collar (pti)": (sc - s1) * 100,
                     "call collar costo zero % S": kz / spot * 100 if np.isfinite(kz) else np.nan,
                     "forward % S": F / spot * 100})
    return pd.DataFrame(rows)


# ============================================================================ view dell'utente
def view_check(vs, T: float, level: float, user_prob_above: float) -> dict:
    pr = density.prob_level(vs, T, level)
    DF = float(vs.curve.df(T))
    p_mkt = pr["P(S_T > L)"]
    return {"livello": level, "T": T, "P mercato (S_T > L)": p_mkt, "P utente (S_T > L)": user_prob_above,
            "differenza (pp)": (user_prob_above - p_mkt) * 100,
            "digitale call: prezzo": DF * p_mkt, "digitale call: valore per te": DF * user_prob_above,
            "digitale put: prezzo": DF * (1 - p_mkt), "digitale put: valore per te": DF * (1 - user_prob_above)}


def vol_view(vs, T: float, user_move_pct: float) -> dict:
    """Ampiezza: movimento assoluto atteso dall'utente (in % del forward) contro il pareggio dello straddle ATM."""
    F, DF = float(vs.curve.forward(T)), float(vs.curve.df(T))
    s = float(vs.vol_k(0.0, T))
    sd = s * np.sqrt(T)
    be = 2 * (2 * ndtr(sd / 2) - 1) * 100            # pareggio in % del forward
    # vol coerente con il movimento assoluto medio dell'utente: E|ln S/F| ≈ σ√T·√(2/π)
    implied_user_vol = user_move_pct / 100 / np.sqrt(T) / np.sqrt(2 / np.pi)
    return {"T": T, "vol ATM %": s * 100, "pareggio straddle %": be, "movimento utente %": user_move_pct,
            "vol equivalente utente %": implied_user_vol * 100,
            "differenza vol (pti)": (implied_user_vol - s) * 100}


# ============================================================================ regime e storia
REGIME_COLS = {"vol ATM 1M grezza": "livello vol ATM 1M (%)", "inclinazione 1M−1Y (pti)": "term structure 1M−1Y (pti)",
               "skew 3M 90-100 (pti)": "skew 3M 90−100 (pti)", "RR 25Δ 3M (pti)": "risk reversal 25Δ 3M (pti)",
               "VRP 1M (pti)": "VRP 1M (pti)"}


def history_table(ts: pd.DataFrame, enriched: dict, spot_series: pd.Series | None) -> pd.DataFrame:
    """Serie degli indicatori del regime per data, dai settlement grezzi (riusa sentiment.series)."""
    h = ts[[c for c in ("vol ATM 1M grezza", "vol ATM 1Y grezza", "inclinazione 1M−1Y (pti)",
                        "skew 3M 90-100 (pti)") if c in ts]].copy()
    for c in ("vol ATM 1M grezza", "vol ATM 1Y grezza"):
        if c in h:
            h[c] = h[c] * 100
    h["RR 25Δ 3M (pti)"] = [raw_rr_bf(enriched[d], 0.25)["RR"] if d in enriched else np.nan for d in h.index]
    h["BF 25Δ 3M (pti)"] = [raw_rr_bf(enriched[d], 0.25)["BF"] if d in enriched else np.nan for d in h.index]
    h["VRP 1M (pti)"] = np.nan
    if spot_series is not None and len(spot_series) > 22:
        rv = realized.realized(spot_series)
        if "1M (21g)" in rv:
            r21 = rv["1M (21g)"].copy()
            r21.index = pd.to_datetime(r21.index)
            for d in h.index:
                past = r21[r21.index <= pd.Timestamp(d)].dropna()
                if len(past) and pd.notna(h.loc[d, "vol ATM 1M grezza"]):
                    h.loc[d, "VRP 1M (pti)"] = h.loc[d, "vol ATM 1M grezza"] - past.iloc[-1] * 100
    return h


def _state(ind: str, v: float, pct: float) -> tuple[str, str]:
    """(stato, lettura) di un indicatore dato il valore odierno e il percentile."""
    hi, lo = pct >= 80, pct <= 20
    if ind.startswith("vol ATM 1M"):
        return (("alto", "volatilità sopra la norma: il mercato prezza movimenti ampi") if hi else
                ("basso", "volatilità compressa: protezione relativamente economica in assoluto") if lo else
                ("nella norma", "livello di volatilità in linea con la storia recente"))
    if ind.startswith("inclinazione"):
        return (("backwardation", "vol a breve sopra quella a 1 anno: tensione concentrata sul breve")
                if v > 0 else ("contango", "vol crescente con la scadenza: regime normale"))
    if ind.startswith("skew"):
        return (("ripido", "protezione sui ribassi più cara del solito rispetto all'ATM") if hi else
                ("piatto", "protezione relativamente meno cara del solito rispetto all'ATM") if lo else
                ("nella norma", "skew in linea con la storia"))
    if ind.startswith("RR"):
        return (("put molto care", "risk reversal più negativo del solito: domanda di protezione") if lo else
                ("put meno care", "risk reversal meno negativo del solito: poca domanda di protezione") if hi else
                ("nella norma", "asimmetria in linea con la storia"))
    if ind.startswith("VRP"):
        return (("negativo", "realizzata sopra implicita: tipico subito dopo uno shock") if v < 0 else
                ("ampio", "implicita molto sopra la realizzata: volatilità cara rispetto ai movimenti") if hi else
                ("positivo", "premio per il rischio di varianza nella norma"))
    return ("", "")


def regime(hist: pd.DataFrame) -> pd.DataFrame:
    mon = sentiment.monitor_table(hist, list(REGIME_COLS))
    if mon.empty:
        return mon
    n = {c: int(hist[c].notna().sum()) for c in REGIME_COLS if c in hist}
    rows = []
    for _, r in mon.iterrows():
        st_, rd = _state(r["indicatore"], r["oggi"], r["percentile"])
        rows.append({"indicatore": REGIME_COLS[r["indicatore"]], "oggi": r["oggi"], "Δ 5g": r["Δ 5g"],
                     "min": r["min"], "max": r["max"], "percentile": r["percentile"], "z-score": r["z-score"],
                     "date": n.get(r["indicatore"], 0), "stato": st_, "lettura": rd})
    return pd.DataFrame(rows)


def regime_label(reg: pd.DataFrame, events: pd.DataFrame | None = None) -> str:
    st_ = dict(zip(reg["indicatore"], reg["stato"])) if len(reg) else {}
    lvl = st_.get(REGIME_COLS["vol ATM 1M grezza"], "")
    term = st_.get(REGIME_COLS["inclinazione 1M−1Y (pti)"], "")
    sk = st_.get(REGIME_COLS["skew 3M 90-100 (pti)"], "")
    rr = st_.get(REGIME_COLS["RR 25Δ 3M (pti)"], "")
    vrp = st_.get(REGIME_COLS["VRP 1M (pti)"], "")
    ev = events is not None and bool(events["evento?"].any())
    if term == "backwardation" or lvl == "alto":
        lab = "stress"
    elif lvl == "basso" and term == "contango":
        lab = "calma"
    else:
        lab = "normale"
    if sk == "ripido" or rr == "put molto care":
        lab += " con domanda di protezione"
    if vrp == "negativo":
        lab += ", dopo uno shock"
    if ev:
        lab += ", evento atteso"
    return lab


# ============================================================================ qualità della lettura
def data_note(chain: pd.DataFrame, n_dates: int, exchange: str = "Eurex") -> tuple[str, str]:
    """(testo, gravità) sulla qualità della lettura: liquidità del prodotto e storia disponibile."""
    oi = float(chain["open_interest"].sum())
    vol = float(chain["volume"].sum())
    traded = int((chain["volume"] > 0).sum())
    parts = []
    sev = "info"
    if oi <= 0 or traded == 0:
        parts.append(f"Nessuna serie scambiata nella giornata (open interest totale {oi:,.0f}): i settlement sono il "
                     f"**modello di {exchange}**, non prezzi di mercato. La lettura descrive quel modello; le misure di "
                     "sentiment e di asimmetria vanno prese con molta cautela.")
        sev = "monitor"
    elif traded < 10:
        parts.append(f"Solo {traded} serie scambiate nella giornata (volume {vol:,.0f}, open interest {oi:,.0f}): gran "
                     f"parte dei settlement è il modello di {exchange}. Livelli e forma generale sono affidabili, i dettagli "
                     "delle code meno.")
        sev = "monitor"
    else:
        parts.append(f"{traded} serie scambiate nella giornata (volume {vol:,.0f} contratti, open interest {oi:,.0f}): "
                     "prodotto liquido, settlement aderenti al mercato nella zona quotata.")
    if n_dates < 20:
        parts.append(f"Storia in cache: {n_dates} date. Percentili e z-score sono **indicativi** "
                     "(scaricare altre sedute da *Mercato → Variazioni tra date*).")
        sev = "monitor"
    else:
        parts.append(f"Storia in cache: {n_dates} date (percentili su circa {n_dates / 21:.0f} mesi di sedute).")
    return " ".join(parts), sev


# ============================================================================ spiegazioni
def _f(x, fmt="{:.1f}"):
    return fmt.format(x) if x is not None and np.isfinite(x) else "n.d."


def explain_regime(reg: pd.DataFrame, label: str, surf: dict | None = None) -> str:
    if reg is None or reg.empty:
        return ("Storia insufficiente per leggere il regime: servono almeno 3 date in cache "
                "(*Mercato → Variazioni tra date*).")
    lines = [f"Regime: **{label}**. È una descrizione dello stato attuale rispetto alla storia in cache, non una "
             "previsione."]
    for _, r in reg.iterrows():
        if np.isfinite(r["oggi"]):
            lines.append(f"- {r['indicatore']}: **{r['oggi']:.2f}** ({r['percentile']:.0f}° percentile su "
                         f"{r['date']} date) → *{r['stato']}*: {r['lettura']}.")
    if surf:
        lines.append(f"Sulla superficie calibrata: vol ATM 1M {_f(surf.get('atm1m'))}%, 1Y {_f(surf.get('atm1y'))}%, "
                     f"RR 25Δ 3M {_f(surf.get('rr3m'), '{:+.2f}')} pti, BF 25Δ 3M {_f(surf.get('bf3m'), '{:.2f}')} pti.")
    if reg["date"].max() < 20:
        lines.append("⚠️ Con meno di 20 date i percentili sono indicativi.")
    return "\n\n".join(lines)


def explain_move(mv: pd.DataFrame, cc: pd.DataFrame | None, spot: float | None, ccy: str = "EUR") -> str:
    m = mv.set_index("tenor")
    lines = []
    for t in [x for x in ("1M", "3M", "1Y") if x in m.index]:
        r = m.loc[t]
        lines.append(f"- **{t}**: vol ATM {r['vol ATM %']:.1f}% → movimento a 1σ **±{r['movimento 1σ %']:.1f}%**, "
                     f"banda {r['banda −1σ']:,.0f} – {r['banda +1σ']:,.0f}; lo straddle ATM costa "
                     f"{r['straddle ATM (pti)']:,.1f} punti, pareggio a **±{r['pareggio straddle %']:.1f}%**; "
                     f"probabilità risk-neutral di chiudere nella banda {r['P(dentro ±1σ) %']:.0f}% "
                     "(68% per la lognormale).")
    out = ["Il mercato prezza questi movimenti (ampiezza, non direzione):", *lines]
    pin = m["P(dentro ±1σ) %"]
    if len(pin) and (pin > 69).mean() > 0.5:
        out.append("La probabilità di restare nella banda supera il 68% della lognormale: lo smile concentra massa "
                   "intorno al forward e la sposta nelle code (curtosi), tipico degli indici.")
    if cc is not None and not cc.empty:
        c = cc.set_index("finestra")
        parts = [f"{w}: implicita {r['implicita ATM %']:.1f}% contro realizzata {r['realizzata attuale %']:.1f}% "
                 f"({r['implicita nel cono']} del cono)" for w, r in c.iterrows()]
        out.append("Cono: " + "; ".join(parts) + ".")
        if c["n oss."].min() < 60:
            out.append("⚠️ Storico dello spot corto: il cono della realizzata è poco rappresentativo.")
    return "\n\n".join(out)


def explain_asymmetry(tails: pd.DataFrame, rr: pd.DataFrame, mom: dict, label: str, rr_pct: float | None = None) -> str:
    t = tails.set_index("evento")
    lines = [f"Scadenza **{label}**: skewness implicita {mom['skewness']:.2f}, curtosi in eccesso "
             f"{mom['kurtosis eccesso']:.2f}."]
    lo = [i for i in t.index if "<" in i]
    hi = [i for i in t.index if ">" in i]
    if lo:
        r = t.loc[lo[0]]
        lines.append(f"Coda sinistra: P({lo[0][4:].replace(' F', ' del forward')}) = **{r['risk-neutral %']:.1f}%** contro {r['lognormale %']:.1f}% "
                     f"della lognormale con la stessa vol ATM (×{r['rapporto']:.2f}).")
    if hi:
        r = t.loc[hi[-1]]
        lines.append(f"Coda destra: P({hi[-1][4:].replace(' F', ' del forward')}) = **{r['risk-neutral %']:.1f}%** contro {r['lognormale %']:.1f}% "
                     f"(×{r['rapporto']:.2f}).")
    mid = [i for i in t.index if "90%" in i or "110%" in i]
    if lo and mid and t.loc[lo[0], "rapporto"] > 1 > t.loc[mid[0], "rapporto"]:
        lines.append("Forma tipica degli indici: ribassi moderati (−10%) **meno** probabili della lognormale, crolli "
                     "**più** probabili; la massa si sposta intorno e sopra il forward (mediana sopra il forward).")
    rrv = rr.set_index("tenor")
    if "3M" in rrv.index and "1Y" in rrv.index:
        a, b = rrv.loc["3M"], rrv.loc["1Y"]
        lines.append(f"Risk reversal 25Δ: 3M {a['RR 25Δ (pti)']:+.2f} pti, 1Y {b['RR 25Δ (pti)']:+.2f} pti; "
                     f"butterfly 25Δ: 3M {a['BF 25Δ (pti)']:.2f}, 1Y {b['BF 25Δ (pti)']:.2f} pti. "
                     + ("Le put 25Δ costano più delle call 25Δ: il mercato teme i ribassi più dei rialzi."
                        if a["RR 25Δ (pti)"] < 0 else "Le call costano quanto o più delle put: asimmetria inusuale."))
    if rr_pct is not None and np.isfinite(rr_pct):
        lines.append(f"Il RR 25Δ 3M grezzo è al {rr_pct:.0f}° percentile della storia in cache.")
    lines.append("Ricorda: parte dell'eccesso di coda sinistra è premio per il rischio, non probabilità reale.")
    return "\n\n".join(lines)


def explain_timing(shape: dict, fv: pd.DataFrame) -> str:
    lines = [f"Term structure ATM: 1M {_f(shape['1M'])}%, 3M {_f(shape['3M'])}%, 1Y {_f(shape['1Y'])}% → "
             f"**{shape['forma']}**" + {"backwardation": ": l'incertezza è concentrata sul breve (stress o evento "
                                                         "vicino).",
                                        "contango": ": regime normale, l'incertezza cresce con l'orizzonte.",
                                        "piatta": ": nessuna preferenza marcata tra breve e lungo."}[shape["forma"]]]
    ev = fv[fv["evento?"]]
    if len(ev):
        lines.append("Varianza forward con gobba (possibile evento prezzato): " + "; ".join(
            f"{r['da']} → {r['a']}: vol forward {r['vol forward %']:.1f}% ({r['gobba (pti)']:+.1f} pti sugli "
            "intervalli vicini)" for _, r in ev.iterrows()) + ".")
    else:
        lines.append("Nessuna gobba marcata nella varianza forward tra scadenze consecutive: il rischio prezzato è "
                     "distribuito in modo regolare nel tempo.")
    if fv["vol forward %"].isna().any():
        lines.append("⚠️ Varianza forward negativa su qualche intervallo: arbitraggio di calendar nella superficie.")
    lines.append("Con le sole scadenze mensili un evento si diluisce nell'intervallo che lo contiene.")
    return "\n\n".join(lines)


def explain_price(vrp_df: pd.DataFrame | None, hc: pd.DataFrame, put_k: float, spread_k: float, call_k: float,
                  include_vrp: bool = True) -> str:
    lines = []
    if not include_vrp:
        pass
    elif vrp_df is not None and not vrp_df.empty:
        v = vrp_df.set_index("tenor")
        lines.append("VRP (implicita ATM − realizzata): " + ", ".join(
            f"{t} {r['VRP ATM (pti)']:+.1f} pti" for t, r in v.iterrows()) + ". "
            + ("Positivo ovunque: la volatilità si paga più di quanto si è realizzata, situazione normale."
               if (v["VRP ATM (pti)"] > 0).all() else
               "Negativo su qualche tenor: il mercato si è mosso più di quanto prezzato (tipico dopo uno shock)."))
    else:
        lines.append("VRP non disponibile: storico dello spot insufficiente.")
    h = hc.set_index("tenor")
    t = "1Y" if "1Y" in h.index else h.index[-1]
    r = h.loc[t]
    lines.append(f"Coperture a {t}: put {put_k:.0%} {r['put % S']:.2f}% dello spot (vol {r['vol put %']:.1f}%, di cui "
                 f"{r['costo skew put % S']:+.2f}% dovuto allo skew); put spread {put_k:.0%}/{spread_k:.0%} "
                 f"{r['put spread % S']:.2f}% per una protezione massima del {r['protezione max spread % S']:.0f}%; "
                 f"collar {put_k:.0%}/{call_k:.0%} {r['collar % S']:+.2f}%.")
    lines.append(("Put spread: si vende vol più cara di quella comprata "
                  f"({r['vol venduta − comprata spread (pti)']:+.1f} pti), lo skew **favorisce** il verticale. ")
                 if r["vol venduta − comprata spread (pti)"] > 0 else
                 "Put spread: la put venduta ha vol più bassa di quella comprata, lo skew non aiuta. ")
    lines.append(("Collar: la call venduta ha vol più bassa della put comprata "
                  f"({r['vol venduta − comprata collar (pti)']:+.1f} pti), lo skew è **contro** chi lo costruisce"
                  if r["vol venduta − comprata collar (pti)"] < 0 else
                  "Collar: la call venduta ha vol più alta della put comprata, condizione inusuale")
                 + (f"; il collar a costo zero richiede di vendere la call al {r['call collar costo zero % S']:.0f}% "
                    "dello spot." if np.isfinite(r["call collar costo zero % S"]) else "."))
    return "\n\n".join(lines)


def explain_view(vc: dict, vv: dict | None = None) -> str:
    d = vc["differenza (pp)"]
    lines = [f"Livello {vc['livello']:,.0f} a T = {vc['T']:.2f} anni: probabilità implicita di chiudere sopra "
             f"**{vc['P mercato (S_T > L)']:.1%}**, la tua **{vc['P utente (S_T > L)']:.1%}** ({d:+.1f} punti)."]
    if d > 2:
        lines.append(f"La tua view è più rialzista del mercato sul livello: la digitale call costa "
                     f"{vc['digitale call: prezzo']:.3f} per 1 di nozionale e per te vale {vc['digitale call: valore per te']:.3f}. "
                     "Strumenti direzionali coerenti: digitale call o call spread stretto intorno al livello.")
    elif d < -2:
        lines.append(f"La tua view è più ribassista del mercato sul livello: la digitale put costa "
                     f"{vc['digitale put: prezzo']:.3f} e per te vale {vc['digitale put: valore per te']:.3f}. "
                     "Strumenti coerenti: digitale put o put spread intorno al livello. Attenzione: le probabilità di "
                     "ribasso implicite includono il premio per il rischio, quindi una tua probabilità più bassa di "
                     "quella del mercato è la norma, non per forza un'occasione.")
    else:
        lines.append("La tua probabilità è vicina a quella implicita: nessun vantaggio direzionale evidente.")
    if vv:
        dv = vv["differenza vol (pti)"]
        lines.append(f"Ampiezza: ti aspetti un movimento medio del {vv['movimento utente %']:.1f}% (vol equivalente "
                     f"{vv['vol equivalente utente %']:.1f}%) contro una vol ATM di {vv['vol ATM %']:.1f}% e un pareggio "
                     f"dello straddle di ±{vv['pareggio straddle %']:.1f}%. "
                     + ("Ti aspetti più movimento di quanto prezzato: è un trade di **vol** (comprare straddle), "
                        "indipendente dalla direzione." if dv > 1 else
                        "Ti aspetti meno movimento di quanto prezzato: vendere vol (straddle) ha rischio di coda "
                        "illimitato; strutture con perdita limitata (iron butterfly) sono più adatte." if dv < -1 else
                        "Il movimento che ti aspetti è in linea con quello prezzato."))
    return "\n\n".join(lines)


def explain_allocation(label: str, reg: pd.DataFrame, events: pd.DataFrame | None) -> str:
    lines = [f"Regime **{label}**."]
    if "stress" in label:
        lines.append("Rischio: volatilità alta o curva invertita; il mercato prezza movimenti ampi a breve. In asset "
                     "allocation è il contesto in cui la protezione costa di più: valutare verticali (put spread) "
                     "invece di put secche e scadenze più lunghe, dove la vol è più bassa.")
    elif "calma" in label:
        lines.append("Rischio: volatilità bassa e curva in contango; la protezione costa poco in assoluto. Storicamente "
                     "è il momento in cui coprirsi è più economico, anche se la vol bassa non anticipa da sola uno shock.")
    else:
        lines.append("Rischio: livello e forma della curva nella norma.")
    if "domanda di protezione" in label:
        lines.append("Avversione al rischio: skew o risk reversal sopra la norma; le put costano relativamente di più. "
                     "Chi vende protezione (es. strutturati con capitale condizionato) incassa di più.")
    if "dopo uno shock" in label:
        lines.append("Dopo uno shock: la realizzata recente supera l'implicita. La vol implicita è già scesa: non è "
                     "detto che la protezione sia a sconto, il mercato sconta che i movimenti si calmino.")
    if events is not None and events["evento?"].any():
        e = events[events["evento?"]].iloc[0]
        lines.append(f"Evento: varianza forward concentrata tra {e['da']} e {e['a']}; coperture o strutture che "
                     "scavalcano quella data ne pagano il premio.")
    lines.append("È una lettura dello stato attuale, non una previsione.")
    return "\n\n".join(lines)


__all__ = ["GUIDE", "DEFINITIONS", "strike_for_delta", "rr_bf", "rr_bf_table", "raw_rr_bf", "expected_moves",
           "cone_comparison", "density_vs_lognormal", "tail_table", "probabilities", "forward_variance",
           "term_shape", "zero_cost_call", "hedge_costs", "view_check", "vol_view", "history_table", "regime",
           "regime_label", "data_note"]
