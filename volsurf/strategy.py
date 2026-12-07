"""Strategy builder: strutture di opzioni quotate (più future e zero coupon) prezzate sui settlement e sulla superficie.

Una strategia è un elenco di gambe (`Leg`): call, put, future o zero coupon, con strike, scadenza e quantità
(contratti = lotti, > 0 acquisto, < 0 vendita). Per ogni gamba:
- prezzo di **mercato** = settlement della serie quotata (stesso strike e scadenza), se esiste; altrimenti prezzo
  **da modello** (Black-76 con la vol della superficie);
- prezzo **eseguibile stimato** = mark ± mezzo spread (in tick o in punti vol × vega) e commissioni del tariffario
  (`Fees`: per lotto su opzioni e future, minimo per ordine, chiusura all'orizzonte, esercizio a scadenza);
- controvalore del sottostante, greche rispetto allo spot e copertura delta con il future sull'indice.
Poi profilo di P&L a scadenza e a un orizzonte intermedio (rivalutazione sulla superficie, sticky moneyness o
sticky strike), breakeven, massimo profitto/perdita, probabilità di profitto sotto la densità risk-neutral e
griglia di scenari spot × vol.

Unità: le colonne in "(pti)" sono punti indice di un contratto del prodotto (moltiplicatore del prodotto); una
gamba con un moltiplicatore diverso (es. future FDAX da 25 EUR contro opzioni ODAX da 5 EUR) è riportata in quelle
unità. Le colonne "(cash)" sono nella valuta del prodotto.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import black
from .analytics import density as _density

KINDS = {"C": "call", "P": "put", "F": "future", "Z": "zero coupon"}
REGIMES = {"sticky_moneyness": "sticky moneyness (lo smile si sposta con l'indice)",
           "sticky_strike": "sticky strike (ogni strike tiene la sua vol)"}

DEFINITION = r"""
**Cosa fa.** Costruisce una strategia con più gambe (call, put, future, zero coupon) sulle scadenze quotate e ne
calcola costo, controvalore, profilo di guadagno/perdita, greche, copertura delta e probabilità di profitto.

**Prezzi.** Per ogni opzione si cerca la serie quotata con lo stesso strike e la stessa scadenza: se c'è, il prezzo è
il **settlement** della borsa (mark ufficiale di fine giornata); altrimenti il prezzo è **da modello**, Black-76 con
la vol implicita della superficie $\sigma(k,T)$, $k=\ln(K/F)$. Il future entra a costo zero (margini di variazione,
P&L $=F_h-F_0$); lo zero coupon paga il nozionale $N$ a scadenza e costa $N\cdot DF(T)$ (senza spread di credito).
Premio di una gamba in valuta $=q\cdot P\cdot M$, con $q$ lotti e $M$ valore del punto.

**Costo eseguibile stimato.** Il settlement non è un prezzo a cui si compra o si vende: si aggiunge (in acquisto) o
si toglie (in vendita) un **mezzo spread** stimato per gamba,
$\tfrac12\text{spread}=\max(n_{tick}\cdot\text{tick},\ \Delta\sigma\cdot\text{vega})$. Le **commissioni** seguono
il tariffario dell'intermediario: importo per lotto (opzioni e future separati) con un **minimo per ordine**
(applicato a ogni gamba: $\max(\text{minimo},\ |q|\cdot c)$), commissione di **chiusura** se la posizione si chiude
all'orizzonte, commissione di **esercizio** per lotto sulle opzioni che scadono in the money (regolamento cash).
Lo zero coupon non è un contratto di borsa e non paga commissioni.

**Controvalore.** Il controvalore del sottostante di una gamba è $|q|\cdot M\cdot S$ (quanto indice controlla);
il nozionale allo strike è $|q|\cdot M\cdot K$. L'**esposizione delta** è il controvalore pesato per il delta,
$\Delta\cdot M\cdot S$: l'importo di indice che avrebbe la stessa sensibilità della strategia.

**Copertura delta.** Il numero di future che annulla il delta è
$n=-\dfrac{\Delta\,M}{M_F\,F_F/S}$, con $M_F$ valore del punto del future e $F_F/S$ la sensibilità del future allo
spot (carry fino alla sua scadenza); si arrotonda a lotti interi e resta un delta residuo. Il **gamma** dice quanti
future vanno aggiunti o tolti per ogni 1% di movimento dell'indice (ribilanciamento).

**Profilo.** A scadenza (prima scadenza della strategia) il valore delle gambe che scadono è il payoff
intrinseco; le gambe più lunghe si rivalutano sulla superficie con il forward $F_h(T)=S_h\,F(T)/F(h)$ e il tempo
residuo $T-h$. Regime di vol: *sticky moneyness* (vol letta alla nuova moneyness, lo smile si sposta con l'indice)
o *sticky strike* (ogni strike conserva la vol di oggi). Il premio pagato o incassato è capitalizzato fino
all'orizzonte ($/DF(h)$). P&L $=\sum_i q_i M_i\,[V_i(h)-P_i/DF(h)]-$commissioni.

**Probabilità di profitto** e **valore atteso risk-neutral**: integrali del P&L a scadenza sulla densità
risk-neutral della superficie (Breeden–Litzenberger), $P=\int q(S)\,\mathbf 1\{\text{P\&L}(S)>0\}\,dS$. Sono
probabilità *risk-neutral* (prezzi del mercato), non previsioni: incorporano il premio per il rischio.

**Greche** (per la strategia, in punti indice e in valuta): delta rispetto allo spot ($\partial V/\partial F\cdot
F/S$), gamma, vega per 1 punto di vol, theta per giorno.
"""


@dataclass
class Leg:
    kind: str                      # "C" call, "P" put, "F" future, "Z" zero coupon (strike = nozionale in punti)
    strike: float
    expiry: date
    qty: float = 1.0               # lotti (contratti): > 0 acquisto, < 0 vendita
    multiplier: float | None = None   # valore del punto della gamba; None = quello del prodotto
    tick: float | None = None         # tick della gamba (es. future); None = quello del prodotto

    def label(self) -> str:
        side = "acquisto" if self.qty > 0 else "vendita"
        q = f"{abs(self.qty):g}"
        if self.kind == "F":
            return f"{side} {q} future {self.expiry}"
        if self.kind == "Z":
            return f"{side} {q} zero coupon {self.expiry} (nozionale {self.strike:,.0f} punti)"
        return f"{side} {q} {KINDS[self.kind]} {self.strike:,.0f} {self.expiry}"


@dataclass
class Fees:
    """Tariffario delle commissioni, nella valuta del prodotto. Un lotto = un contratto."""
    option: float = 0.0            # per lotto di opzione (apertura e, se close_at_horizon, chiusura)
    future: float = 0.0            # per lotto di future
    min_order: float = 0.0         # minimo per ordine, applicato a ogni gamba
    exercise: float = 0.0          # per lotto di opzione che scade in the money (regolamento cash)
    close_at_horizon: bool = True  # commissione di chiusura sulle gambe ancora vive all'orizzonte

    def per_order(self, kind: str, lots: float) -> float:
        if kind == "Z" or lots == 0:
            return 0.0
        rate = self.future if kind == "F" else self.option
        fee = abs(lots) * rate
        return max(fee, self.min_order) if (fee > 0 or self.min_order > 0) else 0.0


def legs_from_frame(df: pd.DataFrame) -> list[Leg]:
    """Gambe da una tabella con colonne tipo (C/P/F/Z o call/put/future/zero coupon), strike, scadenza, quantità e,
    facoltativo, moltiplicatore (vuoto = quello del prodotto)."""
    inv = {v: k for k, v in KINDS.items()}
    out = []
    for r in df.to_dict("records"):
        q = float(r.get("quantità", r.get("qty", 0)) or 0)
        exp = r.get("scadenza", r.get("expiry"))
        if q == 0 or exp is None or (not isinstance(exp, str) and pd.isna(exp)):
            continue
        kind = str(r.get("tipo", r.get("kind", "C")))
        kind = inv.get(kind, kind).upper()
        m = r.get("moltiplicatore", r.get("multiplier"))
        m = float(m) if m is not None and not pd.isna(m) and float(m) > 0 else None
        out.append(Leg(kind, float(r.get("strike") or 0.0), pd.Timestamp(exp).date(), q, m))
    return out


def legs_frame(legs: list[Leg]) -> pd.DataFrame:
    return pd.DataFrame([{"tipo": KINDS[l.kind], "strike": l.strike, "scadenza": l.expiry, "quantità": l.qty,
                          "moltiplicatore": l.multiplier} for l in legs],
                        columns=["tipo", "strike", "scadenza", "quantità", "moltiplicatore"])


# ============================================================================ prezzi
def _settle_lookup(chain: pd.DataFrame | None) -> dict:
    if chain is None or chain.empty:
        return {}
    c = chain[["expiry", "cp", "strike", "settle"]].dropna()
    return {(pd.Timestamp(e).date(), cp, round(float(k), 6)): float(s)
            for e, cp, k, s in c.itertuples(index=False)}


def price_legs(vs, legs: list[Leg], chain: pd.DataFrame | None = None, tick: float = 0.1,
               half_spread_ticks: float = 1.0, half_spread_vol: float = 0.0, fee_per_contract: float = 0.0,
               multiplier: float | None = None, fees: Fees | None = None) -> pd.DataFrame:
    """Prezzo, costo eseguibile stimato, controvalore e greche di ogni gamba.

    chain: catena dei settlement (colonne expiry, cp, strike, settle); default i punti della superficie.
    half_spread_ticks: mezzo spread minimo in tick; half_spread_vol: mezzo spread in punti vol (× vega).
    fees: tariffario; in alternativa fee_per_contract = stessa commissione per lotto su opzioni e future."""
    mult = float(multiplier if multiplier is not None else vs.multiplier)
    fees = fees or Fees(option=fee_per_contract, future=fee_per_contract)
    look = _settle_lookup(chain if chain is not None else vs.points)
    S = vs.spot or float(vs.curve.forward(1e-6))
    rows = []
    for i, l in enumerate(legs):
        T = vs.T_of(expiry=l.expiry)
        F, DF = float(vs.curve.forward(T)), float(vs.curve.df(T))
        m_leg = float(l.multiplier or mult)
        sc = m_leg / mult                     # unità della gamba → punti di un contratto del prodotto
        tk = float(l.tick or tick)
        r = {"gamba": i + 1, "descrizione": l.label(), "tipo": l.kind, "strike": l.strike, "scadenza": l.expiry,
             "T": T, "quantità": l.qty, "moltiplicatore": m_leg, "forward": F, "DF": DF}
        if l.kind in "CP":
            k = np.log(l.strike / F)
            iv = float(vs.vol_k(k, T))
            model = float(black.price(F, l.strike, T, iv, DF, l.kind))
            mkt = look.get((l.expiry, l.kind, round(float(l.strike), 6))) if sc == 1 else None
            g = {n: float(v) for n, v in black.greeks(F, l.strike, T, iv, DF, l.kind).items()}
            mark = mkt if mkt is not None else model
            hs = max(half_spread_ticks * tk, half_spread_vol * g["vega"])
            delta, gamma = g["delta_disc"] * F / S, g["gamma"] * (F / S) ** 2
            vega, theta = g["vega"], g["theta"]
            r.update({"vol %": iv * 100, "stato vol": str(vs.status(k, T)), "settlement": mkt, "modello": model,
                      "fonte": "mercato" if mkt is not None else "modello"})
        elif l.kind == "F":
            mark, hs = 0.0, half_spread_ticks * tk
            delta, gamma, vega, theta = F / S, 0.0, 0.0, 0.0
            r.update({"vol %": np.nan, "stato vol": "", "settlement": F, "modello": F, "fonte": "forward"})
        elif l.kind == "Z":
            mark, hs = l.strike * DF, 0.0
            delta = gamma = vega = theta = 0.0
            r.update({"vol %": np.nan, "stato vol": "", "settlement": None, "modello": mark, "fonte": "DF implicito"})
        else:
            raise ValueError(f"Tipo di gamba sconosciuto: {l.kind}")
        sgn = np.sign(l.qty)
        exe = mark + sgn * hs if l.kind != "F" else 0.0
        if l.kind in "CP":
            exe = max(exe, 0.0)
        under = l.kind in "CPF"
        r.update({"mark": mark, "mezzo spread": hs, "prezzo eseguibile": exe,
                  "premio mark (pti)": l.qty * mark * sc, "premio eseguibile (pti)": l.qty * exe * sc,
                  "costo spread (pti)": abs(l.qty) * hs * sc,
                  "commissioni (cash)": fees.per_order(l.kind, l.qty),
                  "controvalore (cash)": abs(l.qty) * m_leg * S if under else 0.0,
                  "nozionale strike (cash)": abs(l.qty) * m_leg * l.strike if l.kind in "CP" else 0.0,
                  "delta": l.qty * delta * sc, "gamma": l.qty * gamma * sc, "vega": l.qty * vega * sc,
                  "theta": l.qty * theta * sc,
                  "esposizione delta (cash)": l.qty * delta * m_leg * S,
                  "_mult": mult, "_scale": sc, "_spot": S,
                  "_fee_close": fees.per_order(l.kind, l.qty) if fees.close_at_horizon else 0.0,
                  "_fee_ex": abs(l.qty) * fees.exercise if l.kind in "CP" else 0.0})
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================ P&L
def _leg_values(vs, row, S: np.ndarray, h: float, regime: str, vol_shift: float) -> np.ndarray:
    """Valore per unità della gamba (punti nel suo moltiplicatore) all'orizzonte h per livelli dell'indice S."""
    T, K, kind = float(row["T"]), float(row["strike"]), row["tipo"]
    tau = T - h
    if kind == "Z":
        return np.full_like(S, K * (float(vs.curve.df(T)) / float(vs.curve.df(h)) if tau > 1e-9 else 1.0))
    ratio = float(vs.curve.forward(T)) / float(vs.curve.forward(max(h, 0.0)))
    Fh = S * ratio if tau > 1e-9 else S
    if kind == "F":
        return Fh - float(row["forward"])
    if tau <= 1e-9:
        return np.maximum(S - K, 0.0) if kind == "C" else np.maximum(K - S, 0.0)
    DFh = float(vs.curve.df(T)) / float(vs.curve.df(h))
    if regime == "sticky_strike":
        sig = np.full_like(S, float(vs.vol_k(np.log(K / float(row["forward"])), T)))
    else:
        sig = vs.vol_k(np.log(K / Fh), np.full_like(S, tau))
    sig = np.maximum(sig + vol_shift / 100.0, 1e-4)
    return black.price(Fh, K, tau, sig, DFh, kind)


def first_expiry_T(priced: pd.DataFrame) -> float:
    """Prima scadenza delle opzioni (orizzonte "a scadenza"); senza opzioni, dei future; altrimenti di tutte."""
    for kinds in (["C", "P"], ["F"]):
        m = priced[priced["tipo"].isin(kinds)]
        if len(m):
            return float(m["T"].min())
    return float(priced["T"].min())


def pnl(vs, priced: pd.DataFrame, S, horizon: float | None = None, regime: str = "sticky_moneyness",
        vol_shift: float = 0.0, executable: bool = True, capitalize: bool = True) -> pd.DataFrame:
    """P&L della strategia all'orizzonte (anni; default la prima scadenza) per livelli dell'indice S.
    Premio capitalizzato fino all'orizzonte (capitalize=False: premio così com'è, lettura semplice "incasso − spesa").
    executable=True usa i prezzi eseguibili stimati e le commissioni: apertura, chiusura delle gambe ancora vive (se
    previsto dal tariffario) ed esercizio delle opzioni scadute ITM."""
    S = np.asarray(S, float)
    h = first_expiry_T(priced) if horizon is None else float(horizon)
    cap = 1.0 / float(vs.curve.df(h)) if (h > 0 and capitalize) else 1.0
    mult = float(priced["_mult"].iloc[0]) if len(priced) else 1.0
    pts = np.zeros_like(S)
    fees = np.zeros_like(S)
    for _, r in priced.iterrows():
        paid = r["prezzo eseguibile"] if executable else r["mark"]
        if r["tipo"] == "F":
            paid = 0.0
        pts += r["quantità"] * r["_scale"] * (_leg_values(vs, r, S, h, regime, vol_shift) - paid * cap)
        if executable:
            fees += r["commissioni (cash)"]
            if float(r["T"]) - h > 1e-9:
                fees += r["_fee_close"] if h > 0 else 0.0
            elif r["tipo"] in ("C", "P"):
                itm = (S > r["strike"]) if r["tipo"] == "C" else (S < r["strike"])
                fees += r["_fee_ex"] * itm
    return pd.DataFrame({"indice": S, "P&L (pti)": pts - fees / mult, "P&L (cash)": pts * mult - fees})


def _grid(vs, priced, lo=0.4, hi=1.8, n=1401):
    ref = vs.spot or float(vs.curve.forward(first_expiry_T(priced)))
    return np.linspace(lo * ref, hi * ref, n), ref


def breakevens(prof: pd.DataFrame) -> list[float]:
    x, y = prof["indice"].to_numpy(), prof["P&L (pti)"].to_numpy()
    out = []
    for i in np.where(np.sign(y[:-1]) * np.sign(y[1:]) < 0)[0]:
        out.append(float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])))
    return out


def summary(vs, priced: pd.DataFrame, regime: str = "sticky_moneyness") -> dict:
    """Costi, controvalore, estremi del P&L a scadenza, breakeven, probabilità di profitto e valore atteso
    risk-neutral, greche."""
    mult = float(priced["_mult"].iloc[0])
    T1 = first_expiry_T(priced)
    S, ref = _grid(vs, priced, 0.02, 1.8, 1781)        # da quasi zero: la perdita massima al ribasso è finita
    prof = pnl(vs, priced, S, T1, regime)
    y = prof["P&L (cash)"].to_numpy()
    # pendenza oltre il bordo alto della griglia (pochi punti): ≠ 0 → profitto/perdita illimitati al rialzo
    tail = pnl(vs, priced, np.array([3.0, 4.0]) * ref, T1, regime)["P&L (cash)"].to_numpy()
    slope_hi = tail[1] - tail[0]
    big = 0.05 * ref * mult                              # almeno 5% di delta su un contratto
    rn = _density.rnd(vs, T1)
    K, q = rn["K"].to_numpy(), np.maximum(rn["density"].to_numpy(), 0.0)
    mass = np.trapezoid(q, K)
    pk = pnl(vs, priced, K, T1, regime)["P&L (cash)"].to_numpy()
    p_win = float(np.trapezoid(q * (pk > 0), K) / mass) if mass > 0 else np.nan
    e_pnl = float(np.trapezoid(q * pk, K) / mass) if mass > 0 else np.nan
    prem_mark = float(priced["premio mark (pti)"].sum())
    prem_exe = float(priced["premio eseguibile (pti)"].sum())
    spread = float(priced["costo spread (pti)"].sum())
    fees = float(priced["commissioni (cash)"].sum())
    opt = priced[priced["tipo"].isin(["C", "P"])]
    lots = priced[priced["tipo"].isin(["C", "P", "F"])]["quantità"].abs()
    return {
        "prima scadenza (T)": T1, "riferimento": ref, "moltiplicatore": mult,
        "premio netto mark (pti)": prem_mark, "premio netto mark (cash)": prem_mark * mult,
        "premio netto eseguibile (pti)": prem_exe, "premio netto eseguibile (cash)": prem_exe * mult,
        "costo spread stimato (cash)": spread * mult, "commissioni (cash)": fees,
        "costo di esecuzione totale (cash)": spread * mult + fees,
        "commissioni di chiusura all'orizzonte (cash)": float(priced["_fee_close"].sum()),
        "commissioni di esercizio massime (cash)": float(priced["_fee_ex"].sum()),
        "lotti negoziati": float(lots.sum()),
        "lotti frazionari": bool((np.abs(lots - np.round(lots)) > 1e-9).any()),
        "controvalore lordo (cash)": float(priced["controvalore (cash)"].sum()),
        "nozionale strike opzioni (cash)": float(priced["nozionale strike (cash)"].sum()),
        "esposizione delta (cash)": float(priced["esposizione delta (cash)"].sum()),
        "gambe a prezzo di mercato": int((opt["fonte"] == "mercato").sum()), "gambe opzione": int(len(opt)),
        "gambe da modello in ala estrapolata": int(opt["stato vol"].str.startswith("estrapolato").sum()),
        "profitto massimo (cash)": np.inf if slope_hi > big else float(y.max()),
        "perdita massima (cash)": -np.inf if slope_hi < -big else float(y.min()),
        "breakeven": breakevens(prof),
        "P(profitto) risk-neutral": p_win, "P&L atteso risk-neutral (cash)": e_pnl,
        "delta": float(priced["delta"].sum()), "gamma": float(priced["gamma"].sum()),
        "vega": float(priced["vega"].sum()), "theta": float(priced["theta"].sum()),
        "delta (cash per 1% indice)": float(priced["delta"].sum()) * ref * 0.01 * mult,
        "vega (cash per 1 pto vol)": float(priced["vega"].sum()) * mult,
        "theta (cash per giorno)": float(priced["theta"].sum()) * mult,
    }


def profiles(vs, priced: pd.DataFrame, horizon: float | None = 0.0, regime: str = "sticky_moneyness",
             lo: float = 0.6, hi: float = 1.4, n: int = 401) -> pd.DataFrame:
    """P&L in valuta a scadenza (prima scadenza) e a un orizzonte (anni, default oggi) sulla stessa griglia."""
    S, ref = _grid(vs, priced, lo, hi, n)
    T1 = first_expiry_T(priced)
    out = pd.DataFrame({"indice": S, "% riferimento": S / ref * 100,
                        "a scadenza": pnl(vs, priced, S, T1, regime)["P&L (cash)"]})
    if horizon is not None and horizon < T1 - 1e-9:
        out["orizzonte"] = pnl(vs, priced, S, horizon, regime)["P&L (cash)"].to_numpy()
    return out


def scenario_grid(vs, priced: pd.DataFrame, horizon: float = 0.0, regime: str = "sticky_moneyness",
                  spot_moves=(-20, -10, -5, -2, 0, 2, 5, 10, 20), vol_shifts=(-5, -2, 0, 2, 5, 10)) -> pd.DataFrame:
    """P&L in valuta per variazione dell'indice (righe, %) e spostamento parallelo della vol (colonne, punti)."""
    ref = vs.spot or float(vs.curve.forward(1e-6))
    S = ref * (1 + np.asarray(spot_moves, float) / 100)
    data = {f"{v:+g} pti": pnl(vs, priced, S, horizon, regime, v)["P&L (cash)"].to_numpy() for v in vol_shifts}
    return pd.DataFrame(data, index=pd.Index([f"{m:+g}%" for m in spot_moves], name="indice"))


# ============================================================================ copertura delta
def next_quarterly_expiry(busdate: date, months=(3, 6, 9, 12)) -> date:
    """Prima scadenza trimestrale (3° venerdì di mar/giu/set/dic) dopo la data."""
    y, m = busdate.year, busdate.month
    for _ in range(15):
        if m in months:
            d = date(y, m, 15)
            d += timedelta(days=(4 - d.weekday()) % 7)
            if d > busdate:
                return d
        m += 1
        if m > 12:
            y, m = y + 1, 1
    raise ValueError("scadenza trimestrale non trovata")


def delta_hedge(vs, priced: pd.DataFrame, futures_multiplier: float | None = None, futures_code: str = "",
                expiry: date | None = None, max_months: int | None = None) -> dict:
    """Future sull'indice da comprare (+) o vendere (−) per annullare il delta della strategia, con il residuo dopo
    l'arrotondamento a lotti interi e il ribilanciamento per 1% di movimento (gamma). Senza future registrato si usa
    un future teorico con il moltiplicatore del prodotto.

    Scadenza di default: il future trimestrale che scade insieme alle opzioni o subito dopo (stesso prezzo di
    regolamento finale se coincidono); il più liquido è di solito il primo trimestrale, da rinnovare (roll)."""
    mult = float(priced["_mult"].iloc[0])
    S = float(priced["_spot"].iloc[0])
    mf = float(futures_multiplier or mult)
    opt = priced[priced["tipo"].isin(["C", "P"])]
    first = min(opt["scadenza"]) if len(opt) else vs.busdate
    roll = False
    if expiry is None:
        expiry = next_quarterly_expiry(first - timedelta(days=1))
        if max_months:                                     # oltre l'ultima scadenza quotata del future
            limit = vs.busdate + timedelta(days=int(max_months * 30.44))
            while expiry > limit:
                prev = next_quarterly_expiry(expiry - timedelta(days=100))
                if prev >= expiry or prev <= vs.busdate:
                    break
                expiry = prev
    roll = expiry < first
    e = expiry
    Tf = vs.T_of(expiry=e)
    Ff = float(vs.curve.forward(Tf))
    per_fut = mf * Ff / S                                 # valuta per punto di spot di un future
    d_cash = float(priced["delta"].sum()) * mult          # valuta per punto di spot della strategia
    n = -d_cash / per_fut
    n_int = float(np.round(n))
    g_cash = float(priced["gamma"].sum()) * mult           # variazione del delta (valuta per punto) per punto
    rebal = g_cash * 0.01 * S / per_fut                    # future da aggiungere per +1% dell'indice
    return {"future": futures_code or "future teorico", "scadenza future": e, "F future": Ff,
            "moltiplicatore future": mf, "delta strategia (cash per punto)": d_cash,
            "esposizione delta (cash)": d_cash * S,
            "future esatti": n, "future arrotondati": n_int,
            "delta residuo (cash per 1% indice)": (d_cash + n_int * per_fut) * S * 0.01,
            "controvalore copertura (cash)": n_int * mf * Ff,
            "ribilanciamento per +1% indice (future)": -rebal, "da rinnovare": roll,
            "leg": Leg("F", 0.0, e, n_int, mf) if n_int else None}


# ============================================================================ modelli di strategia
def nearest_strike(vs, expiry: date, target: float, chain: pd.DataFrame | None = None) -> float:
    c = chain if chain is not None else vs.points
    ks = c.loc[pd.to_datetime(c["expiry"]).dt.date == expiry, "strike"].to_numpy(float)
    return float(ks[np.argmin(np.abs(ks - target))]) if ks.size else float(round(target))


TEMPLATES = {
    "Call": "Acquisto di una call ATM: rialzo con perdita limitata al premio.",
    "Put": "Acquisto di una put ATM: protezione dal ribasso con perdita limitata al premio.",
    "Call spread": "Call ATM comprata e call OTM venduta: rialzo a costo ridotto, guadagno limitato.",
    "Put spread": "Put ATM comprata e put OTM venduta: protezione su un intervallo di ribasso a costo ridotto.",
    "Collar (con future)": "Future comprato (al posto del sottostante detenuto), put OTM comprata e call OTM venduta: "
                           "copertura a costo basso con rialzo limitato.",
    "Risk reversal": "Put OTM venduta e call OTM comprata: esposizione al rialzo finanziata dallo skew.",
    "Straddle": "Call e put ATM comprate: guadagno se l'indice si muove molto in una delle due direzioni.",
    "Strangle": "Put e call OTM comprate: come lo straddle, più economico, serve un movimento più ampio.",
    "Butterfly": "Call ai lati comprate e due call centrali vendute: guadagno se l'indice resta vicino al centro.",
    "Iron condor": "Put spread e call spread venduti: incasso del premio se l'indice resta nell'intervallo.",
    "Calendar": "Call ATM venduta sulla prima scadenza e comprata sulla seconda: vendita di vol a breve, acquisto a lungo.",
    "Ratio put spread 1×2": "Una put ATM comprata e due put OTM vendute: protezione a costo quasi nullo, rischio sotto lo "
                            "strike basso.",
    "Reverse convertible": "Zero coupon più put ATM venduta: cedola più alta del tasso, rischio di perdita come l'indice "
                           "sotto lo strike.",
    "Capitale protetto": "Zero coupon più call spread: capitale restituito a scadenza (senza rischio emittente), parte "
                         "del rialzo. I contratti sono i lotti di call spread; il nozionale dello zero coupon è quello "
                         "che i suoi interessi finanziano.",
}


def template(name: str, vs, expiry: date, width: float = 0.05, qty: float = 1.0, expiry2: date | None = None,
             chain: pd.DataFrame | None = None) -> list[Leg]:
    """Gambe di un modello di strategia; strike in % dello spot (del forward se lo spot manca), arrotondati agli
    strike quotati della scadenza; quantità in lotti interi. width = distanza degli strike OTM (0.05 = 5%)."""
    T = vs.T_of(expiry=expiry)
    ref = vs.spot or float(vs.curve.forward(T))
    K = lambda m, e=expiry: nearest_strike(vs, e, m * ref, chain)
    w, q = width, float(max(1, round(qty)))
    L = lambda kind, m, n=1.0, e=expiry: Leg(kind, K(m, e), e, n * q)
    if name == "Call":
        return [L("C", 1.0)]
    if name == "Put":
        return [L("P", 1.0)]
    if name == "Call spread":
        return [L("C", 1.0), L("C", 1 + w, -1)]
    if name == "Put spread":
        return [L("P", 1.0), L("P", 1 - w, -1)]
    if name == "Collar (con future)":
        return [Leg("F", 0.0, expiry, q), L("P", 1 - w), L("C", 1 + w, -1)]
    if name == "Risk reversal":
        return [L("P", 1 - w, -1), L("C", 1 + w)]
    if name == "Straddle":
        return [L("C", 1.0), L("P", 1.0)]
    if name == "Strangle":
        return [L("P", 1 - w), L("C", 1 + w)]
    if name == "Butterfly":
        return [L("C", 1 - w), L("C", 1.0, -2), L("C", 1 + w)]
    if name == "Iron condor":
        return [L("P", 1 - 2 * w), L("P", 1 - w, -1), L("C", 1 + w, -1), L("C", 1 + 2 * w)]
    if name == "Calendar":
        e2 = expiry2 or next((e for e in vs.expiries if e > expiry), None)
        if e2 is None:
            raise ValueError("Serve una seconda scadenza successiva alla prima")
        return [L("C", 1.0, -1), Leg("C", K(1.0), e2, q)]
    if name == "Ratio put spread 1×2":
        return [L("P", 1.0), L("P", 1 - w, -2)]
    if name == "Reverse convertible":
        return [Leg("Z", K(1.0) * q, expiry, 1.0), L("P", 1.0, -1)]
    if name == "Capitale protetto":
        DF = float(vs.curve.df(T))
        F = float(vs.curve.forward(T))
        k1, k2 = K(1.0), K(1 + 2 * w)
        cs = sum(s * float(black.price(F, k, T, float(vs.vol_k(np.log(k / F), T)), DF, "C"))
                 for s, k in ((1, k1), (-1, k2)))
        if cs <= 0 or DF >= 1:
            raise ValueError("Capitale protetto non costruibile: call spread a costo nullo o tassi non positivi")
        N = q * cs / (1 - DF)       # nozionale (punti) i cui interessi pagano q call spread
        return [Leg("Z", N, expiry, 1.0), Leg("C", k1, expiry, q), Leg("C", k2, expiry, -q)]
    raise ValueError(f"Modello sconosciuto: {name}")


# ============================================================================ spiegazione
def _it(x: float, dec: int = 0) -> str:
    """Numero in formato italiano (punto per le migliaia, virgola per i decimali)."""
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _fmt_cash(x: float, ccy: str) -> str:
    if np.isinf(x):
        return "illimitato"
    return f"{_it(x, 0 if abs(x) >= 100 else 2)} {ccy}"


def explain(s: dict, priced: pd.DataFrame, ccy: str = "EUR", exchange: str = "Eurex",
            regime: str = "sticky_moneyness", hedge: dict | None = None) -> str:
    """Lettura deterministica dei numeri della strategia."""
    out = []
    pm, pe = s["premio netto mark (cash)"], s["premio netto eseguibile (cash)"]
    verb = "costa" if pe > 0 else "incassa"
    out.append(f"**Costo.** Ai settlement {exchange} la strategia {verb} {_fmt_cash(abs(pm), ccy)} "
               f"({_it(abs(s['premio netto mark (pti)']), 2)} punti indice); con lo spread stimato e le commissioni "
               f"di apertura il premio eseguibile è {_fmt_cash(abs(pe), ccy)} {'pagato' if pe > 0 else 'incassato'}. "
               f"Il costo di esecuzione stimato è {_fmt_cash(s['costo di esecuzione totale (cash)'], ccy)}"
               + (f" ({_it(s['costo di esecuzione totale (cash)'] / abs(pm) * 100, 1)}% del premio netto)"
                  if abs(pm) > 1e-9 else "") + ".")
    extra = []
    close = s["commissioni di chiusura all'orizzonte (cash)"]
    if close > 0:
        extra.append(f"chiudere prima della scadenza costa altre {_fmt_cash(close, ccy)} di commissioni (incluse "
                     "nella curva all'orizzonte)")
    if s["commissioni di esercizio massime (cash)"] > 0:
        extra.append(f"l'esercizio a scadenza delle opzioni in the money costa fino a "
                     f"{_fmt_cash(s['commissioni di esercizio massime (cash)'], ccy)} (incluso nel profilo)")
    if extra:
        txt = "; ".join(extra)
        out.append("**Altre commissioni.** " + txt[0].upper() + txt[1:] + ".")
    out.append(f"**Controvalore.** La strategia negozia {_it(s['lotti negoziati'], 0 if not s['lotti frazionari'] else 2)} "
               f"lotti tra opzioni e future, per un controvalore lordo del sottostante di "
               f"{_fmt_cash(s['controvalore lordo (cash)'], ccy)} (lotti × valore del punto × indice). L'esposizione "
               f"netta, pesata per il delta, è {_fmt_cash(s['esposizione delta (cash)'], ccy)}: la strategia si muove "
               f"oggi come {'un acquisto' if s['esposizione delta (cash)'] >= 0 else 'una vendita'} di indice di "
               f"questo importo." + (" Alcune quantità non sono lotti interi: la struttura va scalata per essere "
                                     "eseguibile." if s["lotti frazionari"] else ""))
    if hedge:
        n = hedge["future arrotondati"]
        if n:
            out.append(f"**Copertura delta.** Per neutralizzare il delta si {'comprano' if n > 0 else 'vendono'} "
                       f"{_it(abs(n))} {hedge['future']} {hedge['scadenza future']} (esatti {_it(hedge['future esatti'], 2)}), "
                       f"controvalore {_fmt_cash(abs(hedge['controvalore copertura (cash)']), ccy)}; resta un delta di "
                       f"{_fmt_cash(hedge['delta residuo (cash per 1% indice)'], ccy)} per 1% di indice. Il gamma "
                       f"impone di ribilanciare di {_it(abs(hedge['ribilanciamento per +1% indice (future)']), 2)} "
                       f"future per ogni 1% di movimento: la copertura vale solo localmente."
                       + (" Il future scade prima delle opzioni: la copertura va rinnovata (roll) alla sua scadenza."
                          if hedge.get("da rinnovare") else ""))
        else:
            out.append(f"**Copertura delta.** Il delta della strategia vale meno di mezzo future "
                       f"(esatti {_it(hedge['future esatti'], 2)}): con lotti interi non si copre; il residuo è "
                       f"{_fmt_cash(hedge['delta residuo (cash per 1% indice)'], ccy)} per 1% di indice.")
    n_opt, n_mkt = s["gambe opzione"], s["gambe a prezzo di mercato"]
    if n_opt:
        txt = (f"**Fonte dei prezzi.** {n_mkt} gambe opzione su {n_opt} hanno un settlement quotato; "
               + ("tutte le altre sono prezzate con la superficie." if n_mkt < n_opt else "nessuna è prezzata dal modello."))
        if s["gambe da modello in ala estrapolata"]:
            txt += (f" {s['gambe da modello in ala estrapolata']} gambe cadono in una zona **estrapolata** della "
                    "superficie: il loro prezzo dipende dalla politica sulle ali più che dal mercato.")
        out.append(txt)
    be = s["breakeven"]
    ref = s["riferimento"]
    be_txt = (", ".join(f"{_it(b)} ({'+' if b >= ref else '−'}{_it(abs(b / ref - 1) * 100, 1)}%)" for b in be)
              if be else "nessuno tra il 2% e il 180% del riferimento")
    out.append(f"**A scadenza** (prima scadenza, {s['prima scadenza (T)'] * 365:.0f} giorni): profitto massimo "
               f"{_fmt_cash(s['profitto massimo (cash)'], ccy)}, perdita massima "
               f"{_fmt_cash(abs(s['perdita massima (cash)']), ccy)}; breakeven rispetto al riferimento "
               f"{_it(ref)}: {be_txt}.")
    if np.isfinite(s["P(profitto) risk-neutral"]):
        out.append(f"**Probabilità.** Sotto la densità risk-neutral la probabilità di chiudere in utile è "
                   f"{_it(s['P(profitto) risk-neutral'] * 100)}%; il P&L atteso risk-neutral è "
                   f"{_fmt_cash(s['P&L atteso risk-neutral (cash)'], ccy)}. A prezzi di modello sarebbe circa zero: "
                   "lo scostamento da zero misura il costo di esecuzione e la differenza tra settlement e superficie. "
                   "Sono probabilità implicite nei prezzi, che includono il premio per il rischio: le put "
                   "risultano di solito più probabili che nella realtà storica.")
    out.append(f"**Greche oggi.** Delta {_fmt_cash(s['delta (cash per 1% indice)'], ccy)} per 1% di indice, vega "
               f"{_fmt_cash(s['vega (cash per 1 pto vol)'], ccy)} per punto di vol, theta "
               f"{_fmt_cash(s['theta (cash per giorno)'], ccy)} al giorno.")
    out.append(f"**Limiti.** Il settlement è il mark ufficiale di fine giornata, non un prezzo eseguibile: spread e "
               f"commissioni sono stime da verificare sul book e con il broker. Le gambe più lunghe sono rivalutate "
               f"in regime {REGIMES.get(regime, regime)}. Margini, costo del capitale e rischio emittente (per le "
               f"strutture con zero coupon) non sono inclusi; lo zero coupon usa il fattore di sconto implicito "
               f"nelle opzioni, senza spread di credito.")
    return "\n\n".join(out)


# ============================================================================ spiegazione semplice
_MESI = ["gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio", "agosto", "settembre", "ottobre",
         "novembre", "dicembre"]

# per ogni modello: idea in una frase, quando si usa, a cosa fare attenzione
GUIDE = {
    "Call": ("Scommetti sul rialzo pagando un premio: se a scadenza l'indice è sopra lo strike incassi la differenza, "
             "se scende perdi al massimo il premio.",
             "View rialzista con perdita limitata; oppure esposizione all'indice impegnando poco capitale.",
             "Il tempo lavora contro: se l'indice resta fermo il premio si perde. Per guadagnare l'indice deve salire "
             "più del premio pagato."),
    "Put": ("È un'assicurazione contro il ribasso: paghi un premio e, se a scadenza l'indice è sotto lo strike, "
            "incassi la differenza.",
            "Proteggere un portafoglio azionario, o scommettere sul ribasso con perdita limitata al premio.",
            "Le put costano più delle call alla stessa distanza (skew): l'assicurazione è cara. Se l'indice non "
            "scende il premio si perde."),
    "Call spread": ("Una call più economica: compri una call e ne vendi una con strike più alto. Spendi meno, ma "
                    "oltre il secondo strike il guadagno si ferma.",
                    "View moderatamente rialzista con un obiettivo di prezzo.",
                    "Il guadagno massimo è la distanza tra i due strike meno il premio."),
    "Put spread": ("Un'assicurazione su un tratto di ribasso: compri una put e ne vendi una con strike più basso. "
                   "Costa meno di una put, ma protegge solo fino al secondo strike.",
                   "Protezione da un calo moderato (per esempio fino a −5% o −10%) a costo ridotto.",
                   "Sotto lo strike basso la protezione si ferma: un crollo più ampio non è coperto."),
    "Collar (con future)": ("Tieni l'indice (qui rappresentato da un future comprato), compri una put per limitare "
                            "le perdite e vendi una call per pagarla: perdite e guadagni restano dentro un "
                            "intervallo.",
                            "Proteggere un portafoglio a costo basso, accettando di cedere il rialzo oltre la call.",
                            "Il costo dipende dallo skew: spesso la put costa più della call e il collar non è "
                            "gratis."),
    "Risk reversal": ("Vendi una put sotto il mercato e con l'incasso compri una call sopra: ti comporti come chi "
                      "compra l'indice, con una zona neutra tra i due strike.",
                      "View rialzista finanziata dallo skew (la put venduta incassa più di quanto costa la call).",
                      "La put venduta espone a perdite ampie in caso di crollo, come chi possiede l'indice."),
    "Straddle": ("Compri una call e una put sullo stesso strike: guadagni se l'indice si muove molto, in qualunque "
                 "direzione.",
                 "Attesa di un evento con un grande movimento, quando la vol implicita sembra bassa.",
                 "Paghi due premi: se l'indice resta vicino allo strike perdi gran parte di quanto speso."),
    "Strangle": ("Come lo straddle, ma con la put e la call lontane dal prezzo attuale: costa meno, serve un "
                 "movimento più ampio.",
                 "Attesa di un movimento forte, con un budget più basso dello straddle.",
                 "Tra i due strike a scadenza non incassi nulla: il premio si perde tutto."),
    "Butterfly": ("Scommetti che l'indice resti vicino a un livello: il guadagno è massimo se a scadenza chiude sullo "
                  "strike centrale, la perdita è limitata al premio.",
                  "Mercato atteso laterale, con una spesa bassa.",
                  "Il guadagno è concentrato in una zona stretta: chiudere proprio lì è poco probabile."),
    "Iron condor": ("Incassi un premio vendendo un put spread sotto il mercato e un call spread sopra: guadagni se "
                    "l'indice resta tra gli strike venduti.",
                    "Mercato atteso laterale e vol implicita alta (premi ricchi da incassare).",
                    "Il guadagno massimo è il premio incassato; un movimento ampio porta a una perdita, limitata "
                    "dalle opzioni comprate."),
    "Calendar": ("Vendi una call a breve e compri la stessa call a una scadenza più lunga: guadagni se l'indice resta "
                 "vicino allo strike fino alla prima scadenza, perché l'opzione breve perde valore più in fretta.",
                 "Vol a breve cara rispetto a quella a lungo, mercato fermo nel breve periodo.",
                 "Il risultato dipende da quanto varrà l'opzione lunga alla prima scadenza, cioè dalla vol di quel "
                 "momento (qui stimata con la superficie di oggi)."),
    "Ratio put spread 1×2": ("Compri una put e ne vendi due con strike più basso: protezione quasi gratis su un calo "
                             "moderato, ma sotto lo strike basso torni esposto al ribasso, e in misura doppia.",
                             "Protezione da un calo moderato a costo minimo.",
                             "In caso di crollo le perdite crescono fino all'azzeramento dell'indice: è la gamba "
                             "venduta in più a pagare la protezione."),
    "Reverse convertible": ("Metti da parte i soldi in uno zero coupon e vendi una put: incassi una cedola più alta "
                            "del tasso, ma se a scadenza l'indice è sotto lo strike ne subisci la perdita.",
                            "View neutrale o moderatamente rialzista, ricerca di rendimento.",
                            "Il guadagno è limitato alla cedola, la perdita segue l'indice. Nei certificati veri c'è "
                            "anche il rischio dell'emittente."),
    "Capitale protetto": ("Metti da parte i soldi in modo che a scadenza tornino tutti (zero coupon) e con gli "
                          "interessi che maturerebbero nel frattempo compri una scommessa al rialzo (call spread). "
                          "Se l'indice scende perdi solo gli interessi; se sale guadagni una parte del rialzo.",
                          "Partecipare al rialzo senza rischiare il capitale (a parte gli interessi a cui si "
                          "rinuncia).",
                          "Nei certificati veri la protezione dipende dall'emittente e la banca trattiene un margine, "
                          "quindi la partecipazione è di solito più bassa di quella calcolata qui."),
}


def _data_it(d) -> str:
    d = pd.Timestamp(d)
    return f"{_MESI[d.month - 1]} {d.year}"


def _signed_cash(x: float, ccy: str) -> str:
    """Importo con segno tipografico (+/−); zero senza segno."""
    if abs(x) < 0.5:
        return f"0 {ccy}"
    return ("+" if x > 0 else "−") + _fmt_cash(abs(x), ccy)


def _signed_pct(x: float, dec: int = 1) -> str:
    if abs(x) < 0.5 * 10 ** -dec:
        return f"{_it(0, dec)}%"
    return ("+" if x > 0 else "−") + f"{_it(abs(x), dec)}%"


def _leg_step(r, ccy: str, mult: float) -> str:
    q = abs(r["quantità"])
    lots = f"{_it(q)} {'lotto' if q == 1 else 'lotti'}"
    when = _data_it(r["scadenza"])
    cash = abs(r["quantità"]) * r["mark"] * r["moltiplicatore"]
    if r["tipo"] == "Z":
        cost = r["mark"] * r["moltiplicatore"]
        back = r["strike"] * r["moltiplicatore"]
        rate = (1 / r["DF"] - 1) * 100
        return (f"**Compri uno zero coupon** che a {when} restituisce {_fmt_cash(back, ccy)}: oggi costa "
                f"{_fmt_cash(cost, ccy)}. La differenza, {_fmt_cash(back - cost, ccy)}, sono gli interessi del "
                f"periodo (circa {_it(rate, 1)}%).")
    verb = "Compri" if r["quantità"] > 0 else "Vendi"
    if r["tipo"] == "F":
        return (f"**{verb} {lots} di future** con scadenza {when} a {_it(r['forward'], 1)} punti: non si paga premio, "
                "si regolano i margini ogni giorno; vale come " + ("comprare" if r["quantità"] > 0 else "vendere")
                + f" {_fmt_cash(q * r['moltiplicatore'] * r['_spot'], ccy)} di indice.")
    kind = "call" if r["tipo"] == "C" else "put"
    money = "pagando" if r["quantità"] > 0 else "incassando"
    return (f"**{verb} {lots} di {kind} {_it(r['strike'])}** ({when}) {money} {_fmt_cash(cash, ccy)} "
            f"({_it(r['mark'], 2)} punti × {_it(r['moltiplicatore'])} {ccy}"
            + (f" × {_it(q)} lotti" if q != 1 else "") + ").")


def simple_explanation(name: str | None, vs, priced: pd.DataFrame, s: dict, ccy: str = "EUR",
                       modified: bool = False) -> str:
    """Spiegazione per non specialisti, con i numeri della strategia di oggi: idea, passi con i prezzi, tabella di
    cosa si incassa a scadenza, partecipazione e cedola per le strutture con zero coupon, quando si usa, attenzione."""
    mult = float(priced["_mult"].iloc[0])
    S = float(priced["_spot"].iloc[0])
    T1 = first_expiry_T(priced)
    out = []
    idea, use, warn = GUIDE.get(name, ("Strategia composta dalle gambe della tabella.", "", ""))
    head = f"#### {name or 'Strategia personalizzata'} in parole semplici\n\n**L'idea in una frase.** {idea}"
    if modified:
        head += ("\n\n*Le gambe sono state modificate rispetto al modello: l'idea si riferisce al modello di "
                 "partenza, i passi e la tabella alle gambe attuali.*")
    out.append(head)
    steps = [f"{i + 1}. " + _leg_step(r, ccy, mult) for i, (_, r) in enumerate(priced.iterrows())]
    pm = s["premio netto mark (cash)"]
    tot = (f"In tutto **{'paghi' if pm > 0 else 'incassi'} {_fmt_cash(abs(pm), ccy)}** ai prezzi di settlement di oggi "
           f"(con spread e commissioni stimati: {_fmt_cash(abs(s['premio netto eseguibile (cash)']), ccy)}).")
    out.append("**Passo per passo** (indice oggi a " + _it(S, 2) + "):\n\n" + "\n".join(steps) + "\n\n" + tot)

    # tabella di cosa succede alla prima scadenza
    strikes = [float(k) for k, t in zip(priced["strike"], priced["tipo"]) if t in ("C", "P")]
    lv = sorted({round(S * (1 + x / 100), 6) for x in (-20, -10, -5, 0, 5, 10, 20)} | set(strikes))
    keep = []
    for x in lv:                                     # niente livelli quasi uguali (meno di 0,5% di distanza)
        if not keep or abs(x / keep[-1] - 1) > 0.005:
            keep.append(x)
    keep = [x for x in keep if 0.5 * S <= x <= 1.6 * S]
    P = pnl(vs, priced, np.array(keep), T1, executable=True, capitalize=False)["P&L (cash)"].to_numpy()
    paid = s["premio netto eseguibile (cash)"] + s["commissioni (cash)"]
    rows = ["| indice a scadenza | variazione | valore delle gambe | risultato netto |", "|---|---|---|---|"]
    for x, p in zip(keep, P):
        recv = p + paid
        rows.append(f"| {_it(x)} | {_signed_pct((x / S - 1) * 100)} | {_signed_cash(recv, ccy)} | "
                    f"{_signed_cash(p, ccy)} |")
    opts = priced[priced["tipo"].isin(["C", "P"])]
    d1 = (opts if len(opts) else priced).sort_values("T")["scadenza"].iloc[0]
    out.append(f"**Cosa succede a {_data_it(d1)}** "
               f"(prima scadenza, fra {T1 * 365:.0f} giorni). Il valore delle gambe è quanto incassi (+) o paghi (−) "
               "chiudendo tutto in quel momento, al netto delle commissioni di chiusura ed esercizio; il risultato "
               "netto toglie quanto hai speso oggi (con spread e commissioni, senza interessi sul premio):\n\n" + "\n".join(rows))

    # strutture con zero coupon: capitale, partecipazione, cedola
    z = priced[priced["tipo"] == "Z"]
    if len(z):
        capital = float((z["strike"] * z["moltiplicatore"] * z["quantità"]).sum())
        if name == "Capitale protetto" or (priced["tipo"].eq("C").any() and not priced["tipo"].eq("P").any()):
            calls = priced[(priced["tipo"] == "C") & (priced["quantità"] > 0)]
            expo = float((calls["quantità"] * calls["moltiplicatore"]).sum()) * S
            out.append(f"**Capitale e partecipazione.** Il capitale restituito a scadenza è {_fmt_cash(capital, ccy)}. "
                       f"Le call comprate controllano {_fmt_cash(expo, ccy)} di indice, pari al "
                       f"{_it(expo / capital * 100)}% del capitale: è la quota di rialzo a cui partecipi (fino allo "
                       f"strike della call venduta). Il rendimento massimo è "
                       f"{_it(s['profitto massimo (cash)'] / capital * 100, 1) if np.isfinite(s['profitto massimo (cash)']) else 'illimitato'}%"
                       " rispetto a tenere i soldi al tasso privo di rischio. La \"perdita massima\" del grafico "
                       "non è capitale perso: sono gli interessi a cui rinunci.")
        else:
            puts = priced[(priced["tipo"] == "P") & (priced["quantità"] < 0)]
            inc = float((-puts["quantità"] * puts["mark"] * puts["moltiplicatore"]).sum())
            zc = float((z["mark"] * z["moltiplicatore"] * z["quantità"]).sum())
            invest = zc - inc
            yrs = max(T1, 1e-6)
            gain = (capital / invest - 1) * 100 if invest > 0 else np.nan
            rf = (capital / zc - 1) * 100
            out.append(f"**Cedola.** Oggi spendi {_fmt_cash(invest, ccy)} (zero coupon meno il premio della put "
                       f"venduta, {_fmt_cash(inc, ccy)}). Se a scadenza l'indice è sopra lo strike ricevi "
                       f"{_fmt_cash(capital, ccy)}: {_it(gain, 1)}% nel periodo ({_it(gain / yrs, 1)}% annuo), "
                       f"mentre il solo zero coupon rende {_it(rf, 1)}% ({_it(rf / yrs, 1)}% annuo). La differenza "
                       "è il premio per il rischio che ti prendi: sotto lo strike perdi come l'indice.")
    if use:
        out.append(f"**Quando si usa.** {use}")
    if warn:
        out.append(f"**Attenzione.** {warn}")
    return "\n\n".join(out)
