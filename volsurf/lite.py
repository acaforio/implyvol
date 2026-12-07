"""ImplyVol lite: interfaccia essenziale di `volsurf` per lo studio e l'uso da script.

Solo calcoli: ogni funzione restituisce un DataFrame, un numero o una figura Plotly. Niente definizioni,
spiegazioni, bibliografia o report: per quelli ci sono i moduli completi, l'app e i notebook. Le funzioni
richiamano gli stessi moduli dell'app (nessuna copia del codice), quindi i numeri coincidono.

Convenzioni: vol in **%** nelle tabelle (i moduli completi lavorano in decimali), maturity in anni ACT/365F,
moneyness come frazione (0.9 = 90%) su base forward (K/F) o spot (K/S). Le scadenze si indicano con un tenor
("3M", "1Y"), una data o un numero di anni.

Con i dati Eurex (rete al primo uso, poi cache in data/cache/):

    from volsurf import lite as vl
    md = vl.load("OESX")                 # ultima data disponibile
    vs = vl.surface(md)                  # SVI senza arbitraggio (default)
    vl.matrix(vs)                        # vol % per tenor × moneyness
    vl.vol(vs, moneyness=0.9, tenor="1Y")
    vl.plot_surface(vs).show()

Senza rete, su una catena sintetica (Black-76 con skew noto):

    ch = vl.synthetic_chain()
    vs = vl.surface_from_chain(ch, spot=2500)
    vl.arbitrage(vs)
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import black, pipeline
from . import plots as _plots
from . import strategy as _strategy
from .analytics import density as _density
from .analytics import investment as _inv
from .analytics import localvol as _localvol
from .analytics import realized as _realized
from .analytics import varswap as _varswap
from .arbitrage import check_surface
from .data.eurex import expiry_time
from .forwards import fit_forwards
from .models import METHODS
from .products import PRODUCTS
from .quotes import QuoteFilters, build_iv_points
from .surface import DEFAULT_TENORS, SurfaceSettings, VolSurface, tenor_to_years

__all__ = [
    "products", "methods", "dates", "load", "surface", "synthetic_chain", "surface_from_chain",
    "chain", "forwards", "iv_points", "vol", "quote", "matrix", "status_matrix", "smile", "term_structure", "skew",
    "params", "residuals", "arbitrage", "compare_methods", "density", "probabilities", "var_swap", "vol_index",
    "local_vol", "forward_variance", "rr_bf", "expected_move", "hedge_costs", "realized_cone", "theme",
    "plot_surface", "plot_smile", "plot_matrix", "plot_term_structure", "plot_skew", "plot_density",
    "plot_forward_variance", "strategy_templates", "strategy_legs", "strategy", "strategy_summary", "payoff",
    "strategy_scenarios", "plot_payoff", "strategy_fees", "strategy_hedge", "contract_terms",
]

TENORS_SHORT = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y"]


# ------------------------------------------------------------------------------------------- utilità interne
def _T(vs: VolSurface, when) -> float:
    """Tenor ('1Y'), data di scadenza o anni -> anni."""
    if isinstance(when, str):
        try:
            return tenor_to_years(when)
        except ValueError:
            return vs.T_of(expiry=when)
    if isinstance(when, (date, pd.Timestamp)):
        return vs.T_of(expiry=when)
    return float(when)


def _label(t) -> str:
    return t if isinstance(t, str) else f"{float(t):.2f}y"


def _grid(vs: VolSurface, m, T, base=None) -> np.ndarray:
    """Vol (decimali) len(T) × len(m) per moneyness m sulla base scelta."""
    base = base or vs.settings.moneyness_base
    T = np.asarray(T, float)
    F = np.asarray(vs.curve.forward(T), float)[:, None]
    ref = vs.spot if (base == "spot" and vs.spot) else F
    k = np.log(np.asarray(m, float)[None, :] * ref / F)
    return vs.vol_k(k, np.broadcast_to(T[:, None], k.shape))


# ------------------------------------------------------------------------------------------- catalogo
def products() -> pd.DataFrame:
    """Sottostanti registrati."""
    return pd.DataFrame([{"codice": p.code, "nome": p.name, "borsa": p.source_label,
                          "dati": "file" if p.is_file_feed else "API", "valuta": p.currency,
                          "valore del punto": p.multiplier, "tick": p.tick, "sottostante": p.underlying_name,
                          "future indice": p.index_futures_code, "future dividendi": p.div_futures_code}
                         for p in PRODUCTS.values()]).set_index("codice")


def methods() -> pd.DataFrame:
    """Metodi di costruzione disponibili per `surface(..., method=...)`."""
    return pd.DataFrame([{"metodo": m.key, "nome": m.label, "livello": m.level, "tipo": m.kind,
                          "senza arbitraggio per costruzione": m.arbitrage_free, "sintesi": m.summary}
                         for m in METHODS.values()]).set_index("metodo")


# ------------------------------------------------------------------------------------------- dati e superficie
def dates(code: str) -> list[date]:
    """Date di business disponibili (Eurex: circa 2 mesi più la cache; prodotti da file: date importate)."""
    from .data.clients import client_for
    return client_for(code).trading_dates()


def load(code: str = "OESX", busdate=None, discount: str = "pcp", min_price_ticks: float = 5.0,
         otm_only: bool = True, min_vega: float = 0.05) -> pipeline.MarketData:
    """Catena, forward, punti di vol implicita e dati esterni di una data (default: l'ultima).
    discount: 'pcp' (sconto implicito nella parità put-call), 'curve' (curva ufficiale della valuta), 'overnight'."""
    bd = pd.Timestamp(busdate).date() if busdate is not None else None
    flt = QuoteFilters(min_price_ticks=min_price_ticks, otm_only=otm_only, min_vega=min_vega)
    return pipeline.load_market(code, bd, filters=flt, discount=discount)


def surface(md: pipeline.MarketData, method: str = "svi_af", wings: str = "model",
            long_end: str = "flat_fwd_var", base: str = "forward") -> VolSurface:
    """Superficie calibrata. method: vedi `methods()`; wings: 'model' | 'linear' | 'flat';
    long_end: 'flat_fwd_var' | 'flat_vol'; base della moneyness: 'forward' (K/F) | 'spot' (K/S)."""
    return pipeline.build(md, SurfaceSettings(method, wings, long_end, base))


def synthetic_chain(spot: float = 2500.0, r: float = 0.03, q: float = 0.02, atm: float = 0.20,
                    skew: float = -0.12, curvature: float = 0.08, busdate=date(2026, 12, 4),
                    expiry_days=(30, 91, 182, 365, 730, 1095, 1825), strike_step: float = 50.0,
                    strike_range=(0.4, 1.6), tick: float | None = None) -> pd.DataFrame:
    """Catena di settlement sintetica: prezzi Black-76 con vol(k, T) = atm + skew·k/√(1+T) + curvature·k²,
    k = ln(K/F), forward S·e^{(r−q)T}, sconto e^{−rT}. Stesso formato della catena Eurex: si usa per studiare i
    metodi senza rete, sapendo quali valori la superficie dovrebbe ritrovare."""
    bd = pd.Timestamp(busdate).date()
    strikes = np.arange(np.ceil(spot * strike_range[0] / strike_step) * strike_step, spot * strike_range[1] + 1e-9,
                        strike_step)
    rows = []
    for d in expiry_days:
        e = bd + timedelta(days=int(d))
        T = expiry_time(bd, e)
        F, DF = spot * np.exp((r - q) * T), np.exp(-r * T)
        k = np.log(strikes / F)
        sig = np.maximum(atm + skew * k / np.sqrt(1 + T) + curvature * k * k, 0.01)
        for cp in "CP":
            p = black.price(F, strikes, T, sig, DF, cp)
            if tick:
                p = np.round(p / tick) * tick
            for K, v in zip(strikes, np.asarray(p, float)):
                rows.append({"busdate": bd, "expiry": e, "contract_type": "M", "cp": cp, "strike": float(K),
                             "settle": float(v), "open_interest": 100.0, "volume": 0.0, "open": 0.0, "high": 0.0,
                             "low": 0.0, "last": 0.0, "version": 0.0})
    return pd.DataFrame(rows)


def surface_from_chain(chain: pd.DataFrame, busdate=None, spot: float | None = None, tick: float = 0.1,
                       method: str = "svi_af", wings: str = "model", long_end: str = "flat_fwd_var",
                       base: str = "forward", multiplier: float = 10.0, currency: str = "EUR",
                       filters: QuoteFilters | None = None) -> VolSurface:
    """Superficie da una catena qualsiasi (colonne expiry, cp, strike, settle; facoltative open_interest e
    volume), senza prodotto registrato né rete: forward e sconto dalla parità put-call, punti OTM, calibrazione."""
    ch = chain.copy()
    for c in ("open_interest", "volume"):
        if c not in ch.columns:
            ch[c] = 0.0
    ch["expiry"] = pd.to_datetime(ch["expiry"]).dt.date
    bd = pd.Timestamp(busdate).date() if busdate is not None else pd.Timestamp(ch["busdate"].iloc[0]).date()
    fwd = fit_forwards(ch, bd, tick, spot)
    pts = build_iv_points(ch, fwd, bd, tick, filters, spot)
    return VolSurface(pts, fwd, bd, SurfaceSettings(method, wings, long_end, base), spot, multiplier, currency)


def chain(md: pipeline.MarketData) -> pd.DataFrame:
    """Catena dei settlement (una riga per scadenza, call/put e strike)."""
    return md.snapshot.chain.copy()


def forwards(x) -> pd.DataFrame:
    """Forward, fattore di sconto, tasso, dividend yield e PV dei dividendi impliciti per scadenza
    (da MarketData o VolSurface)."""
    f = (x.fwd if hasattr(x, "fwd") else x).copy()
    keep = [c for c in ("expiry", "T", "F", "DF", "rate", "div_yield", "div_pv", "rmse", "method") if c in f.columns]
    return f[keep].reset_index(drop=True)


def iv_points(x, used_only: bool = False) -> pd.DataFrame:
    """Punti di vol implicita dai settlement (iv in decimali, `used` = usato nel fit, `reason` = motivo di
    esclusione)."""
    p = x.points.copy()
    return p[p["used"]].reset_index(drop=True) if used_only else p


# ------------------------------------------------------------------------------------------- lettura della superficie
def vol(vs: VolSurface, strike: float | None = None, moneyness: float | None = None, tenor=None, expiry=None,
        T: float | None = None, base: str | None = None) -> float:
    """Vol implicita in % per uno strike (punti indice) o una moneyness, e una scadenza (tenor, data o anni)."""
    return vs.query(strike, moneyness, expiry, tenor, T, base)["iv"] * 100


def quote(vs: VolSurface, strike: float | None = None, moneyness: float | None = None, tenor=None, expiry=None,
          T: float | None = None, base: str | None = None) -> pd.DataFrame:
    """Prezzi Black-76 e greche di call e put sulla superficie (premio in punti indice e per contratto)."""
    q = vs.query(strike, moneyness, expiry, tenor, T, base)
    rows = []
    for cp, name in (("C", "call"), ("P", "put")):
        rows.append({"tipo": name, "strike": q["strike"], "T": q["T"], "forward": q["forward"], "DF": q["DF"],
                     "vol %": q["iv"] * 100, "prezzo": q[name], "per contratto": q["cash_per_contract"][name],
                     **q[f"greeks_{name}"], "stato": q["status"]})
    return pd.DataFrame(rows).set_index("tipo")


def matrix(vs: VolSurface, tenors=None, moneyness=None, base: str | None = None,
           include_expiries: bool = False) -> pd.DataFrame:
    """Matrice di vol in % (righe = maturity, colonne = moneyness). Default: tenor 1M…7Y, moneyness 50–150%."""
    return vs.grid(moneyness, tenors or DEFAULT_TENORS, include_expiries, base)[0] * 100


def status_matrix(vs: VolSurface, tenors=None, moneyness=None, base: str | None = None,
                  include_expiries: bool = False) -> pd.DataFrame:
    """Per ogni cella della matrice: interpolato, estrapolato (ala sx/dx, breve, lungo)."""
    return vs.grid(moneyness, tenors or DEFAULT_TENORS, include_expiries, base)[1]


def smile(vs: VolSurface, when=None, moneyness=None, base: str | None = None) -> pd.DataFrame:
    """Smile del modello a una scadenza (default: la prima quotata): moneyness, strike, vol %."""
    T = float(vs.Ts[0]) if when is None else _T(vs, when)
    m = np.asarray(moneyness if moneyness is not None else np.arange(0.5, 1.505, 0.025), float)
    base = base or vs.settings.moneyness_base
    F = float(vs.curve.forward(T))
    ref = vs.spot if (base == "spot" and vs.spot) else F
    return pd.DataFrame({"moneyness": m, "strike": m * ref, "vol %": _grid(vs, m, [T], base)[0] * 100})


def term_structure(vs: VolSurface, tenors=None, moneyness=(0.9, 1.0, 1.1), base: str | None = None) -> pd.DataFrame:
    """Vol in % per tenor a moneyness fisse, con il forward."""
    tens = list(tenors or TENORS_SHORT)
    T = np.array([_T(vs, t) for t in tens])
    g = _grid(vs, moneyness, T, base) * 100
    df = pd.DataFrame(g, index=pd.Index([_label(t) for t in tens], name="tenor"),
                      columns=[f"vol {m:.0%}" for m in moneyness])
    df.insert(0, "T", T)
    df["forward"] = np.asarray(vs.curve.forward(T), float)
    return df


def skew(vs: VolSurface, tenors=None, low: float = 0.9, high: float = 1.1, base: str | None = None) -> pd.DataFrame:
    """Skew per tenor: vol(low) − vol(high) in punti vol (positivo = put più care delle call)."""
    ts = term_structure(vs, tenors, (low, 1.0, high), base)
    ts["skew (pti)"] = ts[f"vol {low:.0%}"] - ts[f"vol {high:.0%}"]
    return ts


def params(vs: VolSurface) -> pd.DataFrame:
    """Parametri calibrati per scadenza (o globali) ed errori del fit."""
    return vs.params_table()


def residuals(vs: VolSurface) -> pd.DataFrame:
    """Modello − mercato su ogni punto usato (err_vol in decimali, err_price in punti indice)."""
    return vs.residuals()


def arbitrage(vs: VolSurface) -> pd.Series:
    """Conteggio delle violazioni (butterfly, calendar, vertical, ali di Lee; sul modello e sui prezzi grezzi)
    più RMSE del fit in punti vol."""
    s = pd.Series(pipeline.check(vs).summary, dtype=object)
    s["rmse_vol_pti"] = vs.fit_info["rmse_vol"] * 100
    return s


def compare_methods(x, methods_=None, wings: str = "model", long_end: str = "flat_fwd_var") -> pd.DataFrame:
    """Errore del fit e arbitraggi per più metodi sugli stessi punti (da MarketData o VolSurface).
    Default: tutti i metodi."""
    import time
    pts, fwd = x.points, x.fwd
    bd = x.snapshot.busdate if hasattr(x, "snapshot") else x.busdate
    spot = x.spot
    rows = []
    for m in (methods_ or list(METHODS)):
        t0 = time.time()
        try:
            s = VolSurface(pts, fwd, bd, SurfaceSettings(m, wings, long_end), spot)
            r = check_surface(s).summary
            rows.append({"metodo": m, "RMSE vol (pti)": s.fit_info["rmse_vol"] * 100,
                         "max errore (pti)": s.fit_info["max_abs_err_vol"] * 100,
                         "butterfly": r["butterfly_n"], "calendar": r["calendar_n"],
                         "tempo (s)": time.time() - t0})
        except Exception as exc:  # un metodo che non converge non ferma il confronto
            rows.append({"metodo": m, "errore": str(exc)})
    return pd.DataFrame(rows).set_index("metodo")


# ------------------------------------------------------------------------------------------- analisi
def density(vs: VolSurface, when="1Y", compare_lognormal: bool = True) -> pd.DataFrame:
    """Densità risk-neutral (Breeden–Litzenberger) alla scadenza, con la lognormale alla stessa vol ATM."""
    T = _T(vs, when)
    return _inv.density_vs_lognormal(vs, T) if compare_lognormal else _density.rnd(vs, T)


def probabilities(vs: VolSurface, when="1Y", moneyness=(0.8, 0.9, 1.1, 1.2), levels=None,
                  spot: float | None = None) -> pd.DataFrame:
    """Probabilità risk-neutral di chiudere sopra/sotto dei livelli: `levels` in punti indice oppure, se manca,
    `moneyness` come frazione dello spot (del forward se lo spot non è noto)."""
    T = _T(vs, when)
    S = spot if spot is not None else vs.spot
    if levels is None:
        ref = S or float(vs.curve.forward(T))
        levels = [float(m) * ref for m in moneyness]
    return _inv.probabilities(vs, T, [float(L) for L in levels], S)


def var_swap(vs: VolSurface, tenors=None) -> pd.DataFrame:
    """Strike dei variance swap (replica model-free sulla superficie) per tenor, contro la vol ATM."""
    return _varswap.term_structure(vs, list(tenors) if tenors else None)


def vol_index(vs: VolSurface, days: int = 30) -> pd.Series:
    """Indice di volatilità a `days` giorni (metodologia tipo VIX sulla superficie)."""
    return pd.Series(_varswap.vol_index(vs, days))


def local_vol(vs: VolSurface, tenors=None, moneyness=None) -> pd.DataFrame:
    """Vol locale di Dupire in % (NaN dove non è definita)."""
    return _localvol.local_vol_grid(vs, list(tenors) if tenors else None, moneyness)["local"]


def forward_variance(vs: VolSurface) -> pd.DataFrame:
    """Vol forward ATM tra scadenze quotate consecutive, con la segnalazione delle gobbe da evento."""
    return _inv.forward_variance(vs)


def rr_bf(vs: VolSurface, tenors=None) -> pd.DataFrame:
    """Risk reversal e butterfly 25Δ per tenor (punti vol)."""
    return _inv.rr_bf_table(vs, list(tenors) if tenors else None)


def expected_move(vs: VolSurface, tenors=None) -> pd.DataFrame:
    """Movimento atteso ±1σ, straddle ATM e pareggio per tenor."""
    return _inv.expected_moves(vs, list(tenors) if tenors else None)


def hedge_costs(vs: VolSurface, spot: float | None = None, tenors=None, put_k: float = 0.95,
                spread_k: float = 0.80, call_k: float = 1.05) -> pd.DataFrame:
    """Costo di put, put spread e collar per tenor (strike come frazione dello spot)."""
    S = spot if spot is not None else (vs.spot or float(vs.curve.forward(1 / 12)))
    return _inv.hedge_costs(vs, S, list(tenors) if tenors else None, put_k, spread_k, call_k)


def realized_cone(spot_series: pd.Series) -> pd.DataFrame:
    """Cono della volatilità realizzata in % (percentili per finestra) da una serie di chiusure indicizzata per
    data."""
    c = _realized.cone(_realized.realized(spot_series))
    cols = [x for x in c.columns if x != "n oss."]
    c[cols] = c[cols] * 100
    return c


# ------------------------------------------------------------------------------------------- strategy builder
def _expiry_near(vs: VolSurface, when) -> date:
    """Scadenza quotata più vicina a un tenor, una data o un numero di anni."""
    T = _T(vs, when)
    return vs.expiries[int(np.argmin(np.abs(vs.Ts - T)))]


def _legs(x) -> list:
    return _strategy.legs_from_frame(x) if isinstance(x, pd.DataFrame) else list(x)


def strategy_templates() -> pd.Series:
    """Modelli di strategia disponibili per `strategy_legs`."""
    return pd.Series(_strategy.TEMPLATES, name="descrizione")


def strategy_legs(vs: VolSurface, template: str, when="6M", width: float = 0.05, qty: float = 1.0,
                  when2=None) -> pd.DataFrame:
    """Gambe di un modello (tipo, strike, scadenza, quantità) sulla scadenza quotata più vicina a `when`; strike in %
    dello spot arrotondati a quelli quotati. La tabella si può modificare e passare a `strategy`."""
    e2 = _expiry_near(vs, when2) if when2 is not None else None
    return _strategy.legs_frame(_strategy.template(template, vs, _expiry_near(vs, when), width, qty, e2))


def strategy_fees(option: float = 0.0, future: float = 0.0, min_order: float = 0.0, exercise: float = 0.0,
                  close_at_horizon: bool = True):
    """Tariffario delle commissioni (valuta del prodotto): per lotto di opzione e di future, minimo per ordine (per
    gamba), esercizio per lotto delle opzioni che scadono ITM, chiusura all'orizzonte."""
    return _strategy.Fees(option, future, min_order, exercise, close_at_horizon)


def strategy(vs: VolSurface, legs, chain: pd.DataFrame | None = None, tick: float = 0.1,
             half_spread_ticks: float = 1.0, half_spread_vol: float = 0.0, fees=None) -> pd.DataFrame:
    """Prezzo di ogni gamba: settlement se la serie è quotata (altrimenti Black-76 sulla superficie), prezzo eseguibile
    stimato (mark ± mezzo spread), commissioni (`strategy_fees` o un numero = EUR per lotto), controvalore e greche.
    legs: DataFrame di `strategy_legs` o lista di `volsurf.strategy.Leg`; chain: catena dei settlement (default i
    punti della superficie)."""
    f = fees if isinstance(fees, _strategy.Fees) else _strategy.Fees(float(fees or 0), float(fees or 0))
    return _strategy.price_legs(vs, _legs(legs), chain, tick, half_spread_ticks, half_spread_vol, fees=f)


def strategy_hedge(vs: VolSurface, priced: pd.DataFrame, code: str | None = None,
                   futures_multiplier: float | None = None) -> pd.Series:
    """Copertura delta con il future sull'indice del prodotto `code` (o un future teorico con il moltiplicatore
    indicato): future esatti e arrotondati, delta residuo, controvalore, ribilanciamento per 1% di indice."""
    fut_code, fm, mm = "", futures_multiplier, None
    if code:
        p = PRODUCTS[code.upper()]
        fut_code, fm, mm = p.index_futures_code, futures_multiplier or p.futures_multiplier, p.futures_max_months
    h = _strategy.delta_hedge(vs, priced, fm, fut_code, max_months=mm)
    h.pop("leg")
    return pd.Series(h, dtype=object)


def contract_terms(code: str, spot: float | None = None) -> pd.Series:
    """Condizioni del contratto: valore del punto (lotto), tick, esercizio, regolamento, ultimo giorno di
    negoziazione, prezzo di regolamento finale, scadenze, controvalore di un contratto, future per la copertura."""
    return pd.Series(dict(PRODUCTS[code.upper()].terms(spot)), name=code.upper())


def strategy_summary(vs: VolSurface, priced: pd.DataFrame, regime: str = "sticky_moneyness") -> pd.Series:
    """Premio (mark ed eseguibile), costi, profitto/perdita massimi, breakeven, P(profitto) e P&L atteso
    risk-neutral, greche in valuta."""
    return pd.Series(_strategy.summary(vs, priced, regime), dtype=object)


def payoff(vs: VolSurface, priced: pd.DataFrame, horizon=0.0, regime: str = "sticky_moneyness",
           lo: float = 0.6, hi: float = 1.4) -> pd.DataFrame:
    """P&L in valuta a scadenza e a un orizzonte (anni, tenor o data; default oggi) per livelli dell'indice."""
    h = None if horizon is None else _T(vs, horizon)
    return _strategy.profiles(vs, priced, h, regime, lo, hi)


def strategy_scenarios(vs: VolSurface, priced: pd.DataFrame, horizon=0.0, regime: str = "sticky_moneyness",
                       spot_moves=(-20, -10, -5, -2, 0, 2, 5, 10, 20), vol_shifts=(-5, -2, 0, 2, 5, 10)) -> pd.DataFrame:
    """P&L in valuta per variazione dell'indice (%) × spostamento parallelo della vol (punti)."""
    return _strategy.scenario_grid(vs, priced, _T(vs, horizon), regime, spot_moves, vol_shifts)


def plot_payoff(vs: VolSurface, priced: pd.DataFrame, horizon=0.0, regime: str = "sticky_moneyness"):
    """Profilo di P&L a scadenza e all'orizzonte, con breakeven."""
    prof = payoff(vs, priced, horizon, regime)
    s = _strategy.summary(vs, priced, regime)
    return _plots.payoff(prof, vs.spot, s["breakeven"], vs.currency)


# ------------------------------------------------------------------------------------------- grafici
def theme(name: str = "light") -> None:
    """Tema dei grafici: 'light' (sfondo bianco, notebook e documenti) o 'dark' (come l'app)."""
    _plots.set_theme(name)


def plot_surface(vs: VolSurface, base: str | None = None, points: bool = True, sqrt_T: bool = True,
                 moneyness=(0.65, 1.40), T_max: float | None = None, height: int = 640):
    """Superficie 3D della vol implicita con i punti di mercato usati nel fit."""
    base = base or vs.settings.moneyness_base
    T = np.geomspace(1 / 12, T_max or max(7.0, float(vs.Ts[-1])), 48)
    m = np.arange(moneyness[0] * 100, moneyness[1] * 100 + 0.01, 2.5)
    z = _grid(vs, m / 100, T, base) * 100
    pts = None
    if points:
        u = vs.points[vs.points["used"]]
        x = u["strike"] / vs.spot * 100 if (base == "spot" and vs.spot) else u["moneyness"] * 100
        keep = (x >= m[0]) & (x <= m[-1])
        u, x = u[keep], x[keep]
        pts = pd.DataFrame({"x": x, "y": u["T"], "z": u["iv"] * 100,
                            "label": u["expiry"].astype(str) + " · K " + u["strike"].map("{:,.0f}".format)
                                     + " " + u["cp"]})
    mny = "K/S" if base == "spot" and vs.spot else "K/F"
    return _plots.surface3d_pro(m, T, z, pts, "vol implicita (%)", height, "prospettiva", "vol %", sqrt_T,
                                xtitle=f"moneyness {mny} (%)")


def plot_smile(vs: VolSurface, expiries=None, x: str = "moneyness", base: str | None = None):
    """Smile di mercato (punti) e modello (linea) per fino a 4 scadenze quotate (indici in vs.expiries)."""
    idx = list(expiries) if expiries is not None else sorted({0, min(3, len(vs.Ts) - 1), len(vs.Ts) - 1})
    return _plots.smile(vs, idx[:4], x, True, base or vs.settings.moneyness_base)


def plot_matrix(vs: VolSurface, tenors=None, moneyness=None, base: str | None = None):
    """Heatmap della matrice di vol (%)."""
    return _plots.heatmap(matrix(vs, tenors, moneyness, base), fmt=".1f")


def plot_term_structure(vs: VolSurface, base: str | None = None):
    """Vol 90% / ATM / 110% per tenor."""
    ts = term_structure(vs, TENORS_SHORT, (0.9, 1.0, 1.1), base)
    ind = pd.DataFrame({"T": ts["T"], "v90": ts["vol 90%"] / 100, "atm": ts["vol 100%"] / 100,
                        "v110": ts["vol 110%"] / 100}, index=ts.index)
    return _plots.term_structure(ind)


def plot_skew(vs: VolSurface, base: str | None = None):
    """Skew 90–110 per tenor (punti vol)."""
    sk = skew(vs, TENORS_SHORT, 0.9, 1.1, base)
    return _plots.skew_bars(pd.DataFrame({"skew_90_110": sk["skew (pti)"] / 100}, index=sk.index))


def plot_density(vs: VolSurface, when="1Y"):
    """Densità risk-neutral confrontata con la lognormale alla stessa vol ATM."""
    T = _T(vs, when)
    return _plots.density_lognormal(_inv.density_vs_lognormal(vs, T), float(vs.curve.forward(T)), vs.spot)


def plot_forward_variance(vs: VolSurface):
    """Vol forward ATM tra scadenze consecutive, con le gobbe da evento evidenziate."""
    return _plots.forward_vol_bars(_inv.forward_variance(vs))
