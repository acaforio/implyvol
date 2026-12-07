"""Volatilità implicita su opzioni quotate (Eurex, Euronext) – app interattiva.

Avvio:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from volsurf import plots as charts  # noqa: E402
from volsurf import APP_NAME, AUTHOR, AUTHOR_NOTE, AUTHOR_URL, __version__, credits_html, stack  # noqa: E402
from volsurf import diagnostics as dg  # noqa: E402
from volsurf import curves, export, history as hist, pipeline, references as refs_mod  # noqa: E402
from volsurf.analytics import density, exposures, localvol, positioning, realized, sentiment, stress, varswap  # noqa: E402,E501
from volsurf.analytics import investment as inv  # noqa: E402
from volsurf import strategy as sg  # noqa: E402
from volsurf.arbitrage import arbitrage_mask, check_surface  # noqa: E402
from volsurf.data import quality as dq  # noqa: E402
from volsurf.data.clients import client_for  # noqa: E402
from volsurf.data.eurex import ALL_DATES, MIN_HISTORY_DAYS, last_sessions, resolve_history_days  # noqa: E402,E501
from volsurf.data.filefeed import FileClient  # noqa: E402
from volsurf.data.spot import SpotStore  # noqa: E402
from volsurf.models import METHODS  # noqa: E402
from volsurf.products import PRODUCTS, get_product  # noqa: E402
from volsurf.quotes import QuoteFilters  # noqa: E402
from volsurf.surface import DEFAULT_MONEYNESS, DEFAULT_TENORS, SurfaceSettings, tenor_to_years  # noqa: E402

st.set_page_config(page_title=f"{APP_NAME} – Superficie di volatilità", layout="wide", page_icon="📈",
                   initial_sidebar_state="expanded")

CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1680px;}
header[data-testid="stHeader"] {background: transparent;}
.hero {background: linear-gradient(115deg, #142847 0%, #111a29 45%, #0d1117 100%); border: 1px solid #2a313c;
       border-radius: 14px; padding: 18px 26px 16px 26px; margin-bottom: 6px;}
.hero .kicker {color: #84b9f3; font-size: 0.75rem; letter-spacing: .12em; text-transform: uppercase; font-weight: 600;}
.hero h1 {font-size: 1.6rem; line-height: 1.25; margin: 2px 0 4px 0; padding: 0; color: #e6e8eb; font-weight: 650;}
.hero .sub {color: #9c9c9c; font-size: 0.88rem; margin-bottom: 10px;}
.badge {display: inline-block; padding: 2px 11px; border-radius: 999px; font-size: 0.78rem; margin: 0 6px 4px 0;
        border: 1px solid #2f3742; color: #cfd3d8; background: rgba(22,27,34,.85);}
.badge.ok {border-color: #0aac23; color: #53c556;}
.badge.warn {border-color: #fbb315; color: #fbb315;}
.badge.crit {border-color: #dc3c3d; color: #eb6263;}
div[data-testid="stMetric"] {background: #161b22; border: 1px solid #2a313c; border-radius: 12px; padding: 12px 16px 10px 16px;}
div[data-testid="stMetricLabel"] p {color: #9c9c9c; font-size: 0.74rem; text-transform: uppercase; letter-spacing: .05em;}
.sect {color: #e6e8eb; font-size: 1.02rem; font-weight: 600; margin: 4px 0 2px 0;}
.sect small {color: #9c9c9c; font-weight: 400; font-size: 0.82rem; margin-left: 6px;}
.reading {background: #131a24; border-left: 3px solid #338ced; border-radius: 8px; padding: 12px 16px; color: #cfd3d8;
          font-size: 0.92rem;}
section[data-testid="stSidebar"] h1 {font-size: 1.15rem;}
div[data-testid="stColumn"]:has(.guide-marker) {position: sticky; top: 3.2rem; align-self: flex-start;
          max-height: calc(100vh - 4.5rem); overflow-y: auto;}
div[data-testid="stColumn"]:has(.guide-marker) p, div[data-testid="stColumn"]:has(.guide-marker) li {font-size: 0.86rem;}
.credits {color: #9c9c9c; font-size: 0.74rem; line-height: 1.6; border-top: 1px solid #2a313c;}
.credits a {color: #cfd3d8; text-decoration: none; border-bottom: 1px solid #3a424d;}
.credits a:hover {color: #e6e8eb; border-bottom-color: #9c9c9c;}
.credits-side {margin-top: 1.4rem; padding-top: 0.8rem;}
.credits-side .app {color: #cfd3d8; font-weight: 600;}
.credits-side .app span {color: #9c9c9c; font-weight: 400; margin-left: 4px;}
.credits-foot {margin-top: 2.5rem; padding-top: 0.7rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def sidebar_credits():
    """Nota di credito e versione in fondo alla barra laterale (testi da volsurf/__init__.py)."""
    st.sidebar.markdown(
        f'<div class="credits credits-side"><div class="app">{APP_NAME}<span>{__version__}</span></div>'
        f'<div>{stack()}</div>'
        f'<div>Sviluppato da <a href="{AUTHOR_URL}" target="_blank" rel="noopener noreferrer">{AUTHOR}</a> '
        f'<span style="white-space: nowrap">({AUTHOR_NOTE})</span></div></div>', unsafe_allow_html=True)

WINGS = {"model": "Modello (estrapolazione naturale)", "linear": "Lineare in varianza totale (Lee ≤ 2)",
         "flat": "Vol piatta al bordo"}
LONG = {"flat_fwd_var": "Varianza forward costante", "flat_vol": "Vol costante"}
STATUS_COLORS = {"interpolato": "", "estrapolato (ala sx)": "background-color: rgba(242,166,0,0.18)",
                 "estrapolato (ala dx)": "background-color: rgba(242,166,0,0.18)",
                 "estrapolato (breve)": "background-color: rgba(238,127,172,0.18)",
                 "estrapolato (lungo)": "background-color: rgba(238,127,172,0.18)"}


# =========================================================================== cache
@st.cache_resource
def get_client(code: str):
    """EurexClient (API Eurex) o FileClient (dati importati da file), secondo Product.feed."""
    return client_for(code)


@st.cache_data(ttl=3600, show_spinner="Lettura date disponibili…")
def get_dates(code: str) -> list[date]:
    return get_client(code).trading_dates()


@st.cache_resource(show_spinner="Download/lettura dei settlement…")
def get_market(code, busdate, filt: tuple, spot_override, spot_version, discount="pcp"):
    f = QuoteFilters(min_price_ticks=filt[0], otm_only=filt[1], min_vega=filt[2])
    return pipeline.load_market(code, busdate, client=get_client(code), filters=f, spot_override=spot_override,
                                discount=discount)


@st.cache_resource(show_spinner="Calibrazione della superficie…")
def get_surface(code, busdate, filt, spot_override, spot_version, discount, method, wings, long_end, base):
    md = get_market(code, busdate, filt, spot_override, spot_version, discount)
    return pipeline.build(md, SurfaceSettings(method, wings, long_end, base), get_product(code).multiplier)


@st.cache_resource(show_spinner="Controlli di non-arbitraggio…")
def get_arb(code, busdate, filt, spot_override, spot_version, discount, method, wings, long_end, base):
    vs = get_surface(code, busdate, filt, spot_override, spot_version, discount, method, wings, long_end, base)
    return pipeline.check(vs)


# =========================================================================== helper UI
def definition(text: str, refs: str | None = None, label="📖 Definizione"):
    with st.expander(label):
        st.markdown(text)
    if refs:
        bibliography(refs)


def bibliography(key: str):
    with st.expander(f"📚 Bibliografia e link – {refs_mod.TITLES.get(key, key)}"):
        st.markdown(refs_mod.markdown(key, code))


def sect(title: str, note: str = ""):
    st.markdown(f'<div class="sect">{title}' + (f"<small>{note}</small>" if note else "") + "</div>",
                unsafe_allow_html=True)


def explanation(text: str, severity: str = "info"):
    st.markdown("**🧭 Spiegazione dell'output**")
    {"info": st.info, "monitor": st.warning, "block": st.error}[severity](text)


def show_card(c: dg.Card, expanded=False):
    icon = {"info": "✅", "monitor": "⚠️", "block": "⛔"}[c.severity]
    with st.expander(f"{icon} {c.title} — {c.severity_label}", expanded=expanded):
        st.markdown("**Definizione**")
        st.markdown(c.definition)
        st.markdown("**Esito**")
        st.markdown(c.outcome)
        if c.interpretation:
            st.markdown("**Interpretazione**")
            st.markdown(c.interpretation)
        if c.action:
            st.markdown(f"**Azione suggerita:** {c.action}")
        for name, df in c.tables.items():
            if df is not None and len(df):
                st.caption(f"{name} ({len(df)})")
                st.dataframe(df.head(300), width="stretch", hide_index=True)


def money(name: str) -> str:
    """Nome di colonna neutro '(mln)' -> con la valuta del prodotto, es. '(mln CHF)'."""
    return name.replace("(mln)", f"(mln {CCY})")


def fmt_pct(x):
    return f"{x:.2%}" if pd.notna(x) else "–"


# =========================================================================== import da file
IMPORT_HELP = """
**Formato del file** (CSV, TXT o Excel; nomi di colonna in italiano o in inglese, maiuscole indifferenti):

| colonna | obbligatoria | esempi di nome | valori |
|---|---|---|---|
| scadenza | sì | `expiry`, `scadenza`, `maturity` | data (gg/mm/aaaa, aaaa-mm-gg) o mese (`2027-12`, `Dec-27`: terzo venerdì) |
| tipo | sì | `cp`, `tipo`, `call_put`, `type` | C/P oppure Call/Put |
| strike | sì | `strike` | punti indice |
| settlement | sì | `settle`, `settlement`, `prezzo` | punti indice (virgola o punto decimale) |
| data di business | se manca va indicata qui | `busdate`, `data`, `date` | un file può contenere più date |
| open interest, volume | no | `open_interest`/`oi`, `volume` | contratti |
| chiusura del sottostante | consigliata | `underlying_close`, `spot`, `sottostante` | punti indice (spot del giorno) |

Le righe non valide (strike o prezzo mancanti, tipo diverso da C/P, scadenza non successiva alla data) sono scartate
e contate nel riepilogo; una data già importata viene sostituita per intero. I dati restano solo nella cache locale
(`data/cache/<CODICE>/`), esclusa dal repository: usare solo dati che si ha il diritto di utilizzare.
"""


def import_panel(prod_, client_, compact: bool = False):
    """Import della catena (e dei future collegati) per i prodotti con dati da file."""
    up = st.file_uploader("Catena di settlement (CSV, TXT, Excel)", type=["csv", "txt", "xlsx", "xls"],
                          key=f"imp_chain_{prod_.code}")
    bd = st.date_input("Data di business (se non è nel file)", value=None, format="DD/MM/YYYY",
                       key=f"imp_bd_{prod_.code}")
    spot_in = st.number_input("Chiusura del sottostante (0 = dal file)", 0.0, 1e7, 0.0, 1.0,
                              key=f"imp_spot_{prod_.code}")
    if up is not None and st.button("Importa catena", key=f"imp_go_{prod_.code}", width="stretch"):
        try:
            rep = client_.import_chain(up, busdate=bd, underlying_close=spot_in or None)
        except Exception as exc:
            st.error(f"Import non riuscito: {exc}")
        else:
            (st.success if rep.dates else st.warning)(rep.summary())
            if rep.dates and not all(client_.underlying_close(d) for d in rep.dates):
                st.warning("Chiusura del sottostante assente per alcune date: la moneyness K/S e le analisi sullo "
                           "spot non saranno disponibili (indicarla qui o nella colonna del file).")
            st.cache_data.clear()
            st.cache_resource.clear()
    futs = [(k, c) for k, c in (("index", prod_.index_futures_code), ("dividend", prod_.div_futures_code)) if c]
    if futs:
        lab = {"index": "future sull'indice", "dividend": "future sui dividendi"}
        kind = st.selectbox("Future collegati (facoltativi)", [k for k, _ in futs],
                            format_func=lambda k: f"{lab[k]} ({dict(futs)[k]})", key=f"imp_fk_{prod_.code}")
        upf = st.file_uploader("Settlement del future (colonne scadenza, settlement)", type=["csv", "txt", "xlsx"],
                               key=f"imp_fut_{prod_.code}")
        if upf is not None and st.button("Importa future", key=f"imp_fgo_{prod_.code}", width="stretch"):
            try:
                n = client_.import_futures(upf, kind=kind, busdate=bd)
            except Exception as exc:
                st.error(f"Import non riuscito: {exc}")
            else:
                st.success(f"{n} righe di {dict(futs)[kind]} importate.")
                st.cache_resource.clear()
    if compact:
        st.caption("Formato: scadenza, tipo C/P, strike, settlement (+ data, OI, volume, chiusura del sottostante). "
                   "Dettagli nella pagina iniziale del prodotto o nel modulo volsurf/data/filefeed.py.")
    else:
        st.markdown(IMPORT_HELP)


# =========================================================================== sidebar
st.sidebar.title(f"📈 {APP_NAME}")
st.sidebar.caption("Volatilità implicita · opzioni su indici Eurex ed Euronext · settlement EOD")
code = st.sidebar.selectbox("Sottostante", list(PRODUCTS), format_func=lambda c: f"{c} – {PRODUCTS[c].name}")
prod = get_product(code)
client = get_client(code)
c1, c2 = st.sidebar.columns(2)
if c1.button("🔄 Aggiorna date"):
    get_dates.clear()
if prod.is_file_feed:
    with st.sidebar.expander("📥 Importa dati (file)", expanded=not client.cached_dates()):
        import_panel(prod, client, compact=True)
dates = get_dates(code)
if not dates:
    if prod.is_file_feed:
        st.title(prod.name)
        st.info(f"Nessuna data importata per **{prod.code}**. I settlement {prod.source_label} non hanno un'API "
                "pubblica utilizzabile da programma: si importano da file (fonte con licenza, provider o broker). "
                "Usare il riquadro **📥 Importa dati** nella barra laterale.")
        st.markdown(IMPORT_HELP)
    else:
        st.error("Nessuna data disponibile (rete assente e cache vuota).")
    sidebar_credits()
    st.stop()
busdate = st.sidebar.selectbox("Data di business", dates, format_func=lambda d: d.strftime("%a %d/%m/%Y"))

st.sidebar.subheader("Metodo")
method = st.sidebar.selectbox("Costruzione smile/superficie", list(METHODS), index=list(METHODS).index("svi_af"),
                              format_func=lambda m: METHODS[m].label)
st.sidebar.caption(METHODS[method].summary)
wings = st.sidebar.selectbox("Ali (strike non quotati)", list(WINGS), format_func=WINGS.get)
long_end = st.sidebar.selectbox("Oltre l'ultima scadenza", list(LONG), format_func=LONG.get)
BASES = {"forward": "K/F – forward", "spot": "K/S – spot"}
base = st.sidebar.radio("Moneyness", list(BASES), format_func=BASES.get, horizontal=True,
                        help="K/F: strike in % del forward della scadenza (standard per i modelli, neutrale rispetto a "
                             "tassi e dividendi). K/S: strike in % dello spot, la convenzione delle "
                             "matrici di volatilità di mercato. La superficie è la stessa: cambia solo la griglia su cui la si legge.")
DISCOUNTS = pipeline.discount_options(prod.currency)   # dipende dalla valuta (EUR: BCE/€STR, CHF: BNS/SARON)
CCY = prod.currency
SPOT_SRC = {"stoxx": "STOXX", "eurex": "Eurex", "csv": "CSV",
            "exchange": f"chiusura importata ({prod.source_label})"}.get(prod.spot_source, prod.spot_source)
discount = st.sidebar.selectbox("Sconto per forward e vol implicite", list(DISCOUNTS), format_func=DISCOUNTS.get,
                                help="Con lo sconto implicito call e put danno la stessa vol; con una curva esterna "
                                     "il forward è ricalcolato come F = K + (C−P)/DF.")

with st.sidebar.expander("Filtri sui punti"):
    min_ticks = st.number_input("Prezzo minimo (tick)", 0.0, 50.0, 5.0, 1.0)
    otm_only = st.checkbox("Solo OTM", True)
    min_vega = st.number_input("Vega minima (pti per 1 vol)", 0.0, 5.0, 0.05, 0.05)
with st.sidebar.expander("Spot dell'indice"):
    spot_override = st.number_input(f"Forza livello spot (0 = da {SPOT_SRC})", 0.0, 1e7, 0.0, 1.0) or None
    up = st.file_uploader("Carica storico (CSV date,close o formato STOXX)", type=["csv", "txt"])
    if up is not None and st.button("Importa storico"):
        SpotStore.for_product(prod, client).import_csv(up)
        st.session_state["spot_version"] = st.session_state.get("spot_version", 0) + 1
        st.success("Storico importato")
spot_version = st.session_state.get("spot_version", 0)
filt = (float(min_ticks), bool(otm_only), float(min_vega))
KEY = (code, busdate, filt, spot_override, spot_version, discount)
SKEY = KEY + (method, wings, long_end, base)
MNY = "K/S" if base == "spot" else "K/F"

try:
    md = get_market(*KEY)
    vs = get_surface(*SKEY)
except Exception as exc:  # pragma: no cover
    st.error(f"Errore nel caricamento/calibrazione: {exc}")
    sidebar_credits()
    st.stop()

spot = md.spot
if base == "spot" and not spot:
    st.sidebar.warning("Spot non disponibile: moneyness riportata su K/F.")
    base = "forward"
    SKEY = KEY + (method, wings, long_end, base)
    MNY = "K/F"
sidebar_credits()


def prev_date(d):
    older = [x for x in client.cached_dates() if x < d]
    return max(older) if older else None


def vol_grid(v, m, T, b=None):
    """Vol (array len(T) × len(m)) per moneyness m (frazione) sulla base scelta: K = m·F(T) oppure m·S."""
    b = b or base
    T = np.asarray(T, float)
    F = np.asarray(v.curve.forward(T), float)[:, None]
    ref = v.spot if (b == "spot" and v.spot) else F
    k = np.log(np.asarray(m, float)[None, :] * ref / F)
    return v.vol_k(k, np.broadcast_to(T[:, None], k.shape))


@st.cache_data(show_spinner=False)
def indicators_of(key):
    v = get_surface(*key)
    tens = ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y"]
    T = np.array([tenor_to_years(t) for t in tens])
    g = vol_grid(v, [0.9, 1.0, 1.1], T, key[-1])
    ind = pd.DataFrame({"T": T, "v90": g[:, 0], "atm": g[:, 1], "v110": g[:, 2],
                        "forward": np.asarray(v.curve.forward(T), float)}, index=pd.Index(tens, name="tenor"))
    ind["skew_90_110"] = ind["v90"] - ind["v110"]
    return ind


rep_main = get_arb(*SKEY)
n_arb = rep_main.summary["butterfly_n"] + rep_main.summary["calendar_n"]
n_arb_in = rep_main.summary["butterfly_inside_n"] + rep_main.summary["calendar_inside_n"]
arb_badge = ('<span class="badge ok">✓ senza arbitraggio</span>' if n_arb == 0 else
             f'<span class="badge {"crit" if n_arb_in else "warn"}">⚠ {n_arb} violazioni di arbitraggio'
             f'{f" ({n_arb_in} nell&#39;area quotata)" if n_arb_in else " (solo estrapolato)"}</span>')
qc = md.quality.status_counts
q_badge = ('<span class="badge ok">✓ dati puliti</span>' if not (qc.get("scartato") or qc.get("con riserve")) else
           f'<span class="badge warn">⚠ qualità dati: {qc.get("con riserve", 0)} scadenze con riserve, '
           f'{qc.get("scartato", 0)} scartate</span>')
st.markdown(f"""
<div class="hero">
  <div class="kicker">{APP_NAME} · Superficie di volatilità implicita · {prod.code}</div>
  <h1>{prod.name}</h1>
  <div class="sub">Business date {busdate:%d/%m/%Y} · sottostante {prod.underlying_name} ({prod.underlying_code})
  · ISIN {prod.isin} · {len(md.fwd)} scadenze · {int(md.points["used"].sum())} punti IV nel fit</div>
  <span class="badge">{prod.source_label} · settlement EOD{" · dati importati da file" if prod.is_file_feed else ""}</span>
  <span class="badge">{prod.multiplier:g} {CCY} per punto{" · indice total return" if prod.is_total_return else ""}</span>
  <span class="badge">Spot {f"{spot:,.2f}" if spot else "n.d."}</span>
  <span class="badge">Metodo: {vs.spec.label}</span>
  <span class="badge">RMSE fit {vs.fit_info['rmse_vol'] * 100:.2f} pti vol</span>
  <span class="badge">Sconto: {DISCOUNTS[md.discount]}</span>
  {arb_badge} {q_badge}
</div>
""", unsafe_allow_html=True)

SECTIONS = ["Cruscotto", "Investimento", "Strategie", "Superficie", "Analisi", "Mercato", "Rischio", "Bibliografia"]
section = st.segmented_control("Sezione", SECTIONS, default="Cruscotto", key="section",
                               label_visibility="collapsed") or "Cruscotto"


# =========================================================================== CRUSCOTTO
def surface_points(x_rng=(60, 150)):
    u = vs.points[vs.points["used"]]
    x = u["strike"] / spot * 100 if base == "spot" else u["moneyness"] * 100
    keep = (x >= x_rng[0]) & (x <= x_rng[1])
    u, x = u[keep], x[keep]
    return pd.DataFrame({"x": x, "y": u["T"], "z": u["iv"] * 100,
                         "label": u["expiry"].astype(str) + " · K " + u["strike"].map("{:,.0f}".format)
                                  + " " + u["cp"]})


def surface_figure(kind="Vol implicita", camera="prospettiva", show_pts=True, sqrtT=True, height=640):
    Tmax = max(7.0, float(vs.Ts[-1]))
    T = np.geomspace(1 / 12, Tmax, 48)
    m = np.arange(65, 140.01, 2.5)
    xt = f"moneyness {MNY} (%)"
    if kind == "Δ vs data precedente":
        pd_ = prev_date(busdate)
        if pd_ is None:
            st.info("Nessuna data precedente in cache: mostro la vol implicita.")
        else:
            vp = get_surface(code, pd_, filt, None, spot_version, discount, method, wings, long_end, base)
            z = (vol_grid(vs, m / 100, T) - vol_grid(vp, m / 100, T)) * 100
            return charts.surface3d_pro(m, T, z, None, f"Δ vol vs {pd_:%d/%m} (pti)", height, camera, "Δ pti",
                                        sqrtT, diverging=True, xtitle=xt)
    z = vol_grid(vs, m / 100, T) * 100
    return charts.surface3d_pro(m, T, z, surface_points((65, 140)) if show_pts else None, "vol implicita (%)",
                                height, camera, "vol %", sqrtT, xtitle=xt)


def surface_controls(prefix):
    c1, c2, c3, c4 = st.columns([1.5, 1.1, 0.8, 0.8])
    kind = c1.segmented_control("Grandezza", ["Vol implicita", "Δ vs data precedente"], default="Vol implicita",
                                key=f"{prefix}_kind") or "Vol implicita"
    cam = c2.selectbox("Vista", ["prospettiva", "lato strike", "lato scadenze", "dall'alto"],
                       key=f"{prefix}_cam")
    pts = c3.toggle("Punti di mercato", True, key=f"{prefix}_pts", disabled=kind != "Vol implicita")
    sq = c4.toggle("Asse tempo √T", True, key=f"{prefix}_sq", help="Dilata le scadenze brevi, dove la superficie "
                                                                   "cambia di più")
    return kind, cam, pts, sq


def panel_dashboard():
    ind = indicators_of(SKEY)
    pd_ = prev_date(busdate)
    indp, spot_p = None, None
    if pd_ is not None:
        try:
            indp = indicators_of((code, pd_, filt, None, spot_version, discount, method, wings, long_end, base))
            spot_p = SpotStore.for_product(prod, client, offline=True).on(pd_, md.spot_series)
        except Exception:
            indp = None

    def dv(t, col="atm"):
        return f"{(ind.loc[t, col] - indp.loc[t, col]) * 100:+.2f} pti" if indp is not None else None

    k = st.columns(7)
    k[0].metric(f"Spot {prod.underlying_code}", f"{spot:,.2f}" if spot else "n.d.",
                f"{(spot / spot_p - 1):+.2%}" if spot and spot_p else None)
    k[1].metric("Vol ATM 1M", f"{ind.loc['1M', 'atm']:.2%}", dv("1M"), delta_color="off")
    k[2].metric("Vol ATM 1Y", f"{ind.loc['1Y', 'atm']:.2%}", dv("1Y"), delta_color="off")
    k[3].metric("Vol ATM 5Y", f"{ind.loc['5Y', 'atm']:.2%}", dv("5Y"), delta_color="off")
    k[4].metric("Skew 1Y 90−110", f"{ind.loc['1Y', 'skew_90_110'] * 100:.2f} pti", dv("1Y", "skew_90_110"),
                delta_color="off")
    k[5].metric("Forward 1Y", f"{ind.loc['1Y', 'forward']:,.1f}",
                f"{ind.loc['1Y', 'forward'] - indp.loc['1Y', 'forward']:+.1f}" if indp is not None else None,
                delta_color="off")
    q1 = float(curves.pillar_curves(md.fwd, spot, None, ["1Y"])["div. yield"].iloc[0]) if spot else np.nan
    k[6].metric("Dividend yield 1Y", f"{q1:.2%}" if pd.notna(q1) else "n.d.")
    ref_txt = "100% dello spot (K/S)" if base == "spot" else "100% del forward (K/F)"
    st.caption(f"ATM = {ref_txt}."
               + (f" Variazioni rispetto al {pd_:%d/%m/%Y} (stesso metodo e impostazioni), vol in punti percentuali."
                  if pd_ is not None else ""))

    left, right = st.columns([2.15, 1], gap="medium")
    with left:
        with st.container(border=True):
            sect("Superficie di volatilità", f"moneyness {MNY} × maturity · trascina per ruotare, rotella per lo zoom")
            kind, cam, pts, sq = surface_controls("dash")
            st.plotly_chart(surface_figure(kind, cam, pts, sq, 610), width="stretch",
                            config={"displaylogo": False})
    with right:
        with st.container(border=True):
            sect("Struttura per scadenza", "vol a 90%, 100%, 110% " + ("dello spot" if base == "spot" else "del forward"))
            st.plotly_chart(charts.term_structure(ind, 300), width="stretch", config={"displayModeBar": False})
        with st.container(border=True):
            sect("Skew per tenor", "vol 90% − vol 110%")
            st.plotly_chart(charts.skew_bars(ind, 250), width="stretch", config={"displayModeBar": False})

    c1, c2 = st.columns([1.1, 1], gap="medium")
    with c1:
        with st.container(border=True):
            sect("Smile per scadenza", "punti = settlement OTM, linee = modello")
            labels = [e.strftime("%b-%y") for e in vs.expiries]
            dflt = sorted({0, min(4, len(labels) - 1), min(8, len(labels) - 1), len(labels) - 1})[:4]
            sel = st.multiselect("Scadenze", list(range(len(labels))), default=dflt, format_func=lambda i: labels[i],
                                 max_selections=4, key="dash_smile", label_visibility="collapsed")
            if sel:
                st.plotly_chart(charts.smile(vs, sel, "moneyness", False, base).update_layout(height=420),
                                width="stretch", config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            sect("Matrice di volatilità (%)", f"tenor standard × moneyness {MNY}")
            mny = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3]
            vol, stat, _, pil = vs.grid(mny, ["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y"], False, base)
            st.plotly_chart(charts.heatmap(vol * 100, fmt=".1f", height=470), width="stretch",
                            config={"displayModeBar": False})

    summ = dg.surface_summary(vs, rep_main, md.quality)
    from markdown_it import MarkdownIt
    st.markdown(f'<div class="reading"><b>Lettura della superficie</b>{MarkdownIt().render(summ.outcome)}</div>',
                unsafe_allow_html=True)
    bibliography("superficie")


# =========================================================================== INVESTIMENTO
@st.cache_resource(show_spinner="Storia degli indicatori di regime…")
def regime_history(code, dates_: tuple, spot_version):
    ts, en, _ = sentiment_data(code, dates_, spot_version)
    ser = SpotStore.for_product(get_product(code), get_client(code), offline=True).refresh()
    return inv.history_table(ts, en, ser)


@st.cache_data(show_spinner=False)
def investment_tables(key):
    v = get_surface(*key)
    return inv.expected_moves(v), inv.rr_bf_table(v), inv.forward_variance(v)


KPI_SHORT = {"vol ATM 1M grezza": ("Vol ATM 1M", "%"), "inclinazione 1M−1Y (pti)": ("Term 1M−1Y", " pti"),
             "skew 3M 90-100 (pti)": ("Skew 3M 90−100", " pti"), "RR 25Δ 3M (pti)": ("RR 25Δ 3M", " pti"),
             "VRP 1M (pti)": ("VRP 1M", " pti")}


def kpi_regime(reg: pd.DataFrame, hist_: pd.DataFrame):
    """Un indicatore per colonna: valore di oggi, percentile e stato, serie delle date in cache."""
    back = {v: k for k, v in inv.REGIME_COLS.items()}
    k = st.columns(len(reg))
    for c, (_, r) in zip(k, reg.iterrows()):
        col = back[r["indicatore"]]
        lab, unit = KPI_SHORT.get(col, (r["indicatore"], ""))
        c.metric(lab, f"{r['oggi']:.2f}{unit}",
                 f"{r['percentile']:.0f}° pct · {r['stato']}" if np.isfinite(r["percentile"]) else None,
                 delta_color="off", delta_arrow="off", help=r["lettura"],
                 chart_data=hist_[col].dropna().round(3).tolist(), chart_type="line")


def panel_investment():
    ds = tuple(sorted(d for d in client.cached_dates() if d <= busdate))
    main, side = st.columns([3.2, 1.15], gap="large")
    with side:
        st.markdown('<div class="guide-marker"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(inv.GUIDE)
    with main:
        note, sev = inv.data_note(md.snapshot.chain, len(ds), prod.source_label)
        {"info": st.info, "monitor": st.warning}[sev](f"**Qualità della lettura** · {note}")
        mv, rr, fv = investment_tables(SKEY)
        T_of = {t: tenor_to_years(t) for t in ["1M", "3M", "6M", "1Y", "2Y"]}

        # ------------------------------------------------------------------ 1. regime
        st.subheader("1 · Sintesi: il regime di oggi")
        definition(inv.DEF_REGIME, "inv_regime")
        reg, hist_ = pd.DataFrame(), None
        if len(ds) >= 3:
            hist_ = regime_history(code, ds, spot_version)
            reg = inv.regime(hist_)
        label = inv.regime_label(reg, fv) if not reg.empty else "n.d."
        if not reg.empty:
            st.markdown(f'<div class="sect">Regime: {label}<small>percentile sulla storia in cache '
                        f'({len(ds)} date)</small></div>', unsafe_allow_html=True)
            kpi_regime(reg, hist_)
            st.dataframe(reg.drop(columns=["lettura"]).style.format(precision=2), width="stretch", hide_index=True)
        rrv = rr.set_index("tenor")
        surf = {"atm1m": mv.set_index("tenor").loc["1M", "vol ATM %"], "atm1y": mv.set_index("tenor").loc["1Y", "vol ATM %"],
                "rr3m": rrv.loc["3M", "RR 25Δ (pti)"], "bf3m": rrv.loc["3M", "BF 25Δ (pti)"]}
        explanation(inv.explain_regime(reg, label, surf), "info" if len(ds) >= 20 else "monitor")

        # ------------------------------------------------------------------ 2. movimento atteso
        st.subheader("2 · Quanto si aspetta il mercato")
        definition(inv.DEF_MOVE, "inv_movimento")
        c1, c2 = st.columns(2)
        with c1:
            sect("Cono implicito dei prezzi", "banda ±1σ lognormale attorno al forward")
            st.plotly_chart(charts.price_cone(mv, spot), width="stretch", config={"displayModeBar": False})
        cc = pd.DataFrame()
        if not md.spot_series.empty:
            cc = inv.cone_comparison(realized.cone(realized.realized(md.spot_series)), vs)
        with c2:
            sect("Cono della volatilità", "realizzata storica vs implicita sullo stesso orizzonte")
            if cc.empty:
                st.info("Storico dello spot insufficiente per il cono della realizzata.")
            else:
                st.plotly_chart(charts.vol_cone(cc), width="stretch", config={"displayModeBar": False})
        st.dataframe(mv.drop(columns=["T"]).style.format(precision=2, thousands=","), width="stretch", hide_index=True)
        explanation(inv.explain_move(mv, cc, spot, CCY))

        # ------------------------------------------------------------------ 3. asimmetria
        st.subheader("3 · Con quale asimmetria")
        definition(inv.DEF_ASYM, "inv_asimmetria")
        t_as = st.segmented_control("Scadenza", list(T_of), default="1Y", key="inv_asym_t") or "1Y"
        Ta = T_of[t_as]
        Fa = float(vs.curve.forward(Ta))
        d = inv.density_vs_lognormal(vs, Ta)
        tails = inv.tail_table(d)
        c1, c2 = st.columns([1.3, 1])
        with c1:
            sect(f"Densità a {t_as}", "risk-neutral (smile) vs lognormale con la stessa vol ATM")
            st.plotly_chart(charts.density_lognormal(d, Fa, spot), width="stretch", config={"displayModeBar": False})
        with c2:
            sect("Code", "probabilità a moneyness forward fissa")
            st.dataframe(tails.style.format(precision=2), width="stretch", hide_index=True)
        lv_txt = st.text_input("Livelli per le probabilità (in % dello spot, separati da virgola)",
                               "80, 90, 95, 100, 105, 110, 120", key="inv_levels")
        try:
            lv = [float(x) for x in lv_txt.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            lv = [80, 90, 100, 110, 120]
            st.warning("Livelli non validi: uso 80, 90, 100, 110, 120.")
        ref = spot or Fa
        st.dataframe(inv.probabilities(vs, Ta, [ref * x / 100 for x in lv], spot).drop(columns=["P(S_T < L) %"])
                     .style.format(precision=2, thousands=","), width="stretch", hide_index=True)
        sect("Risk reversal e butterfly 25Δ per tenor", "strike 25Δ in % del forward, vol in %, RR e BF in punti vol")
        c1, c2 = st.columns([1, 1.45])
        c1.plotly_chart(charts.grouped_bars(rr.set_index("tenor"), ["RR 25Δ (pti)", "BF 25Δ (pti)"], ylab="pti vol",
                                            height=340), width="stretch", config={"displayModeBar": False})
        c2.dataframe(rr.drop(columns=["T", "F", "K put 25Δ", "K call 25Δ"]).rename(columns=lambda c: c.replace(" (pti)", "").replace(" %", ""))
                     .style.format(precision=2), width="stretch", hide_index=True)
        rr_pct = None
        if not reg.empty:
            m = reg.set_index("indicatore")
            rr_pct = m.loc[inv.REGIME_COLS["RR 25Δ 3M (pti)"], "percentile"] if inv.REGIME_COLS["RR 25Δ 3M (pti)"] in m.index else None
        explanation(inv.explain_asymmetry(tails, rr, density.moments(d, Fa), t_as, rr_pct))

        # ------------------------------------------------------------------ 4. quando
        st.subheader("4 · Quando")
        definition(inv.DEF_TIMING, "inv_tempo")
        shape = inv.term_shape(mv)
        st.plotly_chart(charts.forward_vol_bars(fv), width="stretch", config={"displayModeBar": False})
        with st.expander("Tabella della varianza forward tra scadenze"):
            st.dataframe(fv.style.format(precision=2), width="stretch", hide_index=True)
        explanation(inv.explain_timing(shape, fv))

        # ------------------------------------------------------------------ 5. prezzo
        st.subheader("5 · A quale prezzo")
        definition(inv.DEF_PRICE, "inv_prezzo")
        vr = None
        if not md.spot_series.empty:
            cn = realized.cone(realized.realized(md.spot_series))
            cn = cn[cn["n oss."] >= 10] if not cn.empty else cn   # finestre con storia sufficiente
            imp = {t: (float(vs.vol_k(0.0, T)), float(np.sqrt(varswap.var_strike_surface(vs, T))))
                   for t, T in T_of.items() if t in realized.WIN_TENOR.values()}
            vr = realized.vrp(cn, imp)
            if vr is not None and not vr.empty:
                st.dataframe(vr.style.format(precision=2), width="stretch", hide_index=True)
        S_ref = spot or float(vs.curve.forward(1 / 12))
        if not spot:
            st.warning("Spot non disponibile: strike e costi sono riferiti al forward a 1 mese (impostare lo spot "
                       "nella barra laterale).")
        c1, c2, c3 = st.columns(3)
        put_k = c1.number_input("Put comprata (% spot)", 50.0, 120.0, 95.0, 1.0, key="inv_putk") / 100
        spread_k = c2.number_input("Put venduta nello spread (% spot)", 30.0, 110.0, 80.0, 1.0, key="inv_sprk") / 100
        call_k = c3.number_input("Call venduta nel collar (% spot)", 80.0, 200.0, 105.0, 1.0, key="inv_callk") / 100
        hc = inv.hedge_costs(vs, S_ref, list(T_of), put_k, spread_k, call_k)
        st.plotly_chart(charts.grouped_bars(hc.set_index("tenor"), ["put % S", "put spread % S", "collar % S"],
                                            ylab="costo (% dello spot)", height=320),
                        width="stretch", config={"displayModeBar": False})
        st.dataframe(hc.drop(columns=["T"]).style.format(precision=2), width="stretch", hide_index=True)
        explanation(inv.explain_price(vr, hc, put_k, spread_k, call_k))

        # ------------------------------------------------------------------ 6. applicazioni
        st.subheader("6 · Applicazioni")
        definition(inv.DEF_APPLICATIONS, "inv_applicazioni")
        a1, a2, a3 = st.tabs(["Asset allocation", "View direzionale", "Copertura"])
        with a1:
            explanation(inv.explain_allocation(label, reg, fv) if not reg.empty else
                        "Servono almeno 3 date in cache per leggere il regime.")
        with a2:
            c1, c2, c3, c4 = st.columns(4)
            t_v = c1.selectbox("Scadenza", list(T_of), index=3, key="inv_view_t")
            lvl_pct = c2.number_input("Livello (% spot)", 30.0, 200.0, 110.0, 1.0, key="inv_view_lvl")
            p_user = c3.number_input("Tua P(sopra il livello) %", 0.0, 100.0, 35.0, 1.0, key="inv_view_p") / 100
            mv_user = c4.number_input("Tuo movimento medio atteso (% assoluto)", 0.0, 100.0, 10.0, 0.5,
                                      key="inv_view_mv")
            Tv = T_of[t_v]
            vc = inv.view_check(vs, Tv, S_ref * lvl_pct / 100, p_user)
            vv = inv.vol_view(vs, Tv, mv_user)
            c1, c2 = st.columns(2)
            c1.dataframe(pd.Series(vc).rename("valore").to_frame().style.format("{:,.4f}"), width="stretch")
            c2.dataframe(pd.Series(vv).rename("valore").to_frame().style.format("{:,.4f}"), width="stretch")
            explanation(inv.explain_view(vc, vv))
        with a3:
            t_h = st.selectbox("Tenor della copertura", list(hc["tenor"]), index=3, key="inv_hedge_t")
            r = hc.set_index("tenor").loc[t_h]
            comp = pd.DataFrame({
                "costo % S": [r["put % S"], r["put spread % S"], r["collar % S"]],
                "protezione": [f"sotto {put_k:.0%}", f"tra {put_k:.0%} e {spread_k:.0%} (max {r['protezione max spread % S']:.0f}%)",
                               f"sotto {put_k:.0%}, rialzo limitato a {call_k:.0%}"],
                "vol netta (pti)": [-r["vol put %"], r["vol venduta − comprata spread (pti)"],
                                    r["vol venduta − comprata collar (pti)"]],
                "skew": ["paga lo skew", "a favore" if r["vol venduta − comprata spread (pti)"] > 0 else "contro",
                         "contro" if r["vol venduta − comprata collar (pti)"] < 0 else "a favore"]},
                index=["put", "put spread", "collar"])
            st.dataframe(comp.style.format(precision=2), width="stretch")
            st.caption("Vol netta: per la put la vol pagata (negativa); per i verticali vol venduta − vol comprata.")
            explanation(inv.explain_price(None, hc[hc["tenor"] == t_h], put_k, spread_k, call_k, include_vrp=False))


# =========================================================================== SUPERFICIE
def panel_data():
    st.subheader("Catena e forward impliciti")
    definition("""**Forward e fattori di sconto dalla parità put-call.** Per ogni scadenza si regredisce C−P sullo
strike: C−P = DF·(F−K). La pendenza dà il fattore di sconto DF (quindi il tasso implicito r = −ln DF / T) e
l'intercetta il forward F, che **incorpora i dividendi attesi** senza bisogno di stimarli. Con lo spot S:
PV dividendi = S − DF·F, dividend yield q = r − ln(F/S)/T. Tutte le vol implicite sono Black-76 sul forward.""",
               "forward")
    fw = md.fwd.copy()
    show = fw[["expiry", "T", "F", "DF", "rate", "div_yield", "div_pv", "n_points", "rmse", "method"]].rename(columns={
        "expiry": "scadenza", "F": "forward", "rate": "tasso impl.", "div_yield": "div. yield", "div_pv": "PV dividendi",
        "n_points": "strike in regressione", "rmse": "residuo PCP", "method": "metodo"})
    st.dataframe(show.style.format({"T": "{:.3f}", "forward": "{:,.2f}", "DF": "{:.5f}", "tasso impl.": "{:.3%}",
                                    "div. yield": "{:.2%}", "PV dividendi": "{:,.1f}", "residuo PCP": "{:.3f}"}),
                 width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.lines(fw.assign(T=fw["T"]), "T", ["F"], ylab="forward", xlab="maturity (anni)"),
                    width="stretch")
    if fw["div_pv"].notna().any():
        c2.plotly_chart(charts.lines(fw, "T", ["div_pv"], ylab="PV dividendi (punti indice)", xlab="maturity (anni)"),
                        width="stretch")
    txt = [f"Forward da {fw['F'].min():,.0f} a {fw['F'].max():,.0f}; tasso implicito {fw['rate'].min():.2%}–{fw['rate'].max():.2%}; "
           f"residuo massimo della parità put-call {fw['max_abs_resid'].max():.2f} punti (tick = {prod.tick})."]
    if fw["div_pv"].notna().any():
        d = fw.sort_values("T")["div_pv"].diff()
        if (d < -1).any():
            txt.append("⚠️ Il PV dei dividendi **cala** tra alcune scadenze (dividendo implicito negativo): vedi *Mercato → "
                       "Qualità dati*. Il forward resta quello coerente con i prezzi di ciascuna scadenza.")
        txt.append("I salti del forward tra marzo e giugno riflettono lo stacco dei dividendi (concentrati in aprile–maggio), "
                   "tipico di un indice ad alto dividendo come il Select Dividend 30.")
    explanation("\n\n".join(txt))
    st.subheader("Catena completa")
    e = st.selectbox("Scadenza", sorted(md.points["expiry"].unique()), key="chain_exp")
    p = md.points[md.points["expiry"] == e]
    piv = p.pivot_table(index="strike", columns="cp", values=["settle", "iv", "open_interest", "volume"])
    piv.columns = [f"{a} {b}" for a, b in piv.columns]
    st.dataframe(piv, width="stretch")


def curves_bundle(net_ratio=1.0):
    from volsurf.forwards import fit_forwards
    ext = md.external
    fp = fit_forwards(md.snapshot.chain, busdate, prod.tick, spot)  # sempre il DF implicito, per il confronto
    rc = ext.rates if ext else None
    rt = curves.rates_table(fp, rc)
    ft = curves.forward_table(md.fwd, ext.futures if ext else None, spot)
    dt = curves.dividend_table(md.fwd, spot, rc)
    pdv = curves.period_dividends(md.fwd, ext.div_futures if ext else None, spot, rc, busdate)
    sch = curves.dividend_schedule(ext.div_futures if ext else None, busdate)
    rp = curves.implied_repo(md.fwd, spot, rc, sch, busdate, net_ratio)
    pil = curves.pillar_curves(md.fwd, spot, rc)
    return rt, ft, dt, pdv, sch, rp, pil


def panel_curves():
    st.subheader("Curve implicite: tassi, forward del sottostante, dividendi")
    definition(curves.DEFINITION, "curve")
    ext = md.external
    src = [f"Opzioni {code} (parità put-call)"]
    if ext and ext.futures is not None and not ext.futures.empty:
        src.append(f"future {prod.index_futures_code}")
    if ext and ext.div_futures is not None and not ext.div_futures.empty:
        src.append(f"future sui dividendi {prod.div_futures_code}")
    if ext and ext.rates is not None:
        r_ = ext.rates
        src.append(f"curva {r_.curve_name} ({r_.curve_date})" if r_.has_curve else f"curva {CCY} non disponibile")
        if r_.overnight is not None:
            src.append(f"{r_.overnight_name} ({r_.overnight_date})")
    elif ext:
        src.append(f"nessuna curva di sconto esterna per {CCY}")
    st.caption("Fonti: " + " · ".join(src) + f" · sconto usato per le vol: **{DISCOUNTS[md.discount]}**")
    net = st.slider("Quota netta dei dividendi per il repo implicito (1 − ritenuta media)", 0.5, 1.0, 1.0, 0.01,
                    help="1 = dividendi lordi dei future. Con la quota che azzera lo spread si legge la ritenuta implicita.")
    rt, ft, dt, pdv, sch, rp, pil = curves_bundle(net)
    rt0, ft0, rp0 = rt, ft, rp                    # nomi neutri, per la spiegazione
    L = curves.labeler(ext)                       # nomi neutri della libreria -> nomi specifici (es. BCE AAA, FESX)
    rt, ft, dt, rp, pil = (curves.relabel(x, ext) for x in (rt, ft, dt, rp, pil))

    st.markdown("#### Curva su tenor standard (output per i pricer)")
    st.dataframe(pil.style.format({"T": "{:.3f}", "forward": "{:,.2f}", "DF opzioni": "{:.5f}", "tasso opzioni": "{:.3%}",
                                   "div. yield": "{:.3%}", "PV dividendi": "{:,.1f}", L("tasso curva esterna"): "{:.3%}",
                                   L("div. yield (sconto curva esterna)"): "{:.3%}"}), width="stretch", hide_index=True)
    st.download_button("⬇️ Curve CSV", pil.to_csv(index=False).encode(), f"{code}_{busdate}_curve.csv", "text/csv")

    st.markdown(f"#### Tassi: opzioni vs {L('curva esterna')}")
    c1, c2 = st.columns(2)
    ycols = [c for c in ["tasso opzioni", L("tasso curva esterna")] if c in rt]
    c1.plotly_chart(charts.lines(rt.assign(**{c: rt[c] * 100 for c in ycols}), "T", ycols, ylab="tasso zero (%)",
                                 xlab="maturity (anni)"), width="stretch")
    if L("spread opzioni − curva esterna (bp)") in rt:
        c2.plotly_chart(charts.bars(rt["T"].round(2).astype(str), rt[L("spread opzioni − curva esterna (bp)")],
                                    xlab="maturity (anni)", ylab="spread (bp)"), width="stretch")
    st.dataframe(rt.style.format(precision=4), width="stretch", hide_index=True)

    st.markdown("#### Forward: opzioni vs future sull'indice")
    fc = [c for c in ["F opzioni", L("F future")] if c in ft]
    st.plotly_chart(charts.lines(ft, "T", fc, ylab="punti indice", xlab="maturity (anni)", dash_cols=(L("F future"),)),
                    width="stretch")
    st.dataframe(ft.style.format(precision=3), width="stretch", hide_index=True)

    st.markdown("#### Dividendi: impliciti vs future sui dividendi" if not prod.is_total_return else
                "#### Carry implicito (indice total return: dividendi reinvestiti)")
    c1, c2 = st.columns(2)
    if "div. yield (DF opzioni)" in dt:
        yc = [c for c in ["div. yield (DF opzioni)", L("div. yield (curva esterna)")] if c in dt]
        c1.plotly_chart(charts.lines(dt.assign(**{c: dt[c] * 100 for c in yc}), "T", yc, ylab="dividend yield (%)",
                                     xlab="maturity (anni)"), width="stretch")
    if not pdv.empty:
        full = pdv.dropna(subset=["impliciti opzioni"]).set_index("periodo")
        c2.plotly_chart(charts.grouped_bars(full, ["future (lordi)", "impliciti opzioni"], ylab="punti indice"),
                        width="stretch")
        st.dataframe(pdv.style.format(precision=3), width="stretch", hide_index=True)
    st.dataframe(dt.style.format(precision=4), width="stretch", hide_index=True)
    if not rp.empty:
        st.markdown("#### Repo implicito")
        st.dataframe(rp.style.format(precision=4), width="stretch", hide_index=True)
    if not sch.empty:
        with st.expander("Calendario dividendi lordi (dai future, con stagionalità)"):
            st.dataframe(sch, width="stretch", hide_index=True)

    cons = {}
    for dsc in DISCOUNTS:
        try:
            cons[DISCOUNTS[dsc]] = curves.parity_consistency(get_market(code, busdate, filt, spot_override,
                                                                        spot_version, dsc).points)
        except Exception:
            pass
    if cons:
        st.dataframe(pd.DataFrame(cons).T.style.format(precision=3), width="stretch")
    try:
        spot_ref = SpotStore.for_product(prod, get_client(code), offline=True).on(busdate, md.spot_series)
    except Exception:
        spot_ref = None
    explanation(curves.explain(rt0, ft0, pdv, rp0, spot_ref,
                               ext or curves.ExternalData(currency=CCY), DISCOUNTS[md.discount], cons, SPOT_SRC))


def panel_smile():
    st.subheader("Smile per scadenza: mercato vs modello")
    definition(f"**{vs.spec.label}** — {vs.spec.factory().description}\n\n"
               "Punti pieni: settlement OTM usati nel fit. Croci: punti esclusi (motivo nel tooltip). "
               "Linea: modello, comprese le ali estrapolate secondo la politica scelta.", "smile")
    labels = [e.strftime("%b-%y") for e in vs.expiries]
    sel = st.multiselect("Scadenze", list(range(len(labels))), default=[0, min(6, len(labels) - 1), len(labels) - 1],
                         format_func=lambda i: labels[i], max_selections=4)
    xm = st.radio("Asse x", ["moneyness", "strike"], horizontal=True)
    if sel:
        st.plotly_chart(charts.smile(vs, sel, xm, True, base), width="stretch")
    res = vs.residuals()
    st.plotly_chart(charts.residuals(res[res["expiry"].isin([vs.expiries[i] for i in sel])]), width="stretch")
    st.subheader("Parametri calibrati")
    pt = vs.params_table()
    st.dataframe(pt, width="stretch", hide_index=True)
    show_card(dg.smoothing_card(vs), expanded=True)


def panel_surface():
    st.subheader("Matrice di volatilità (moneyness × maturity)")
    definition("""Righe: tenor standard (1M…7Y) e scadenze quotate; colonne: moneyness K/F (o K/S). Interpolazione in
tempo lineare in varianza totale a moneyness fissa; fuori dall'area quotata si applicano le politiche di estrapolazione.
Colori delle celle: 🟨 estrapolato sulle ali (strike non quotati), 🟪 estrapolato in tempo (prima della prima o dopo
l'ultima scadenza), bianco = interpolato dentro l'area quotata. ⚠ = cella con violazione butterfly/calendar.""",
               "superficie")
    c1, c2 = st.columns([3, 1])
    preset = c2.selectbox("Griglia", ["standard", "Matrice di mercato (1M–10Y)"], key="grid_preset",
                          help="La matrice di mercato usa tenor 1M…10Y e moneyness 80–120%: con 'K/S – spot' nella "
                               "barra laterale è confrontabile con le matrici di volatilità per tenor standard.")
    if preset.startswith("Matrice"):
        m0, t0 = [80, 90, 95, 97.5, 100, 102.5, 105, 110, 120], ["1M", "2M", "3M", "6M", "9M", "1Y", "18M", "2Y", "3Y",
                                                                  "4Y", "5Y", "7Y", "10Y"]
    else:
        m0, t0 = [m * 100 for m in DEFAULT_MONEYNESS], DEFAULT_TENORS
    c2.caption(f"Moneyness su base **{MNY}** (barra laterale)")
    mny_txt = c2.text_input("Moneyness (%)", ", ".join(f"{m:g}" for m in m0), key=f"mny_{preset}")
    ten_txt = c2.text_input("Tenor", ", ".join(t0), key=f"ten_{preset}")
    inc = c2.checkbox("Includi scadenze quotate", not preset.startswith("Matrice"), key=f"inc_{preset}")
    try:
        mny = [float(x) / 100 for x in mny_txt.replace(";", ",").split(",") if x.strip()]
        tens = [x.strip().upper() for x in ten_txt.split(",") if x.strip()]
        vol, stat, K, pil = vs.grid(mny, tens, inc, base)
    except ValueError as exc:
        st.error(str(exc))
        return
    mask = arbitrage_mask(vs, vol, pil, mny, base)
    sty = (vol * 100).style.format("{:.2f}").apply(lambda _: stat.map(lambda s: STATUS_COLORS.get(s, "")), axis=None)
    c1.dataframe(sty, width="stretch", height=min(36 * len(vol) + 40, 900))
    c2.download_button("⬇️ Matrice CSV", (vol * 100).to_csv().encode(), f"{code}_{busdate}_vol.csv", "text/csv")
    c2.download_button("⬇️ Strike CSV", K.to_csv().encode(), f"{code}_{busdate}_strike.csv", "text/csv")
    t1, t2 = st.tabs(["Superficie 3D", "Heatmap"])
    with t1:
        kind, cam, pts, sq = surface_controls("mat")
        st.plotly_chart(surface_figure(kind, cam, pts, sq, 680), width="stretch", config={"displaylogo": False})
    t2.plotly_chart(charts.heatmap(vol * 100, mask=mask, fmt=".1f"), width="stretch")
    n_ext = (stat != "interpolato").to_numpy().mean()
    explanation(f"{n_ext:.0%} delle celle è **estrapolato** (fuori dagli strike/scadenze quotati): lì il valore dipende "
                f"dalla politica scelta ({WINGS[wings]}; {LONG[long_end]}), non dai prezzi. "
                f"{int(mask.to_numpy().sum())} celle segnalate ⚠ per arbitraggio.",
                "monitor" if mask.to_numpy().any() else "info")


def panel_query():
    st.subheader("Interroga la superficie")
    bibliography("interroga")
    c1, c2, c3 = st.columns(3)
    kind = c1.radio("Strike come", ["% moneyness", "punti indice"], horizontal=True)
    if kind == "% moneyness":
        mny = c1.number_input("Moneyness (%)", 10.0, 300.0, 90.0, 1.0)
        kw = {"moneyness": mny / 100}
    else:
        strike = c1.number_input("Strike", 1.0, 100000.0, float(round((spot or vs.Fs[0]) / 50) * 50), 50.0)
        kw = {"strike": strike}
    mk = c2.radio("Scadenza come", ["scadenza quotata", "data", "tenor"], horizontal=True)
    if mk == "scadenza quotata":
        e = c2.selectbox("Scadenza", vs.expiries, format_func=lambda d: d.strftime("%d/%m/%Y"))
        kw["expiry"] = e
    elif mk == "data":
        kw["expiry"] = c2.date_input("Data di scadenza", value=vs.expiries[min(5, len(vs.expiries) - 1)],
                                     min_value=busdate)
    else:
        kw["tenor"] = c2.text_input("Tenor (es. 3M, 18M, 2Y)", "1Y")
    try:
        q = vs.query(base=base, **kw)
    except Exception as exc:
        st.error(str(exc))
        return
    c3.metric("Volatilità implicita", f"{q['iv']:.2%}")
    c3.write(f"Stato: **{q['status']}**")
    a, b, c, d = st.columns(4)
    a.metric("Strike", f"{q['strike']:,.1f}")
    b.metric("Forward", f"{q['forward']:,.2f}")
    c.metric("Moneyness K/F", f"{q['moneyness_fwd']:.2%}")
    d.metric("T (anni)", f"{q['T']:.3f}")
    g = pd.DataFrame({"Call": {"prezzo (pti)": q["call"], f"{CCY}/contratto": q["cash_per_contract"]["call"], **q["greeks_call"]},
                      "Put": {"prezzo (pti)": q["put"], f"{CCY}/contratto": q["cash_per_contract"]["put"], **q["greeks_put"]}})
    st.dataframe(g.style.format("{:,.4f}"), width="stretch")
    if q["market"]:
        st.caption("Settlement di mercato sullo stesso strike/scadenza")
        st.dataframe(pd.DataFrame(q["market"]), hide_index=True)
    explanation(
        f"Vol {q['iv']:.2%} per strike {q['strike']:,.0f} ({q['moneyness_fwd']:.1%} del forward"
        + (f", {q['moneyness_spot']:.1%} dello spot" if q["moneyness_spot"] else "") + f") a {q['T']:.2f} anni. "
        + {"quotato": "Il punto coincide con un settlement usato nel fit: il valore è il fit del modello su quel prezzo.",
           "interpolato": "Il punto è dentro l'area quotata: valore interpolato dal modello tra prezzi osservati."}.get(
            q["status"], f"Il punto è **{q['status']}**: fuori dall'area coperta dai prezzi, il valore dipende dalla "
                         "politica di estrapolazione e va usato con cautela.")
        + " Greche: delta forward (Black-76), gamma per punto indice, vega per 1 punto di vol, theta per giorno.",
        "info" if q["status"] in ("quotato", "interpolato") else "monitor")


def panel_arbitrage():
    st.subheader("Consistenza finanziaria e lettura della superficie")
    rep = get_arb(*SKEY)
    bibliography("arbitraggio")
    show_card(dg.surface_summary(vs, rep, md.quality), expanded=True)
    for c in dg.arbitrage_cards(rep, vs):
        show_card(c, expanded=c.severity != "info")
    st.caption("Controlli sui settlement grezzi (indipendenti dal metodo): "
               f"{rep.summary['market_butterfly_n']} violazioni di convessità, "
               f"{rep.summary['market_calendar_n']} di calendar.")


@st.cache_resource(show_spinner="Calibrazione di tutti i metodi…")
def compare_methods(key):
    rows, surfaces = [], {}
    import time
    for m in METHODS:
        t = time.time()
        try:
            s = get_surface(*key[:6], m, key[7], key[8], key[9])
            r = check_surface(s)
            res = s.residuals()
            rows.append({"metodo": METHODS[m].label, "livello": METHODS[m].level,
                         "RMSE vol (pti)": s.fit_info["rmse_vol"] * 100, "max err vol (pti)": s.fit_info["max_abs_err_vol"] * 100,
                         "RMSE prezzo (pti)": float(np.sqrt((res["err_price"] ** 2).mean())),
                         "butterfly": r.summary["butterfly_n"], "di cui nel quotato": r.summary["butterfly_inside_n"],
                         "calendar": r.summary["calendar_n"], "calendar nel quotato": r.summary["calendar_inside_n"],
                         "no-arb per costruzione": "sì" if METHODS[m].arbitrage_free else "no",
                         "tempo (s)": time.time() - t})
            surfaces[m] = s
        except Exception as exc:
            rows.append({"metodo": METHODS[m].label, "errore": str(exc)})
    return pd.DataFrame(rows), surfaces


def panel_methods():
    st.subheader("Confronto dei metodi (dal più semplice al più sofisticato)")
    definition("Tutti i metodi sono calibrati sugli stessi punti, con la stessa politica sulle ali. Si confrontano "
               "aderenza ai prezzi (RMSE in vol e in prezzo) e consistenza (violazioni di arbitraggio, totali e "
               "dentro l'area quotata).", "metodi")
    if not st.button("Esegui confronto (circa 10–20 s)"):
        return
    tbl, surf = compare_methods(SKEY)
    st.dataframe(tbl.style.format(precision=3), width="stretch", hide_index=True)
    i = st.selectbox("Scadenza per il confronto degli smile", range(len(vs.expiries)),
                     format_func=lambda j: vs.expiries[j].strftime("%b-%y"), index=min(6, len(vs.expiries) - 1))
    import plotly.graph_objects as go
    fig = go.Figure()
    e = vs.expiries[i]
    u = vs.points[(vs.points["expiry"] == e) & vs.points["used"]]
    fig.add_trace(go.Scatter(x=u["moneyness"] * 100, y=u["iv"] * 100, mode="markers", name="mercato",
                             marker=dict(color=charts.INK, size=8)))
    for n, (m, s) in enumerate(s_ for s_ in surf.items() if s_[0] in ("pchip", "poly2", "sabr", "svi", "svi_af", "essvi")):
        j = s.expiries.index(e) if e in s.expiries else None
        if j is None:
            continue
        k, v = s.smile(j)
        fig.add_trace(go.Scatter(x=np.exp(k) * 100, y=v * 100, mode="lines", name=METHODS[m].label,
                                 line=dict(color=charts.SERIES[n], width=2)))
    st.plotly_chart(charts._layout(fig, None, "moneyness K/F (%)", "vol (%)", 460), width="stretch")
    ok = tbl.dropna(subset=["RMSE vol (pti)"])
    best_fit = ok.loc[ok["RMSE vol (pti)"].idxmin(), "metodo"]
    clean = ok[(ok["butterfly"] == 0) & (ok["calendar"] == 0)]
    txt = [f"Il fit più aderente è **{best_fit}**. "]
    if len(clean):
        b = clean.loc[clean["RMSE vol (pti)"].idxmin()]
        txt.append(f"Tra i metodi **senza alcuna violazione** di arbitraggio il più aderente è **{b['metodo']}** "
                   f"(RMSE {b['RMSE vol (pti)']:.2f} pti): è la scelta consigliata per il pricing.")
    txt.append("Gli interpolatori passano esattamente per i prezzi ma ereditano rumore e incoerenze; i polinomi sono "
               "rigidi e pericolosi sulle ali; SVI per scadenza è molto aderente ma non garantisce il calendar tra "
               "scadenze; SSVI/eSSVI sono privi di arbitraggio ma, con 3 parametri per scadenza, non seguono skew e "
               "curvatura delle scadenze brevi. SVI senza arbitraggio unisce l'aderenza di SVI e l'assenza di "
               "arbitraggio (vincolo di calendar dove ci sono dati, inviluppo crescente sulle ali).")
    explanation("\n\n".join(txt))


def panel_export():
    st.subheader("Export per i pricer e report")
    bibliography("export")
    rep = get_arb(*SKEY)
    cards = [dg.surface_summary(vs, rep, md.quality), dg.generic_card("Qualità dati", dq.DEFINITION, dq.explain(md.quality, prod.source_label))]
    cards += dg.arbitrage_cards(rep, vs) + [dg.smoothing_card(vs)]
    cards.append(dg.generic_card("Bibliografia e fonti", "Riferimenti per ogni misura calcolata nel report.",
                                 refs_mod.full_markdown(code)))
    meta = {"Prodotto": f"{prod.name} ({code})", "Data": busdate, "Spot": spot, "Metodo": vs.spec.label,
            "Ali": WINGS[wings], "Lato lungo": LONG[long_end], "Sconto": DISCOUNTS[md.discount]}
    vol, _, _, _ = vs.grid()
    html = dg.to_html(cards, f"{APP_NAME} – Superficie di volatilità {code} – {busdate}", meta,
                      {"Matrice vol (%)": (vol * 100).round(2), "Forward": md.fwd.drop(columns=["outliers"])})
    c1, c2, c3 = st.columns(3)
    rt, ft, dt, pdv, sch, rp, pil = curves_bundle()
    extra = {"curve_tenor": pil, "tassi_opzioni_vs_bce": rt, "forward_opzioni_vs_future": ft,
             "dividend_yield": dt, "dividendi_periodo": pdv, "calendario_dividendi": sch, "repo_implicito": rp}
    c1.download_button("⬇️ Pacchetto ZIP (CSV + JSON + report)", export.to_zip(vs, report_html=html, extra_tables=extra),
                       f"{code}_{busdate}_{method}.zip", "application/zip")
    c2.download_button("⬇️ Report HTML", html.encode("utf-8"), f"{code}_{busdate}_report.html", "text/html")
    c3.download_button("⬇️ Report Markdown", dg.to_markdown(cards, f"{APP_NAME} – Superficie di volatilità {code} – {busdate}", meta).encode("utf-8"),
                       f"{code}_{busdate}_report.md", "text/markdown")
    explanation("Lo ZIP contiene: matrice vol, matrice di stato (quotato/estrapolato), strike, curva forward/DF/"
                "dividendi, curve su tenor standard (forward, tasso, dividend yield, confronto con curva esterna/future), "
                "parametri del modello, punti IV e `surface.json` (convenzioni: k=ln(K/F), w=σ²T, "
                "ACT/365F, Black-76) pronto per un pricer di strutturati.")


# =========================================================================== ANALISI
def pick_T(key, default=6):
    labels = [e.strftime("%b-%y") for e in vs.expiries]
    i = st.selectbox("Scadenza", range(len(labels)), format_func=lambda j: labels[j], key=key,
                     index=min(default, len(labels) - 1))
    return i, vs.Ts[i], labels[i]


def panel_density():
    st.subheader("Densità risk-neutral e probabilità implicite")
    definition(density.DEFINITION, "densita")
    i, T, lab = pick_T("dens")
    F = float(vs.curve.forward(T))
    lvl = st.number_input("Livello per la probabilità (punti indice)", 1.0, 1e5, float(round(F * 0.8 / 50) * 50), 50.0)
    d = density.rnd(vs, T)
    raw = density.raw_density(vs.points, vs.expiries[i])
    st.plotly_chart(charts.density(d, raw, spot, F), width="stretch")
    mom = density.moments(d, F)
    pr = density.prob_level(vs, T, lvl)
    c1, c2 = st.columns(2)
    c1.dataframe(pd.Series(mom).rename("valore").to_frame().style.format("{:,.4f}"), width="stretch")
    c2.dataframe(pd.Series(pr).rename("valore").to_frame().style.format("{:,.4f}"), width="stretch")
    st.plotly_chart(charts.lines(d.assign(m=d["moneyness"] * 100), "m", ["prob_above", "prob_above_flat"],
                                 ylab="P(S_T > K)", xlab="moneyness K/F (%)", dash_cols=("prob_above_flat",)),
                    width="stretch")
    explanation(density.explain(mom, T, lab, pr), "monitor" if mom["neg_density_points"] else "info")


def panel_varswap():
    st.subheader("Varianza model-free, variance swap e indice di volatilità")
    definition(varswap.DEFINITION, "varswap")
    days = st.slider("Orizzonte indice (giorni)", 7, 365, 30)
    idx = varswap.vol_index(vs, days)
    ts = varswap.term_structure(vs)
    be = varswap.by_expiry(vs)
    st.metric(f"Indice sintetico {prod.underlying_code} {days}g", f"{idx['indice']:.2f}")
    st.plotly_chart(charts.lines(ts, "T", ["vol var swap %", "vol ATM %"], ylab="vol (%)", xlab="maturity (anni)"),
                    width="stretch")
    st.dataframe(ts.style.format(precision=2), width="stretch", hide_index=True)
    st.dataframe(be.style.format(precision=2), width="stretch", hide_index=True)
    explanation(varswap.explain(ts, idx, be, prod.underlying_code))


def panel_localvol():
    st.subheader("Volatilità locale (Dupire) e volatilità forward")
    definition(localvol.DEFINITION, "localvol")
    lv = localvol.local_vol_grid(vs)
    fv = localvol.forward_vol(vs)
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.heatmap(lv["local"], "Vol locale (%)", mask=lv["undefined"]), width="stretch")
    c2.plotly_chart(charts.heatmap(lv["implied"], "Vol implicita (%)"), width="stretch")
    st.dataframe(fv["atm"].style.format(precision=2), width="stretch", hide_index=True)
    st.plotly_chart(charts.heatmap(fv["smiles"], "Smile forward-start approssimato (%)"), width="stretch")
    explanation(localvol.explain(lv, fv), "monitor" if lv["undefined"].to_numpy().any() else "info")


def panel_realized():
    st.subheader("Volatilità realizzata vs implicita")
    definition(realized.DEFINITION, "realizzata")
    s = md.spot_series
    if s.empty:
        st.warning("Nessuno storico dello spot: caricare un CSV dalla barra laterale.")
        return
    rv = realized.realized(s)
    cn = realized.cone(rv)
    imp = {}
    for t in ["1M", "3M", "6M", "1Y"]:
        T = tenor_to_years(t)
        imp[t] = (float(vs.vol_k(0.0, T)), float(np.sqrt(varswap.var_strike_surface(vs, T))))
    vr = realized.vrp(cn, imp)
    st.plotly_chart(charts.lines(rv.reset_index().rename(columns={"index": "data", "date": "data"}), "data",
                                 list(rv.columns), ylab="vol realizzata", xlab=None), width="stretch")
    c1, c2 = st.columns(2)
    c1.dataframe((cn.drop(columns=["n oss."]) * 100).round(2).join(cn["n oss."]) if not cn.empty else cn,
                 width="stretch")
    c2.dataframe(vr.style.format(precision=2), width="stretch", hide_index=True)
    beta = None
    hs = st.session_state.get("hist_surfaces", {})
    if len(hs) >= 8:
        atm = pd.Series({pd.Timestamp(d): float(v.vol_k(0.0, 0.25)) for d, v in hs.items()}).sort_index()
        beta = realized.spot_vol_beta(s, atm)
    else:
        st.caption("Per il beta spot-vol calcolare prima le serie storiche in *Mercato → Variazioni tra date*.")
    explanation(realized.explain(cn, vr, beta, len(s)), "monitor" if len(s) < 70 else "info")


# =========================================================================== MERCATO
def panel_quality():
    st.subheader("Qualità dei dati importati")
    definition(dq.DEFINITION, "qualita")
    q = md.quality
    st.dataframe(q.by_expiry, width="stretch", hide_index=True)
    if not q.issues.empty:
        st.dataframe(q.issues, width="stretch", hide_index=True)
    sev = "block" if q.status_counts.get("scartato") else ("monitor" if q.status_counts.get("con riserve") else "info")
    explanation(dq.explain(q, prod.source_label), sev)


def panel_oi():
    st.subheader("Open interest e volumi")
    definition(positioning.DEFINITION, "oi")
    ch = md.snapshot.chain
    be = positioning.by_expiry(ch)
    if spot:
        be["nozionale OI (mln)"] = be["OI totale"] * prod.multiplier * spot / 1e6
    be = be.rename(columns=money)
    mp = positioning.max_pain(ch)
    st.plotly_chart(charts.grouped_bars(be, ["OI call", "OI put"], ylab="contratti"), width="stretch")
    st.dataframe(be.style.format(precision=2), width="stretch")
    e = st.selectbox("Scadenza per la distribuzione per strike", sorted(ch["expiry"].unique()), key="oi_e")
    g = ch[ch["expiry"] == e].pivot_table(index="strike", columns="cp", values="open_interest", aggfunc="sum").fillna(0)
    g.columns = ["OI call" if c == "C" else "OI put" for c in g.columns]
    st.plotly_chart(charts.grouped_bars(g, list(g.columns), xlab="strike", ylab="contratti"), width="stretch")
    st.dataframe(mp, width="stretch", hide_index=True)
    doi = None
    prev = [d for d in client.cached_dates() if d < busdate]
    if prev:
        dA = st.selectbox("ΔOI rispetto al", prev, key="doi")
        try:
            chA = get_market(code, dA, filt, spot_override, spot_version, discount).snapshot.chain
            doi = positioning.delta_oi(chA, ch)
            st.dataframe(doi.head(30), width="stretch", hide_index=True)
        except Exception as exc:
            st.caption(f"ΔOI non disponibile: {exc}")
    explanation(positioning.explain(ch, be, mp, spot, doi, prod.multiplier, CCY, prod.source_label))


@st.cache_resource(show_spinner="Indicatori di sentiment sulla storia in cache…")
def sentiment_data(code, dates_: tuple, spot_version):
    cl = get_client(code)
    store = SpotStore.for_product(get_product(code), cl, offline=True)
    ser = store.refresh()     # offline: solo cache locale (STOXX salvato e chiusure Eurex delle date in cache)
    spots = {d: store.on(d, ser) for d in dates_}
    snaps = {}
    for d in dates_:
        try:
            snaps[d] = cl.snapshot(d).chain
        except Exception:
            pass
    ts, en = sentiment.series(snaps, spots, get_product(code).tick, get_product(code).multiplier)
    return ts, en, spots


def panel_sentiment():
    st.subheader("Sentiment e flussi dall'open interest")
    definition(sentiment.DEFINITION, "sentiment")
    ds = tuple(sorted(d for d in client.cached_dates() if d <= busdate))
    if len(ds) < 3:
        st.info(f"Servono almeno 3 date in cache fino al {busdate:%d/%m/%Y} (ora {len(ds)}): scaricarle da "
                f"*Mercato → Variazioni tra date* (default: ultime {resolve_history_days(None, prod)} sedute).")
        return
    ts, en, spots = sentiment_data(code, ds, spot_version)
    mon = sentiment.monitor_table(ts)
    last = ts.iloc[-1]
    m = mon.set_index("indicatore")

    def d5(c, fmt):
        return format(m.loc[c, "Δ 5g"], fmt) + " in 5g" if c in m.index and pd.notna(m.loc[c, "Δ 5g"]) else None
    k = st.columns(6)
    k[0].metric("Put/call ratio OI", f"{last['PCR OI']:.3f}", d5("PCR OI", "+.3f"), delta_color="off")
    k[1].metric("PCR delta-adjusted", f"{last['PCR delta']:.3f}", d5("PCR delta", "+.3f"), delta_color="off")
    k[2].metric("Put OTM < 95% spot", f"{last['quota put OTM <95%']:.0%}", d5("quota put OTM <95%", "+.1%"),
                delta_color="off")
    k[3].metric("Delta netto OI", f"{last['delta netto OI (mln)'] / 1e3:,.1f} mld {CCY}",
                d5("delta netto OI (mln)", "+,.0f").replace(" in", f" mln {CCY} in") if d5("delta netto OI (mln)", "+,.0f") else None,
                delta_color="off")
    k[4].metric("Put wall / call wall", f"{last['put wall']:,.0f} / {last['call wall']:,.0f}",
                f"spot {last['spot']:,.0f}" if last["spot"] else None, delta_color="off")
    k[5].metric("Skew 3M 90−100", f"{last['skew 3M 90-100 (pti)']:.2f} pti", d5("skew 3M 90-100 (pti)", "+.2f"),
                delta_color="off")

    with st.container(border=True):
        sect("Semaforo degli indicatori", f"posizione di oggi nella storia disponibile ({len(ts)} giorni)")
        st.dataframe(mon, width="stretch", hide_index=True, column_config={
            "percentile": st.column_config.ProgressColumn("percentile storico", min_value=0, max_value=100,
                                                          format="%.0f"),
            "oggi": st.column_config.NumberColumn(format="%.4g"), "Δ 1g": st.column_config.NumberColumn(format="%.3g"),
            "Δ 5g": st.column_config.NumberColumn(format="%.3g"), "min": st.column_config.NumberColumn(format="%.4g"),
            "max": st.column_config.NumberColumn(format="%.4g"),
            "z-score": st.column_config.NumberColumn(format="%.2f")})

    tsr = ts.reset_index()
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            sect("Put/call ratio", "su contratti, valore dei premi e delta")
            st.plotly_chart(charts.lines(tsr, "data", ["PCR OI", "PCR valore", "PCR delta"], xlab=None, ylab="rapporto",
                                         height=320), width="stretch", config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            sect("Variazione giornaliera dell'OI", "contratti")
            st.plotly_chart(charts.grouped_bars(ts[["ΔOI call", "ΔOI put"]].fillna(0).set_axis(
                [d.strftime("%d/%m") for d in ts.index]), ["ΔOI call", "ΔOI put"], ylab="contratti", height=320),
                width="stretch", config={"displayModeBar": False})
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            sect("Prezzo della protezione", "skew e inclinazione dalle vol grezze, punti di vol")
            st.plotly_chart(charts.lines(tsr, "data", ["skew 3M 90-100 (pti)", "skew 1Y 90-100 (pti)",
                                                       "inclinazione 1M−1Y (pti)"], xlab=None, ylab="punti vol",
                                         height=320), width="stretch", config={"displayModeBar": False})
    with c2:
        with st.container(border=True):
            sect("Spot e livelli di concentrazione", "put wall e call wall (scadenze ≤ 1 anno)")
            st.plotly_chart(charts.lines(tsr, "data", ["spot", "put wall", "call wall"], xlab=None, ylab="punti indice",
                                         height=320, dash_cols=("put wall", "call wall")), width="stretch",
                            config={"displayModeBar": False})

    st.markdown("#### Flussi tra due date")
    w = st.select_slider("Finestra (giorni di borsa)", [1, 2, 5, 10, 20, len(ds) - 1], value=min(5, len(ds) - 1))
    dA, dB = ds[-1 - w], ds[-1]
    fl = sentiment.flows(en[dA], en[dB], spots.get(dA), spots.get(dB), prod.multiplier)
    fs = sentiment.flow_summary(fl)
    st.caption(f"Dal {dA:%d/%m/%Y} al {dB:%d/%m/%Y}: {len(fl)} serie con OI variato. Classificazione dalla vol "
               "implicita della serie (o dal prezzo al netto del delta se la vol non si muove).")
    if fs.empty:
        st.info("Nessuna variazione di OI nella finestra.")
    else:
        c1, c2 = st.columns([1.15, 1], gap="medium")
        c1.dataframe(fs.rename(columns=money).style.format({"contratti": "{:+,.0f}", money("nozionale (mln)"): "{:+,.1f}",
                                                          money("delta (mln)"): "{:+,.1f}"}),
                     width="stretch", hide_index=True)
        bf = sentiment.bucket_flows(fl)
        c2.plotly_chart(charts.heatmap(bf, "ΔOI per scadenza e moneyness K/S", diverging=True, fmt=",.0f",
                                       unit=" contr."), width="stretch")
        with st.expander(f"Dettaglio delle {len(fl)} serie"):
            st.dataframe(fl.drop(columns=["delta", "F", "F A", "iv A", "iv B"], errors="ignore").round(3).rename(columns=money),
                         width="stretch", hide_index=True)

    st.markdown("#### Registro dei blocchi")
    mn = st.number_input("Variazione minima di OI (contratti)", 100, 50000, 500, 100)
    bl = sentiment.block_log(en, spots, mn, prod.multiplier)
    if bl.empty:
        st.info("Nessun blocco sopra soglia.")
    else:
        st.dataframe(bl.sort_values("data", ascending=False).round(3).rename(columns=money), width="stretch",
                     hide_index=True, height=360)
        st.download_button("⬇️ Registro CSV", bl.to_csv(index=False).encode(), f"{code}_blocchi_OI.csv", "text/csv")
    explanation(sentiment.explain(ts, mon, fs, fl, w, prod.multiplier, CCY))


def surfaces_for(dates_, meth):
    out = st.session_state.setdefault("hist_surfaces_all", {})
    res = {}
    bar = st.progress(0.0, "Calibrazione serie…")
    for n, d in enumerate(dates_):
        key = (d, meth, wings, long_end)
        if key not in out:
            try:
                out[key] = get_surface(code, d, filt, None, spot_version, discount, meth, wings, long_end, "forward")
            except Exception:
                continue
        res[d] = out[key]
        bar.progress((n + 1) / len(dates_), f"{d}")
    bar.empty()
    return res


def panel_history():
    st.subheader("Variazioni della superficie tra date")
    definition(hist.DEFINITION, "variazioni")
    cached = client.cached_dates()
    if prod.is_file_feed:
        st.caption(f"Date importate: {len(cached)}. Per {prod.code} lo storico è quello importato da file "
                   "(barra laterale, 📥 Importa dati): ogni nuova data importata lo allunga.")
    else:
        history_download(cached)
    if len(cached) < 2:
        st.info("Servono almeno due date in cache: " + ("importarne un'altra." if prod.is_file_feed
                                                          else "usare il pulsante di download."))
        return
    _history_body(cached)


def history_download(cached):
    """Download dello storico dall'API (prodotti Eurex)."""
    c0, c1, c2 = st.columns([1, 1.2, 1.4], vertical_alignment="bottom")
    n_days = c0.number_input("Sedute da scaricare", min_value=MIN_HISTORY_DAYS,
                             max_value=max(MIN_HISTORY_DAYS, len(dates)), value=resolve_history_days(None, prod),
                             step=1, key=f"history_days_{code}",
                             help=f"Sedute Eurex a ritroso dall'ultima disponibile (minimo {MIN_HISTORY_DAYS}: il "
                                  "sentiment richiede 3 date). Le date già in cache non si riscaricano.")
    window = last_sessions(dates, int(n_days))
    n_new = sum(d not in cached for d in window)
    choice = None
    if c1.button(f"⬇️ Scarica le ultime {int(n_days)} sedute ({n_new} nuove)", width="stretch"):
        choice = int(n_days)
    if c2.button(f"⬇️ Scarica tutte le date disponibili ({len(dates)}, "
                 f"{sum(d not in cached for d in dates)} nuove)", width="stretch"):
        choice = ALL_DATES
    if choice is not None:
        p = st.progress(0.0)
        client.history(days=choice, progress=lambda i, n, d: p.progress(i / n, f"{d}"))
        p.empty()
        get_dates.clear()
        st.rerun()
    st.caption(f"Date in cache: {len(cached)}. Lo storico in cache cresce a ogni utilizzo; Eurex espone circa "
               "2 mesi di date, quindi la cache è l'unico storico più lungo.")


def _history_body(cached):
    a, b = st.columns(2)
    dB = a.selectbox("Data finale (B)", cached, index=0)
    dA = b.selectbox("Data iniziale (A)", [d for d in cached if d < dB] or cached, index=0)
    vsA = get_surface(code, dA, filt, None, spot_version, discount, method, wings, long_end, "forward")
    vsB = get_surface(code, dB, filt, None, spot_version, discount, method, wings, long_end, "forward")
    res = hist.compare(vsA, vsB)
    st.plotly_chart(charts.heatmap(res["delta_grid"], f"Δ vol {dA} → {dB} (punti)", diverging=True, fmt=".2f",
                                   unit=" pti"), width="stretch")
    st.dataframe(res["indicators"].style.format(precision=2), width="stretch")
    c1, c2 = st.columns(2)
    c1.caption("Scomposizione livello / inclinazione / curvatura")
    c1.dataframe(res["components"].style.format(precision=3), width="stretch")
    c2.caption("Sticky strike vs sticky moneyness")
    c2.dataframe(res["stickiness"].style.format(precision=3), width="stretch")
    explanation(hist.explain_compare(res, dA, dB))

    st.subheader("Serie storiche e PCA")
    meth_s = st.selectbox("Metodo per le serie (più veloce = SVI/SSVI)", ["svi", "svi_af", "ssvi", "essvi"], index=2)
    rng = st.slider("Intervallo", min_value=min(cached), max_value=max(cached), value=(min(cached), max(cached)))
    if st.button("Calcola serie storiche"):
        ds = [d for d in cached if rng[0] <= d <= rng[1]]
        surf = surfaces_for(sorted(ds), meth_s)
        st.session_state["hist_surfaces"] = surf
    surf = st.session_state.get("hist_surfaces")
    if surf:
        ser = hist.series(surf)
        for col, lab in [("atm", "vol ATM"), ("skew_90_110", "skew 90-110"), ("forward", "forward")]:
            piv = ser.pivot(index="date", columns="tenor", values=col)
            piv = piv[[t for t in hist.TENORS if t in piv.columns]]
            dfp = (piv * (100 if col != "forward" else 1)).reset_index()
            st.plotly_chart(charts.lines(dfp, "date", list(piv.columns[:6]), title=lab, xlab=None), width="stretch")
        try:
            pc = hist.pca(surf)
            st.dataframe(pc["explained"].rename("varianza spiegata").to_frame().style.format("{:.1%}"))
            cols = st.columns(len(pc["loadings"]))
            for c, (n, L) in zip(cols, pc["loadings"].items()):
                c.plotly_chart(charts.heatmap(L, n, diverging=True, fmt=".2f", unit=""), width="stretch")
            explanation(hist.explain_pca(pc))
        except ValueError as exc:
            st.caption(str(exc))


# =========================================================================== RISCHIO
def panel_exposures():
    st.subheader("Esposizioni gamma / vega / delta sull'open interest")
    definition(exposures.DEFINITION, "esposizioni")
    if not spot:
        st.warning("Spot non disponibile: impostarlo nella barra laterale.")
        return
    conv = st.radio("Convenzione sulla posizione dei dealer", list(exposures.CONVENTIONS), horizontal=True)
    ex = exposures.compute(md.snapshot.chain, vs, busdate, spot, prod.multiplier)
    if ex.empty:
        explanation(exposures.NO_OPEN_INTEREST)
        return
    ag = exposures.aggregate(ex, conv)
    pr = exposures.profile(ex, vs, spot, conv, prod.multiplier)
    bs = ag["by_strike"] / 1e6
    st.plotly_chart(charts.grouped_bars(bs, ["gamma_cash_1pct", "gamma_net"], xlab="strike",
                                        ylab=f"mln {CCY} per 1% di indice"), width="stretch")
    st.plotly_chart(charts.lines(pr.assign(**{"gamma assoluta": pr["gamma assoluta"] / 1e6,
                                              "gamma netta": pr["gamma netta"] / 1e6}),
                                 "indice", ["gamma assoluta", "gamma netta"], ylab=f"mln {CCY} per 1%"),
                    width="stretch")
    st.dataframe((ag["by_expiry"] / 1e6).style.format("{:,.2f}"), width="stretch")
    explanation(exposures.explain(ag, pr, conv, spot, CCY), "monitor")


def panel_stress():
    st.subheader("Scenari di stress")
    definition(stress.DEFINITION, "stress")
    presets = ["Personalizzato", "Storico (tra due date)"] + list(stress.PRESETS)
    ch = st.selectbox("Scenario", presets, index=2)
    if ch in stress.PRESETS:
        sc = stress.PRESETS[ch]
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        sc = stress.Scenario("personalizzato", c1.number_input("Parallelo (pti)", -30.0, 50.0, 0.0, 0.5),
                             c2.number_input("Skew al 90% (pti)", -10.0, 20.0, 0.0, 0.5),
                             c3.number_input("Term a 3M (pti)", -20.0, 30.0, 0.0, 0.5),
                             c4.number_input("Spot (%)", -50.0, 50.0, 0.0, 1.0),
                             c5.selectbox("Regime", ["sticky_moneyness", "sticky_strike"]),
                             parallel_mode=c1.selectbox("Modo parallelo", ["additivo", "proporzionale"]))
        if ch.startswith("Storico"):
            cached = client.cached_dates()
            if len(cached) < 2:
                st.info("Servono date in cache (Mercato → Variazioni).")
                return
            a, b = st.columns(2)
            dB = a.selectbox("Al", cached, key="sB")
            dA = b.selectbox("Dal", [d for d in cached if d < dB] or cached, key="sA")
            vA = get_surface(code, dA, filt, None, spot_version, discount, method, wings, long_end, "forward")
            vB = get_surface(code, dB, filt, None, spot_version, discount, method, wings, long_end, "forward")
            st_ = SpotStore.for_product(prod, client, offline=True)
            SA, SB = st_.on(dA), st_.on(dB)
            sc = stress.Scenario(f"storico {dA}→{dB}", spot_pct=(SB / SA - 1) * 100 if SA and SB else 0.0,
                                 regime="sticky_moneyness", hist_delta=stress.hist_delta_from(vA, vB))
    res = stress.run(vs, sc, multiplier=prod.multiplier)
    ar = check_surface(res["shocked"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(charts.heatmap(res["dvol"], "Δ vol (pti) – strike fissi", diverging=True, fmt=".1f", unit=" pti"),
                    width="stretch")
    c2.plotly_chart(charts.heatmap(res["dput_cash"], f"Δ prezzo put ({CCY}/contratto)", diverging=True, fmt=",.0f",
                                   unit=f" {CCY}"), width="stretch")
    st.plotly_chart(charts.heatmap(res["dcall_cash"], f"Δ prezzo call ({CCY}/contratto)", diverging=True, fmt=",.0f",
                                   unit=f" {CCY}"), width="stretch")
    n = ar.summary["butterfly_n"] + ar.summary["calendar_n"]
    explanation(stress.explain(sc, res, ar.summary), "monitor" if n else "info")
    if n:
        for c in dg.arbitrage_cards(ar, res["shocked"])[:2]:
            show_card(c)


# =========================================================================== STRATEGIE
def _exp_label(e):
    return f"{pd.Timestamp(e):%b-%y} · {(e - busdate).days} g"


def panel_strategy():
    st.subheader("Strategy builder")
    defbox = st.container()          # definizione: si riempie dopo il calcolo, con i numeri della strategia

    def fill_definition(simple: str | None = None):
        with defbox:
            with st.expander("📖 Definizione", expanded=False):
                if simple:
                    st.markdown(simple)
                    st.divider()
                    st.markdown("#### Definizione tecnica")
                st.markdown(sg.DEFINITION)
            bibliography("strategie")

    with st.expander(f"📄 Condizioni del contratto {prod.code}", expanded=False):
        st.dataframe(pd.DataFrame(prod.terms(spot), columns=["voce", "condizione"]), width="stretch",
                     hide_index=True)
        st.caption(f"Fonte: specifiche ufficiali {prod.source_label} ({prod.page_url}). Quantità in **lotti**: "
                   f"un lotto è un contratto da {prod.multiplier:g} {CCY} per punto indice; le commissioni del "
                   "broker \"per lotto\" si applicano a ogni contratto negoziato.")
    exps = list(vs.expiries)
    chain = md.snapshot.chain
    c1, c2, c3, c4 = st.columns([2.2, 2, 1.2, 1])
    names = list(sg.TEMPLATES)
    tpl = c1.selectbox("Modello di partenza", names, index=names.index("Put spread"), key="sg_tpl")
    i6 = int(np.argmin(np.abs(vs.Ts - 0.5)))
    e1 = c2.selectbox("Scadenza", exps, index=i6, format_func=_exp_label, key="sg_exp")
    width = c3.number_input("Distanza strike OTM (%)", 1.0, 40.0, 5.0, 1.0, key="sg_w")
    qty = c4.number_input("Lotti", 1, 100000, 1, 1, key="sg_q")
    st.caption(f"{sg.TEMPLATES[tpl]} Strike in % dello spot, arrotondati a quelli quotati; la tabella delle gambe "
               "si può modificare (tipo, strike, scadenza, lotti: positivi = acquisto, negativi = vendita; "
               "moltiplicatore vuoto = quello del prodotto) e ampliare con nuove righe.")
    sig = (code, busdate, method, tpl, e1, width, qty)
    if st.session_state.get("sg_sig") != sig:
        try:
            legs0 = sg.template(tpl, vs, e1, width / 100, qty, chain=chain)
        except ValueError as exc:
            fill_definition()
            st.warning(str(exc))
            return
        _set_legs(sg.legs_frame(legs0), sig)
        st.session_state["sg_base"] = _legs_key(legs0)
    legs_df = st.data_editor(
        st.session_state["sg_legs"], num_rows="dynamic", width="stretch", hide_index=True,
        key=f"sg_editor_{st.session_state['sg_ver']}",
        column_config={
            "tipo": st.column_config.SelectboxColumn("tipo", options=list(sg.KINDS.values()), required=True),
            "strike": st.column_config.NumberColumn("strike (zero coupon: nozionale in punti)", format="%.2f"),
            "scadenza": st.column_config.SelectboxColumn(
                "scadenza", options=sorted({str(e) for e in exps} | set(st.session_state["sg_legs"]["scadenza"])),
                required=True),
            "quantità": st.column_config.NumberColumn("lotti", format="%g", step=1.0),
            "moltiplicatore": st.column_config.NumberColumn(f"valore del punto ({CCY})", format="%g")})
    legs = sg.legs_from_frame(legs_df)
    if not legs:
        fill_definition()
        st.info("Nessuna gamba con quantità diversa da zero.")
        return

    with st.expander("Costi di esecuzione (spread e tariffario del broker) e ipotesi di rivalutazione",
                     expanded=False):
        k1, k2, k3 = st.columns(3)
        hs_t = k1.number_input("Mezzo spread minimo (tick)", 0.0, 100.0, 1.0, 0.5, key="sg_hst",
                               help=f"Tick del prodotto: {prod.tick:g} punti = {prod.tick * prod.multiplier:g} {CCY} "
                                    "per lotto.")
        hs_v = k2.number_input("Mezzo spread in punti vol (× vega)", 0.0, 5.0, 0.10, 0.05, key="sg_hsv",
                               help="Per le opzioni lunghe e lontane dal denaro lo spread si misura meglio in vol.")
        k3.caption("Il mezzo spread è una stima: il costo vero si legge sul book al momento dell'ordine.")
        f1, f2, f3, f4 = st.columns(4)
        fee_o = f1.number_input(f"Opzioni: {CCY} per lotto", 0.0, 1000.0, 0.0, 0.25, key="sg_fee_o",
                                help="Commissione del broker più quella di borsa e clearing, per contratto.")
        fee_f = f2.number_input(f"Future: {CCY} per lotto", 0.0, 1000.0, 0.0, 0.25, key="sg_fee_f")
        fee_min = f3.number_input(f"Minimo per ordine ({CCY})", 0.0, 1000.0, 0.0, 0.5, key="sg_fee_min",
                                  help="Applicato a ogni gamba: commissione = max(minimo, lotti × tariffa).")
        fee_ex = f4.number_input(f"Esercizio ITM: {CCY} per lotto", 0.0, 1000.0, 0.0, 0.25, key="sg_fee_ex",
                                 help="Commissione sulle opzioni che scadono in the money (regolamento cash).")
        close_fee = st.checkbox("Commissione di chiusura se la posizione si chiude all'orizzonte", True,
                                key="sg_fee_close")
        r1, r2 = st.columns(2)
        regime = r1.radio("Regime di vol per le gambe ancora vive", list(sg.REGIMES), format_func=sg.REGIMES.get,
                          key="sg_reg")
        Ts_opt = [vs.T_of(expiry=l.expiry) for l in legs if l.kind in "CP"] or \
                 [vs.T_of(expiry=l.expiry) for l in legs]
        T1 = min(Ts_opt)
        max_d = max(int(T1 * 365) - 1, 0)
        hd = r2.slider("Orizzonte della curva tratteggiata (giorni da oggi)", 0, max(max_d, 1), 0, key="sg_h",
                       disabled=max_d < 1)
    fees = sg.Fees(fee_o, fee_f, fee_min, fee_ex, close_fee)
    try:
        priced = sg.price_legs(vs, legs, chain, prod.tick, hs_t, hs_v, multiplier=prod.multiplier, fees=fees)
        s = sg.summary(vs, priced, regime)
        hedge = sg.delta_hedge(vs, priced, prod.futures_multiplier, prod.index_futures_code,
                               max_months=prod.futures_max_months)
    except Exception as exc:  # gamba non valutabile (strike ≤ 0, scadenza fuori superficie…)
        fill_definition()
        st.error(f"Strategia non valutabile: {exc}")
        return
    modified = _legs_key(legs) != st.session_state.get("sg_base")
    fill_definition(sg.simple_explanation(tpl, vs, priced, s, CCY, modified=modified))

    def cash(x):
        return "illimitato" if np.isinf(x) else f"{x:,.{0 if abs(x) >= 100 else 2}f} {CCY}"

    m = st.columns(6)
    pe = s["premio netto eseguibile (cash)"]
    m[0].metric("Premio ai settlement", cash(s["premio netto mark (cash)"]),
                help="Positivo = da pagare, negativo = incassato.")
    m[1].metric("Premio eseguibile stimato", cash(pe),
                delta=f"{pe - s['premio netto mark (cash)']:+,.0f} {CCY}", delta_color="inverse")
    m[2].metric("Costo di esecuzione", cash(s["costo di esecuzione totale (cash)"]),
                help="Spread stimato + commissioni di apertura. Chiusura ed esercizio sono nel profilo.")
    m[3].metric("Profitto massimo", cash(s["profitto massimo (cash)"]))
    m[4].metric("Perdita massima", cash(abs(s["perdita massima (cash)"])))
    m[5].metric("P(profitto) risk-neutral", f"{s['P(profitto) risk-neutral']:.0%}")

    prof = sg.profiles(vs, priced, hd / 365.0, regime)
    lab = "oggi" if hd == 0 else f"tra {hd} giorni"
    st.plotly_chart(charts.payoff(prof, spot, s["breakeven"], CCY, lab), width="stretch")
    be = ", ".join(f"{b:,.0f} ({b / s['riferimento'] - 1:+.1%})" for b in s["breakeven"]) or "nessuno"
    st.caption(f"Linea piena: P&L alla prima scadenza delle opzioni ({T1 * 365:.0f} giorni), con le gambe più lunghe "
               f"rivalutate sulla superficie; tratteggio: P&L {lab}. Breakeven: {be}. Premio capitalizzato "
               "all'orizzonte; spread e commissioni (apertura, chiusura, esercizio) inclusi.")

    cols = ["descrizione", "fonte", "stato vol", "vol %", "settlement", "modello", "mezzo spread",
            "prezzo eseguibile", "premio eseguibile (pti)", "commissioni (cash)", "controvalore (cash)",
            "esposizione delta (cash)", "delta", "vega", "theta"]
    st.dataframe(priced[cols].rename(columns=lambda c: c.replace("(cash)", f"({CCY})")).style.format(
        {"vol %": "{:.2f}", "settlement": "{:,.2f}", "modello": "{:,.2f}", "mezzo spread": "{:,.2f}",
         "prezzo eseguibile": "{:,.2f}", "premio eseguibile (pti)": "{:,.2f}", f"commissioni ({CCY})": "{:,.2f}",
         f"controvalore ({CCY})": "{:,.0f}", f"esposizione delta ({CCY})": "{:,.0f}", "delta": "{:+.3f}",
         "vega": "{:+.2f}", "theta": "{:+.3f}"}, na_rep="–"), width="stretch", hide_index=True)

    sect("Controvalore e copertura delta",
         f"controvalore = lotti × {prod.multiplier:g} {CCY} × indice; copertura con il future sull'indice")
    g = st.columns(4)
    g[0].metric("Lotti negoziati", f"{s['lotti negoziati']:,.{0 if not s['lotti frazionari'] else 2}f}")
    g[1].metric("Controvalore lordo del sottostante", cash(s["controvalore lordo (cash)"]),
                help="Somma su opzioni e future di lotti × valore del punto × indice.")
    g[2].metric("Esposizione delta", cash(s["esposizione delta (cash)"]),
                help="Importo di indice con la stessa sensibilità della strategia (delta × controvalore).")
    g[3].metric("Delta per 1% di indice", cash(s["delta (cash per 1% indice)"]))
    h1, h2, h3, h4 = st.columns(4)
    fut = hedge["future"]
    n = hedge["future arrotondati"]
    h1.metric(f"Copertura: {fut} {pd.Timestamp(hedge['scadenza future']):%b-%y}",
              f"{'compra' if n > 0 else 'vendi' if n < 0 else 'nessun future'} {abs(n):g}" if n else "–",
              help=f"Esatti {hedge['future esatti']:+.2f}; valore del punto del future "
                   f"{hedge['moltiplicatore future']:g} {CCY}."
                   + (" Future teorico: il prodotto non ha un future sull'indice registrato." if not
                      prod.futures_multiplier else ""))
    h2.metric("Controvalore della copertura", cash(abs(hedge["controvalore copertura (cash)"])))
    h3.metric("Delta residuo per 1% di indice", cash(hedge["delta residuo (cash per 1% indice)"]))
    h4.metric("Ribilanciamento per +1% di indice", f"{hedge['ribilanciamento per +1% indice (future)']:+.2f} future",
              help="Dal gamma: quanti future aggiungere (+) o togliere (−) se l'indice sale dell'1%.")
    if hedge["da rinnovare"]:
        st.caption(f"Il future {fut} non arriva alla scadenza delle opzioni: la copertura va rinnovata (roll).")
    if n and st.button(f"➕ Aggiungi la copertura alla strategia ({'+' if n > 0 else ''}{n:g} {fut})",
                       key="sg_add_hedge"):
        add = sg.legs_frame([hedge["leg"]])
        _set_legs(pd.concat([legs_df, add], ignore_index=True), st.session_state["sg_sig"])
        st.rerun()

    sect("Scenari: indice × vol", f"P&L in {CCY} {lab}, spostamento parallelo della superficie")
    sc = sg.scenario_grid(vs, priced, hd / 365.0, regime)
    st.plotly_chart(charts.heatmap(sc, None, diverging=True, fmt=",.0f", unit=f" {CCY}"), width="stretch")
    g2 = st.columns(3)
    g2[0].metric("Vega (per punto di vol)", cash(s["vega (cash per 1 pto vol)"]))
    g2[1].metric("Theta (al giorno)", cash(s["theta (cash per giorno)"]))
    g2[2].metric("P&L atteso risk-neutral", cash(s["P&L atteso risk-neutral (cash)"]))
    risky = (np.isinf(s["perdita massima (cash)"]) or s["gambe da modello in ala estrapolata"] > 0
             or s["lotti frazionari"])
    explanation(sg.explain(s, priced, CCY, prod.source_label, regime, hedge), "monitor" if risky else "info")


def _legs_key(legs) -> list:
    """Firma delle gambe, per capire se la tabella è stata modificata rispetto al modello."""
    return [(l.kind, round(float(l.strike), 4), str(l.expiry), round(float(l.qty), 6),
             None if l.multiplier is None or pd.isna(l.multiplier) else float(l.multiplier)) for l in legs]


def _set_legs(df: pd.DataFrame, sig):
    """Gambe di partenza dell'editor: scadenze come stringhe ISO, nuova chiave per azzerare le modifiche."""
    df = df.copy()
    df["scadenza"] = df["scadenza"].astype(str)
    st.session_state["sg_sig"] = sig
    st.session_state["sg_legs"] = df
    st.session_state["sg_ver"] = st.session_state.get("sg_ver", 0) + 1


# =========================================================================== BIBLIOGRAFIA
def panel_bibliography():
    st.subheader("Bibliografia e fonti")
    st.caption("Per ogni misura calcolata e rappresentata nell'app: articoli di riferimento (link DOI, arXiv o "
               "SSRN) e documentazione ufficiale delle fonti dati (Eurex, Euronext, Borsa Italiana, STOXX, SIX, BCE, BNS, Cboe, BIS). "
               "I DOI sono stati verificati sul registro doi.org/Crossref.")
    keys = list(refs_mod.BY_MEASURE)
    cols = st.columns(2, gap="large")
    for n, kk in enumerate(keys):
        with cols[n % 2]:
            with st.container(border=True):
                sect(refs_mod.TITLES[kk])
                st.markdown(refs_mod.markdown(kk, code))


# =========================================================================== layout
if section == "Cruscotto":
    panel_dashboard()
elif section == "Investimento":
    panel_investment()
elif section == "Strategie":
    panel_strategy()
elif section == "Bibliografia":
    panel_bibliography()
else:
    if section == "Superficie":
        tabs = st.tabs(["Dati e forward", "Curve: tassi, forward, dividendi", "Smile", "Matrice / superficie 3D",
                        "Interroga", "Consistenza", "Confronto metodi", "Export e report"])
        fns = [panel_data, panel_curves, panel_smile, panel_surface, panel_query, panel_arbitrage, panel_methods,
               panel_export]
    elif section == "Analisi":
        tabs = st.tabs(["Densità e probabilità", "Var swap / indice vol", "Vol locale / forward",
                        "Realizzata vs implicita"])
        fns = [panel_density, panel_varswap, panel_localvol, panel_realized]
    elif section == "Mercato":
        tabs = st.tabs(["Qualità dati", "OI e volumi", "Sentiment e flussi OI", "Variazioni tra date"])
        fns = [panel_quality, panel_oi, panel_sentiment, panel_history]
    else:
        tabs = st.tabs(["Esposizioni", "Stress"])
        fns = [panel_exposures, panel_stress]
    for t, f in zip(tabs, fns):
        with t:
            f()

st.markdown(f'<div class="credits credits-foot">{credits_html()}</div>', unsafe_allow_html=True)
