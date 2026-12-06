"""Volatilità implicita su opzioni quotate Eurex – app interattiva.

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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import charts  # noqa: E402
from volsurf import APP_NAME, AUTHOR, AUTHOR_NOTE, AUTHOR_URL, __version__, credits_html, stack  # noqa: E402
from volsurf import diagnostics as dg  # noqa: E402
from volsurf import curves, export, history as hist, pipeline, references as refs_mod  # noqa: E402
from volsurf.analytics import density, exposures, localvol, positioning, realized, sentiment, stress, varswap  # noqa: E402,E501
from volsurf.arbitrage import arbitrage_mask, check_surface  # noqa: E402
from volsurf.data import quality as dq  # noqa: E402
from volsurf.data.eurex import EurexClient  # noqa: E402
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
def get_client(code: str) -> EurexClient:
    return EurexClient(code)


@st.cache_data(ttl=3600, show_spinner="Lettura date disponibili da Eurex…")
def get_dates(code: str) -> list[date]:
    return get_client(code).trading_dates()


@st.cache_resource(show_spinner="Download/lettura settlement Eurex…")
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


# =========================================================================== sidebar
st.sidebar.title(f"📈 {APP_NAME}")
st.sidebar.caption("Volatilità implicita · opzioni quotate Eurex · settlement EOD")
code = st.sidebar.selectbox("Sottostante", list(PRODUCTS), format_func=lambda c: f"{c} – {PRODUCTS[c].name}")
prod = get_product(code)
client = get_client(code)
c1, c2 = st.sidebar.columns(2)
if c1.button("🔄 Aggiorna date"):
    get_dates.clear()
dates = get_dates(code)
if not dates:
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
SPOT_SRC = {"stoxx": "STOXX", "eurex": "Eurex", "csv": "CSV"}.get(prod.spot_source, prod.spot_source)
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
  <span class="badge">Eurex · settlement EOD</span>
  <span class="badge">{prod.multiplier:g} {CCY} per punto{" · indice total return" if prod.is_total_return else ""}</span>
  <span class="badge">Spot {f"{spot:,.2f}" if spot else "n.d."}</span>
  <span class="badge">Metodo: {vs.spec.label}</span>
  <span class="badge">RMSE fit {vs.fit_info['rmse_vol'] * 100:.2f} pti vol</span>
  <span class="badge">Sconto: {DISCOUNTS[md.discount]}</span>
  {arb_badge} {q_badge}
</div>
""", unsafe_allow_html=True)

SECTIONS = ["Cruscotto", "Superficie", "Analisi", "Mercato", "Rischio", "Bibliografia"]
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
            sect("Superficie di volatilità", f"moneyness {MNY} × maturità · trascina per ruotare, rotella per lo zoom")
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
    c1.plotly_chart(charts.lines(fw.assign(T=fw["T"]), "T", ["F"], ylab="forward", xlab="maturità (anni)"),
                    width="stretch")
    if fw["div_pv"].notna().any():
        c2.plotly_chart(charts.lines(fw, "T", ["div_pv"], ylab="PV dividendi (punti indice)", xlab="maturità (anni)"),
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
                                 xlab="maturità (anni)"), width="stretch")
    if L("spread opzioni − curva esterna (bp)") in rt:
        c2.plotly_chart(charts.bars(rt["T"].round(2).astype(str), rt[L("spread opzioni − curva esterna (bp)")],
                                    xlab="maturità (anni)", ylab="spread (bp)"), width="stretch")
    st.dataframe(rt.style.format(precision=4), width="stretch", hide_index=True)

    st.markdown("#### Forward: opzioni vs future sull'indice")
    fc = [c for c in ["F opzioni", L("F future")] if c in ft]
    st.plotly_chart(charts.lines(ft, "T", fc, ylab="punti indice", xlab="maturità (anni)", dash_cols=(L("F future"),)),
                    width="stretch")
    st.dataframe(ft.style.format(precision=3), width="stretch", hide_index=True)

    st.markdown("#### Dividendi: impliciti vs future sui dividendi" if not prod.is_total_return else
                "#### Carry implicito (indice total return: dividendi reinvestiti)")
    c1, c2 = st.columns(2)
    if "div. yield (DF opzioni)" in dt:
        yc = [c for c in ["div. yield (DF opzioni)", L("div. yield (curva esterna)")] if c in dt]
        c1.plotly_chart(charts.lines(dt.assign(**{c: dt[c] * 100 for c in yc}), "T", yc, ylab="dividend yield (%)",
                                     xlab="maturità (anni)"), width="stretch")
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
    st.subheader("Matrice di volatilità (moneyness × maturità)")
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
    cards = [dg.surface_summary(vs, rep, md.quality), dg.generic_card("Qualità dati", dq.DEFINITION, dq.explain(md.quality))]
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
    st.plotly_chart(charts.lines(ts, "T", ["vol var swap %", "vol ATM %"], ylab="vol (%)", xlab="maturità (anni)"),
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
    explanation(dq.explain(q), sev)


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
    explanation(positioning.explain(ch, be, mp, spot, doi, prod.multiplier, CCY))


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
        st.info("Servono almeno 3 date in cache: scaricarle da *Mercato → Variazioni tra date*.")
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
    c1, c2 = st.columns([1, 2])
    if c1.button(f"⬇️ Scarica tutte le date disponibili ({len(dates)})"):
        p = st.progress(0.0)
        client.history(progress=lambda i, n, d: p.progress(i / n, f"{d}"))
        p.empty()
        get_dates.clear()
        st.rerun()
    c2.caption(f"Date in cache: {len(cached)}. Lo storico in cache cresce a ogni utilizzo.")
    if len(cached) < 2:
        st.info("Servono almeno due date in cache: usare il pulsante di download.")
        return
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


# =========================================================================== BIBLIOGRAFIA
def panel_bibliography():
    st.subheader("Bibliografia e fonti")
    st.caption("Per ogni misura calcolata e rappresentata nell'app: articoli di riferimento (link DOI, arXiv o "
               "SSRN) e documentazione ufficiale delle fonti dati (Eurex, STOXX, SIX, BCE, BNS, Cboe, BIS). "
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
