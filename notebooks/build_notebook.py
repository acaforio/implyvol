"""Genera il notebook di un prodotto: notebooks/<NN>_<CODE>_vol_surface.ipynb.

Uso:
    python notebooks/build_notebook.py            # OEDV (01_OEDV_vol_surface.ipynb)
    python notebooks/build_notebook.py OESX       # un prodotto del registro (volsurf/products.py)
    python notebooks/build_notebook.py all        # tutti i prodotti del registro
NN è la posizione del prodotto nel registro. Il codice delle celle legge tutto da `prod` (registro) a runtime;
il testo delle celle Markdown è composto qui con i dati del prodotto (nome, valuta, moltiplicatore, future, fonti).
"""
import sys
from pathlib import Path

import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from volsurf import APP_NAME, credits_markdown  # noqa: E402
from volsurf import references as refs  # noqa: E402
from volsurf.data.rates import SOURCES as RATE_SOURCES  # noqa: E402
from volsurf.products import PRODUCTS, get_product  # noqa: E402

SPOT_LABEL = {"stoxx": "file STOXX", "eurex": "chiusura del sottostante pubblicata da Eurex", "csv": "import CSV"}
SECTION_REFS = {"## 1. Dati": "dati", "## 2. Forward": "forward", "### 2.1 Curve": "curve",
                "## 3. Volatilità implicite": "dati", "## 4. Qualità": "qualita", "## 5. Metodi": "smile",
                "## 6. Matrice": "superficie", "## 7. Consistenza": "arbitraggio", "## 8. Interrogazione": "interroga",
                "### 9.1": "densita", "### 9.2": "varswap", "### 9.3": "localvol", "### 9.4": "realizzata",
                "### 10.1": "oi", "### 10.2": "esposizioni", "### 10.3": "stress", "### 10.4": "sentiment",
                "## 11. Variazioni": "variazioni"}


def notebook_path(code: str) -> Path:
    n = list(PRODUCTS).index(code) + 1
    return Path(__file__).with_name(f"{n:02d}_{code}_vol_surface.ipynb")


def build(code: str) -> Path:
    prod = get_product(code)
    ccy = prod.currency
    rs = RATE_SOURCES.get(ccy)
    curve_txt = f"{rs.curve_label} e {rs.overnight_label}" if rs else f"nessuna curva esterna registrata per {ccy}"
    fut_txt = f"future sull'indice {prod.index_futures_code} (Eurex)" if prod.index_futures_code else "–"
    div_txt = (f"future sui dividendi {prod.div_futures_code} (Eurex, lordi)" if prod.div_futures_code else
               "– (indice total return: dividendi reinvestiti)" if prod.is_total_return else "–")
    spot_txt = SPOT_LABEL.get(prod.spot_source, prod.spot_source)
    C = []

    def md(s):
        C.append(nbf.v4.new_markdown_cell(s.strip()))

    def code_(s):
        C.append(nbf.v4.new_code_cell(s.strip()))

    md(f"# {APP_NAME} · Superficie di volatilità implicita – {prod.name} ({code})\n\n"
       f"_{credits_markdown()}_\n\n"
       f"Notebook passo-passo che usa `volsurf`, il package Python di {APP_NAME} (lo stesso dell'app Streamlit):\n\n"
       f"1. **Dati** ufficiali Eurex (prezzi di settlement giornalieri) e livello del sottostante ({spot_txt})\n"
       "2. **Forward, DF e dividendi impliciti** dalla parità put-call; **curve** di tassi, forward e dividend yield\n"
       f"   confrontate con {curve_txt}, future sull'indice e future sui dividendi (se esistono)\n"
       """3. **Volatilità implicite grezze** (Black-76) e filtri
4. **Qualità dei dati**
5. **Metodi** di costruzione dello smile, dal più semplice al più sofisticato
6. **Matrice/superficie** (moneyness × maturità), **confini** non quotati
7. **Consistenza finanziaria** (arbitraggio) e lettura automatica della superficie
8. **Interrogazione** per strike/moneyness e scadenza
9. **Analisi**: densità e probabilità, var swap, vol locale, realizzata vs implicita
10. **Mercato e rischio**: open interest, esposizioni, stress, sentiment e flussi dall'open interest
11. **Variazioni tra date** e PCA
12. **Export** per i pricer
13. **Bibliografia** (anche alla fine di ogni sezione, con link DOI/arXiv/SSRN e fonti ufficiali)

"""
       f"Convenzioni: k = ln(K/F(T)) log-moneyness forward, w = σ²T varianza totale, T in ACT/365F, prezzi in punti indice\n"
       f"(1 punto = {prod.multiplier:g} {ccy} per contratto). Esercizio {prod.exercise.lower()}"
       + (", indice **total return** (dividendi reinvestiti)." if prod.is_total_return else "."))
    code_(f'''
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import plotly.graph_objects as go
from IPython.display import display, Markdown
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)

from volsurf import pipeline, black, diagnostics as dg, history as hist, export
from volsurf.products import get_product
from volsurf.data.eurex import EurexClient
from volsurf.data import quality as dq
from volsurf.models import METHODS
from volsurf.surface import SurfaceSettings, VolSurface
from volsurf.arbitrage import check_surface
from volsurf.analytics import density, varswap, localvol, realized, positioning, exposures, stress
import sys; sys.path.insert(0, str(Path("..", "app").resolve())); sys.path.insert(0, str(Path("app").resolve()))
import charts
charts.set_theme("light")   # grafici su sfondo bianco (l'app usa il tema scuro)

CODE = "{code}"             # prodotto del registro volsurf/products.py
prod = get_product(CODE)
CCY, MULT = prod.currency, prod.multiplier

def show(c): display(Markdown(c.to_markdown()))
''')

    md(f"""
## 1. Dati

Fonte: API pubblica delle statistiche Eurex (`/api/v1/overallstatistics/{prod.stats_product_id}`), la stessa della scheda
*Statistics* della pagina prodotto. Per ogni scadenza restituisce, per call e put, strike, **prezzo di settlement**
(`dSettle`), open interest e volumi. Si usano i contractType {", ".join(prod.contract_types)} (le scadenze
settimanali/fine mese si attivano in `Product.contract_types`). Le risposte sono salvate in cache
(`data/cache/{code}/<data>/`). Spot: {spot_txt}.
""")
    code_("""
client = EurexClient(CODE)
dates = client.trading_dates()
BUSDATE = dates[0]
print("Date disponibili:", len(dates), "– ultima:", BUSDATE)
md_ = pipeline.load_market(CODE, BUSDATE, client=client)
chain = md_.snapshot.chain
print(f"Spot {prod.underlying_code}:", md_.spot)
chain.head(10)
""")
    code_("chain.groupby('expiry').agg(strike=('strike','nunique'), OI=('open_interest','sum'), volume=('volume','sum'))")

    md("""
## 2. Forward, fattori di sconto e dividendi impliciti

Parità put-call per opzioni europee: **C − P = DF·(F − K)**. La regressione di C−P sugli strike dà la pendenza −DF
e l'intercetta DF·F: forward e sconto **impliciti nei prezzi**, dividendi inclusi. Con lo spot:
PV(dividendi) = S − DF·F.
""")
    code_("""
e = md_.fwd["expiry"].iloc[min(6, len(md_.fwd) - 1)]
g = chain[chain.expiry == e].pivot_table(index="strike", columns="cp", values="settle")
r = md_.fwd.set_index("expiry").loc[e]
fig = go.Figure([go.Scatter(x=g.index, y=g.C - g.P, mode="markers", name="C − P (settlement)", marker=dict(size=8)),
                 go.Scatter(x=g.index, y=r.DF * (r.F - g.index), mode="lines", name=f"DF·(F−K): F={r.F:.1f}, DF={r.DF:.4f}")])
fig.update_layout(title=f"Parità put-call – {e}", xaxis_title="strike", yaxis_title="punti indice", height=380)
fig.show()
md_.fwd[["expiry","T","F","DF","rate","div_yield","div_pv","rmse","max_abs_resid","method"]]
""")

    md(f"""
### 2.1 Curve implicite (tassi, forward, dividend yield) e confronto con fonti esterne

Oltre ai valori per scadenza, la libreria produce le **curve** su tenor standard e le confronta con dati indipendenti:

| Grandezza | Dalle opzioni | Fonte esterna |
|---|---|---|
| Tasso zero | r = −ln DF / T (DF dalla parità) | {curve_txt} ({ccy}) |
| Forward | F dalla parità | {fut_txt} |
| Dividendi | PV = S − DF·F, q = r − ln(F/S)/T | {div_txt} |
| Spot | – | {spot_txt}; chiusura del sottostante pubblicata da Eurex |

Il forward delle opzioni e quello dei future devono coincidere. I dividendi impliciti sono invece **minori** di quelli
dei future, perché incorporano la ritenuta fiscale e il costo di repo. La scelta della curva di sconto per le vol
(`discount="pcp" | "curve" | "overnight"` in `load_market`) cambia la coerenza tra call e put. Le colonne della
libreria hanno nomi neutri ("curva esterna", "overnight", "future"); `curves.relabel` li sostituisce con i nomi
specifici del prodotto per la lettura.
""" + ("\n**Indice total return**: i dividendi sono reinvestiti, quindi il 'dividend yield' implicito misura il costo "
       "di repo/prestito e l'effetto delle ritenute, non i dividendi." if prod.is_total_return else ""))
    code_("""
from volsurf import curves
from volsurf.forwards import fit_forwards
ext = md_.external; L = curves.labeler(ext)
fwd_pcp = fit_forwards(chain, BUSDATE, prod.tick, md_.spot)
display(Markdown(curves.DEFINITION))
pil = curves.pillar_curves(md_.fwd, md_.spot, ext.rates); display(curves.relabel(pil, ext).round(5))
rt = curves.rates_table(fwd_pcp, ext.rates); ft = curves.forward_table(md_.fwd, ext.futures, md_.spot)
ycols = [c for c in ["tasso opzioni", "tasso curva esterna"] if c in rt]
rtp = curves.relabel(rt.assign(**{c: rt[c]*100 for c in ycols}), ext)
charts.lines(rtp, "T", [L(c) for c in ycols], title="Tasso zero: opzioni vs curva esterna (%)", xlab="anni").show()
display(curves.relabel(ft, ext).round(3))
""")
    code_("""
pdv = curves.period_dividends(md_.fwd, ext.div_futures, md_.spot, ext.rates, BUSDATE); display(pdv.round(3))
sch = curves.dividend_schedule(ext.div_futures, BUSDATE)
rp = curves.implied_repo(md_.fwd, md_.spot, ext.rates, sch, BUSDATE, ratio=0.73)   # quota netta indicativa (stimata su OEDV)
display(curves.relabel(rp, ext).round(4))
cons = {lab: curves.parity_consistency(pipeline.load_market(CODE, BUSDATE, client=client, discount=d,
                                                            refresh_spot=False).points, prod.tick)
        for d, lab in pipeline.discount_options(CCY).items()}
display(pd.DataFrame(cons).T)
spot_label = {"stoxx": "STOXX", "eurex": "Eurex", "csv": "CSV"}[prod.spot_source]
display(Markdown(curves.explain(rt, ft, pdv, rp, md_.spot, ext, "implicito (parità put-call)", cons, spot_label)))
""")

    md(f"""
## 3. Volatilità implicite grezze

Si inverte Black-76 su ogni settlement. Si usano solo le opzioni **OTM** rispetto al forward (puro valore temporale),
si scartano i prezzi entro 5 tick ({5 * prod.tick:g} punti) e i punti fuori dai limiti di non arbitraggio. Peso nel
fit = vega × fattore di liquidità (OI/volume).
""")
    code_("""
pts = md_.points
print(pts.reason.value_counts())
fig = go.Figure()
for n, (e, g) in enumerate(pts[pts.used].groupby("expiry")):
    fig.add_trace(go.Scatter(x=g.moneyness*100, y=g.iv*100, mode="lines+markers", name=str(e),
                             marker=dict(size=6), line=dict(width=1)))
fig.update_layout(title="Vol implicite OTM per scadenza", xaxis_title="K/F (%)", yaxis_title="vol (%)", height=450)
fig.show()
""")

    md("## 4. Qualità dei dati\n\n" + "Definizione: vedi sotto (generata dal modulo `data/quality.py`).")
    code_("""
display(Markdown(dq.DEFINITION))
display(md_.quality.by_expiry)
display(md_.quality.issues)
display(Markdown("**Spiegazione dell'output**\\n\\n" + dq.explain(md_.quality)))
""")

    md("""
## 5. Metodi di costruzione dello smile

| livello | metodo | idea | pro | contro |
|---|---|---|---|---|
| 1 | interpolazione lineare / PCHIP / spline cubica | unire i punti | esatto sui dati | nessuna garanzia di non-arbitraggio, ali arbitrarie |
| 2 | spline di smoothing, polinomio quadratico/cubico in k | lisciare | semplice, parametri leggibili (livello, skew, curvatura) | ali esplosive |
| 3 | SABR (Hagan, β=1) | modello stocastico per scadenza | parametri finanziari (ρ, ν) | densità negativa su ali/scadenze lunghe |
| 4a | SVI raw (Gatheral) vincolato | 5 parametri per scadenza, ali lineari | standard equity, aderente | calendar tra scadenze non garantito |
| 4b | SVI senza arbitraggio | SVI in sequenza con vincolo di calendar dove ci sono dati + inviluppo crescente in T | aderente come SVI, nessun arbitraggio statico | calibrazione più lenta (circa 5–15 s) |
| 5 | SSVI / eSSVI | parametrizzazione di superficie | senza arbitraggio statico per costruzione | meno aderente (3 parametri per scadenza) |
""")
    code_("""
rows, surf = [], {}
for m, spec in METHODS.items():
    s = pipeline.build(md_, SurfaceSettings(m))
    rep = check_surface(s)
    res = s.residuals()
    surf[m] = s
    rows.append({"metodo": spec.label, "RMSE vol (pti)": s.fit_info["rmse_vol"]*100,
                 "RMSE prezzo (pti)": np.sqrt((res.err_price**2).mean()),
                 "butterfly": rep.summary["butterfly_n"], "nel quotato": rep.summary["butterfly_inside_n"],
                 "calendar": rep.summary["calendar_n"], "calendar nel quotato": rep.summary["calendar_inside_n"]})
pd.DataFrame(rows)
""")
    code_("""
vs0 = surf["svi_af"]; i = min(6, len(vs0.expiries) - 1)
fig = charts.smile(vs0, [i])
for n, m in enumerate(["pchip", "poly2", "sabr", "svi", "essvi"]):
    k, v = surf[m].smile(i)
    fig.add_trace(go.Scatter(x=np.exp(k)*100, y=v*100, mode="lines", name=METHODS[m].label,
                             line=dict(width=1.5, dash="dot", color=charts.SERIES[(n+1) % 8])))
fig.update_layout(title=f"Confronto metodi – {vs0.expiries[i]}")
fig.show()
""")

    md("""
## 6. Matrice di volatilità e "confini" non quotati

Metodo scelto: **SVI senza arbitraggio** (aderente come SVI, nessuna violazione butterfly o calendar). Interpolazione
in tempo lineare in varianza totale a moneyness fissa. Fuori dall'area quotata:
- **ali**: `model` (estrapolazione naturale SVI, lineare in w), `linear` (pendenza del bordo limitata a 2, Lee), `flat` (vol piatta);
- **lato breve**: vol costante della prima scadenza; **lato lungo**: varianza forward costante (quella ATM
  dell'ultimo tratto, uguale per tutti gli strike) o vol costante.
""")
    code_("""
vs = pipeline.build(md_, SurfaceSettings("svi_af", wings="model"))
vol, stat, K, pil_grid = vs.grid()
display((vol*100).round(2))
(stat != "interpolato").mean().mean()
""")
    code_("""
# superficie 3D densa (moneyness 65–140%, maturità da 1M all'ultima scadenza, asse in √T) e settlement sovrapposti
Tg = np.geomspace(1/12, max(vs.Ts[-1], 2.0), 48); mg = np.arange(65, 140.01, 2.5)
zg = vs.vol_k(np.log(mg/100)[None, :], Tg[:, None]) * 100
u = vs.points[vs.points.used & vs.points.moneyness.between(0.65, 1.40)]
pts = pd.DataFrame({"x": u.moneyness*100, "y": u["T"], "z": u.iv*100, "label": u.expiry.astype(str)})
charts.surface3d_pro(mg, Tg, zg, pts, height=650, log_T=True).show()
""")
    code_("""
# effetto della politica sulle ali su una scadenza breve
i = 0; k = np.linspace(-0.8, 0.5, 200)
fig = go.Figure()
for n, w in enumerate(["model", "linear", "flat"]):
    s = pipeline.build(md_, SurfaceSettings("svi", wings=w))
    fig.add_trace(go.Scatter(x=np.exp(k)*100, y=s.vol_k(k, np.full_like(k, s.Ts[i]))*100, name=f"ali {w}",
                             line=dict(color=charts.SERIES[n], width=2)))
u = md_.points[(md_.points.expiry == s.expiries[i]) & md_.points.used]
fig.add_trace(go.Scatter(x=u.moneyness*100, y=u.iv*100, mode="markers", name="mercato", marker=dict(color="black", size=7)))
fig.update_layout(title=f"Politiche di estrapolazione – {s.expiries[i]}", xaxis_title="K/F (%)", yaxis_title="vol (%)")
fig.show()
""")

    md("## 7. Consistenza finanziaria e lettura della superficie")
    code_("""
rep = pipeline.check(vs)
show(dg.surface_summary(vs, rep, md_.quality))
for c in dg.arbitrage_cards(rep, vs): show(c)
show(dg.smoothing_card(vs))
""")
    code_("""
# la stessa analisi su un metodo semplice con ali piatte, per vedere le schede in caso di violazioni
vs_bad = pipeline.build(md_, SurfaceSettings("pchip", wings="flat"))
for c in dg.arbitrage_cards(pipeline.check(vs_bad), vs_bad)[:2]: show(c)
""")

    md("## 8. Interrogazione: strike (punti o % moneyness) e scadenza (data o tenor)")
    code_("""
K0 = round(md_.spot * 0.93 / 50) * 50          # uno strike sotto lo spot
q1 = vs.query(strike=K0, expiry=vs.expiries[min(6, len(vs.expiries) - 1)])
q2 = vs.query(moneyness=0.9, tenor="18M")
q3 = vs.query(moneyness=0.6, tenor="10Y")
pd.DataFrame([{k: v for k, v in q.items() if k not in ("greeks_call", "greeks_put", "market", "cash_per_contract")}
              for q in (q1, q2, q3)])
""")

    md("## 9. Analisi\n\n### 9.1 Densità risk-neutral e probabilità implicite")
    code_("""
display(Markdown(density.DEFINITION))
i = min(6, len(vs.expiries) - 1); T = vs.Ts[i]; F = float(vs.curve.forward(T))
d = density.rnd(vs, T); mom = density.moments(d, F); pr = density.prob_level(vs, T, 0.8*F)
charts.density(d, density.raw_density(vs.points, vs.expiries[i]), md_.spot, F).show()
display(Markdown(density.explain(mom, T, str(vs.expiries[i]), pr)))
""")
    md("### 9.2 Varianza model-free, variance swap e indice di volatilità")
    code_("""
display(Markdown(varswap.DEFINITION))
ts = varswap.term_structure(vs); idx = varswap.vol_index(vs); be = varswap.by_expiry(vs)
display(ts); display(be)
display(Markdown(varswap.explain(ts, idx, be, prod.underlying_code)))
""")
    md("### 9.3 Volatilità locale (Dupire) e volatilità forward")
    code_("""
display(Markdown(localvol.DEFINITION))
lv = localvol.local_vol_grid(vs); fv = localvol.forward_vol(vs)
charts.heatmap(lv["local"], "Vol locale (%)", mask=lv["undefined"]).show()
display(fv["atm"])
display(Markdown(localvol.explain(lv, fv)))
""")
    md("### 9.4 Volatilità realizzata vs implicita")
    code_("""
display(Markdown(realized.DEFINITION))
rv = realized.realized(md_.spot_series); cn = realized.cone(rv)
imp = {t: (float(vs.vol_k(0, hist.tenor_to_years(t))), np.sqrt(varswap.var_strike_surface(vs, hist.tenor_to_years(t))))
       for t in ["1M", "3M", "6M", "1Y"]}
vr = realized.vrp(cn, imp); display(cn); display(vr)
display(Markdown(realized.explain(cn, vr, None, len(md_.spot_series))))
""")

    md("## 10. Mercato e rischio\n\n### 10.1 Open interest e volumi")
    code_("""
display(Markdown(positioning.DEFINITION))
be = positioning.by_expiry(chain); mp = positioning.max_pain(chain)
be["nozionale OI (mln)"] = be["OI totale"] * MULT * md_.spot / 1e6
display(be.rename(columns=lambda c: c.replace("(mln)", f"(mln {CCY})"))); display(mp)
display(Markdown(positioning.explain(chain, be, mp, md_.spot, None, MULT, CCY)))
""")
    md("### 10.2 Esposizioni gamma/vega")
    code_("""
display(Markdown(exposures.DEFINITION))
ex = exposures.compute(chain, vs, BUSDATE, md_.spot, MULT)
conv = "dealer long call / short put"
ag = exposures.aggregate(ex, conv); pr = exposures.profile(ex, vs, md_.spot, conv, MULT)
display((ag["by_expiry"]/1e6).round(2))
display(Markdown(exposures.explain(ag, pr, conv, md_.spot, CCY)))
""")
    md("### 10.3 Scenari di stress")
    code_("""
display(Markdown(stress.DEFINITION))
for name in ["Correzione (−10%, vol +5)", "Crollo (−20%, vol +10, skew +3)"]:
    sc = stress.PRESETS[name]; r = stress.run(vs, sc, multiplier=MULT); a = check_surface(r["shocked"])
    display(Markdown(f"#### {name}")); display(r["dvol"].round(2)); display(r["dput_cash"].round(0))
    display(Markdown(stress.explain(sc, r, a.summary)))
""")

    md("""### 10.4 Sentiment e flussi dall'open interest

Indicatori calcolati su tutta la storia in cache: put/call ratio (contratti, valore, delta), quota di put OTM,
baricentro degli strike, put/call wall, delta netto dell'OI, skew e inclinazione grezzi; flussi tra due date
classificati con la vol implicita della serie e registro dei blocchi (con riconoscimento dei sintetici).
Servono almeno 3 date in cache (`client.history()` scarica i circa 2 mesi disponibili su Eurex).
""")
    code_("""
from volsurf.analytics import sentiment
from volsurf.data.spot import SpotStore
ds_ = sorted(client.cached_dates())
if len(ds_) >= 3:
    store_ = SpotStore.for_product(prod, client, offline=True); ser_ = store_.refresh()
    spots_ = {d: store_.on(d, ser_) for d in ds_}
    ts_s, en_s = sentiment.series({d: client.snapshot(d).chain for d in ds_}, spots_, prod.tick, MULT)
    mon_s = sentiment.monitor_table(ts_s); display(mon_s.round(3))
    charts.lines(ts_s.reset_index(), "data", ["PCR OI", "PCR valore", "PCR delta"], title="Put/call ratio", xlab=None).show()
    w_ = min(20, len(ds_) - 1)
    fl_s = sentiment.flows(en_s[ds_[-1 - w_]], en_s[ds_[-1]], spots_[ds_[-1 - w_]], spots_[ds_[-1]], MULT)
    fs_s = sentiment.flow_summary(fl_s); display(fs_s.round(1))
    display(sentiment.block_log(en_s, spots_, multiplier=MULT).tail(10).round(2))
    display(Markdown(sentiment.explain(ts_s, mon_s, fs_s, fl_s, w_, MULT, CCY)))
else:
    print(f"Solo {len(ds_)} date in cache: eseguire client.history() per scaricare lo storico disponibile.")
""")

    md("""
## 11. Variazioni tra date

Confronto a tenor e moneyness costanti (le scadenze quotate scorrono nel tempo). Per la serie storica si usa SSVI
(veloce); con più date in cache la PCA diventa più significativa.
""")
    code_("""
cached = client.cached_dates()
print(len(cached), "date in cache")
if len(cached) >= 2:
    dA = cached[min(5, len(cached)-1)]
    vsA = pipeline.build(pipeline.load_market(CODE, dA, client=client, refresh_spot=False), SurfaceSettings("svi_af"))
    res = hist.compare(vsA, vs)
    charts.heatmap(res["delta_grid"], f"Δ vol {dA} → {BUSDATE} (pti)", diverging=True, fmt=".2f", unit=" pti").show()
    display(res["indicators"].round(2)); display(res["stickiness"].round(3))
    display(Markdown(hist.explain_compare(res, dA, BUSDATE)))
""")
    code_("""
if len(cached) >= 5:
    surfs = {}
    for d in sorted(cached):
        try:
            surfs[d] = pipeline.build(pipeline.load_market(CODE, d, client=client, refresh_spot=False), SurfaceSettings("ssvi"))
        except Exception as exc:
            print(d, exc)
    ser = hist.series(surfs)
    piv = ser.pivot(index="date", columns="tenor", values="atm")
    piv = piv[[c for c in ["1M","3M","1Y","3Y","5Y"] if c in piv]]*100
    charts.lines(piv.reset_index(), "date", list(piv.columns), title="Vol ATM per tenor (%)", xlab=None).show()
    pc = hist.pca(surfs); display(pc["explained"])
    display(Markdown(hist.explain_pca(pc)))
""")

    md("## 12. Export per i pricer")
    code_("""
z = export.to_zip(vs, extra_tables={"curve_tenor": pil, "tassi_opzioni_vs_curva": rt,
                                    "forward_opzioni_vs_future": ft, "dividendi_periodo": pdv, "repo_implicito": rp})
out = Path("..", "data", "export") if Path.cwd().name == "notebooks" else Path("data", "export")
out.mkdir(parents=True, exist_ok=True)
f = out / f"{CODE}_{BUSDATE}_svi_af.zip"; f.write_bytes(z); print(f.resolve(), len(z), "byte")
""")

    # ---------------------------------------------------------------- bibliografia per sezione e finale
    out = []
    for cell in C:
        out.append(cell)
        if cell.cell_type == "markdown":
            for head, key in SECTION_REFS.items():
                if head in cell.source:
                    NL2 = chr(10) * 2
                    out.append(nbf.v4.new_markdown_cell(
                        f"<details><summary>📚 Bibliografia e link – {refs.TITLES[key]}</summary>" + NL2
                        + refs.markdown(key, code) + NL2 + "</details>"))
    out.append(nbf.v4.new_markdown_cell("## 13. Bibliografia completa" + chr(10) * 2 + refs.full_markdown(code)))
    nb = nbf.v4.new_notebook()
    nb["cells"] = out
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    p = notebook_path(code)
    nbf.write(nb, p)
    return p


if __name__ == "__main__":
    arg = (sys.argv[1] if len(sys.argv) > 1 else "OEDV").upper()
    for c in (list(PRODUCTS) if arg == "ALL" else [arg]):
        print("scritto", build(c))
