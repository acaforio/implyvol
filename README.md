# ImplyVol – implied volatility surfaces from listed index options (Eurex, Euronext)

**English** · [Italiano](README.it.md)

ImplyVol builds **implied volatility surfaces** from the official end-of-day settlement prices of listed index
options, checks them for **static arbitrage** and makes them ready for **pricing structured products**. On top of the
surface it offers market analytics, an investment-oriented reading of the options market and a **strategy builder**
with payoffs, realistic costs and delta hedging.

It consists of a Python package (`volsurf`), a **Streamlit app** and one **Jupyter notebook** per underlying.
Python 3.11 or later; developed and tested with Python 3.14 on Windows.

> The user interface, the notebooks and the code comments are in **Italian**.

![ImplyVol dashboard: OESX implied volatility surface on 4 December 2026](docs/img/cruscotto.png)
*The dashboard on OESX (EURO STOXX 50), business date 4 December 2026: key indicators with the change from the
previous day, 3D surface calibrated with arbitrage-free SVI and market points, term structure and skew.*

## Highlights
- **Forwards and discount factors** implied by put-call parity, compared with index futures, dividend futures and
  the official yield curve of the currency.
- **Surface models** from the simplest to the most structured: interpolation (linear, PCHIP, cubic, smoothing),
  polynomials, SABR, SVI, SSVI, eSSVI. The default, `svi_af`, is SVI calibrated expiry by expiry without static
  arbitrage, about 0.2 vol points from the settlement prices.
- **Unquoted boundaries** (wings, short and long end) extrapolated consistently, with every grid cell flagged as
  quoted, interpolated or extrapolated.
- **No-arbitrage checks**: butterfly (Durrleman), calendar, vertical spreads, Lee's wing bounds.
- **Query** the volatility by strike (points or % moneyness, K/F or K/S) and by expiry or tenor, with Black-76
  prices and Greeks.
- **Analytics**: risk-neutral density, variance swaps, Dupire local volatility, realized vs implied, open interest,
  dealer exposures, stress scenarios, sentiment and OI flows, changes across dates.
- **Investment**: what the options market expects (expected move, asymmetry, event timing, cost of hedging) and how
  to use it for allocation, directional views and hedging.
- **Strategy builder**: multi-leg structures priced at settlement, with fees, notional, delta hedge with the index
  future, payoff, probability of profit and a plain-language explanation of every template.
- **Export** for pricers (CSV grids, parameters, curves, JSON, HTML report).
- Every output has a **definition**, an **explanation of today's numbers** and a **bibliography** with verified links.

## Underlyings
European-style Eurex index options, EOD settlement prices downloaded from the public Eurex statistics API:

| code | index | currency | point value | related futures |
|---|---|---|---|---|
| OEDV | EURO STOXX® Select Dividend 30 | EUR | 10 | FEDV, FD3D (dividends) |
| OESX | EURO STOXX 50® | EUR | 10 | FESX, FEXD (dividends) |
| OSMI | SMI® | CHF | 10 | FSMI, FSMD (dividends) |
| ODAX | DAX® (total return) | EUR | 5 | FDAX |
| OESB | EURO STOXX® Banks | EUR | 50 | FESB, FEBD (dividends) |
| OEST | EURO STOXX® Telecommunications | EUR | 50 | FEST, FETD (dividends) |
| OESF | EURO STOXX® Financial Services | EUR | 50 | FESF |
| OESH | EURO STOXX® Health Care | EUR | 50 | FESH |
| OESI | EURO STOXX® Insurance | EUR | 50 | FESI, FEID (dividends) |
| OESY | EURO STOXX® Technology | EUR | 50 | FESY |
| OESJ | EURO STOXX® Energy | EUR | 50 | FESJ |
| OESU | EURO STOXX® Utilities | EUR | 50 | FESU, FEUD (dividends) |

The sector options other than OESB trade very little (open interest close to zero): their settlement prices are
mostly Eurex's own model, so the surfaces reproduce that model rather than a traded market.

European-style Euronext index options, with **data imported from file**:

| code | index | currency | point value | related futures |
|---|---|---|---|---|
| PXA | CAC 40® (Euronext Paris) | EUR | 10 | FCE |
| MIBO | FTSE MIB (Euronext Derivatives Milan) | EUR | 2.5 | FIB, FDIV (dividends) |

Euronext has no public statistics API like Eurex, and its price pages are not meant to be queried by programs
(robots.txt and terms of use). The EOD settlement prices are therefore imported from a source you are entitled to
use (licensed EOD file, data provider, broker): from the app sidebar (*📥 Importa dati*) or in Python with
`client_for("PXA").import_chain("file.csv")`. Accepted files: CSV, TXT or Excel with expiry, call/put, strike and
settlement price, plus optional business date, open interest, volume and underlying close (Italian or English
column names; details in `volsurf/data/filefeed.py`). Imported dates are stored in `data/cache/` like the Eurex
ones, so the app and the notebooks work the same way.

## Quick start
```bash
git clone https://github.com/acaforio/implyvol.git && cd implyvol
pip install -r requirements.txt               # or: pip install -e ".[app,notebook,dev]"
python -m streamlit run app/streamlit_app.py   # the app (on Windows you can also double-click avvia_app.bat)
python -m pytest                               # tests (synthetic data, no network)
```

On first start `data/cache/` is empty and the app downloads the latest business date. History is downloaded from
*Mercato → Variazioni tra date*: by default the **last 5 trading sessions** (adjustable, minimum 3, which the
sentiment panel needs), or all the dates Eurex exposes (about two months). The same from the command line:

```bash
python -m volsurf.data.eurex OESX             # last 5 sessions (default)
python -m volsurf.data.eurex all --days 10    # last 10 sessions, every product
python -m volsurf.data.eurex ODAX --days all  # every available date
```

In Python: `client_for("OESX").history(days=5)` (or `days="all"`). The default is `DEFAULT_HISTORY_DAYS` in
`volsurf/data/eurex.py`, overridable per product with `Product.history_days`. Dates already downloaded are never
requested again, so the local history grows over time.

## The app
Eight sections, selected from the navigation bar at the top (names in Italian, translated here). Every panel has a
**definition** (what it measures, formula, assumptions), an **explanation of today's numbers** and a **bibliography**.

**Sidebar**: underlying and date; construction method; treatment of the wings and of the long end; moneyness K/F
(forward) or K/S (spot, the convention of market volatility matrices); discounting (implied from parity, official
curve or overnight rate); point filters; spot override; CSV import of the spot and, for Euronext, of the option data.

### Cruscotto (dashboard)
- Seven indicators (spot, ATM vol 1M / 1Y / 5Y, 1Y 90–110 skew, 1Y forward and dividend yield) with the change from
  the previous date.
- Interactive 3D surface: implied vol or change from the previous date, market points, preset views, √T axis.
- Term structure at 90 / 100 / 110%, skew by tenor, smile, volatility matrix.

### Investimento (investment)
A top-down path: *what the market expects, with which asymmetry, when and at what price*.
- **Regime**: term structure, skew, volatility risk premium and vol level with historical percentiles, read as a
  description of the state, not as a signal.
- **Expected move**: ±1σ band and ATM straddle breakeven by expiry, implied cone vs realized cone.
- **Asymmetry**: risk-neutral density vs the lognormal at the same ATM vol, implied probabilities of chosen levels,
  25Δ risk reversal and butterfly.
- **Timing**: forward variance between expiries, with event humps flagged.
- **Price**: volatility risk premium and cost of hedging.
- **Applications** with user inputs: asset allocation, directional view, hedging (put, put spread, collar by tenor).
- A **reading guide** always visible on the side, with the caveats (risk-neutral is not real-world probability, the
  cone measures size not direction, short history).

### Strategie (strategy builder)
- Multi-leg structures (calls, puts, futures, zero coupons) on the listed expiries, from **14 templates** (spreads,
  collar, risk reversal, straddle/strangle, butterfly, iron condor, calendar, 1×2 ratio, reverse convertible,
  capital protected) or edited leg by leg, in whole lots.
- A **plain-language explanation** of the chosen template with today's numbers: the idea in one sentence, step by step
  with the price of each leg, what you get at expiry for several index levels, coupon or participation for the
  zero-coupon structures, when to use it, what to watch out for.
- Each leg priced at the **settlement** of the listed series, or on the surface when the strike is not listed
  (flagged). **Contract terms**: point value per lot, tick, exercise, last trading day, final settlement price.
- **Estimated executable cost**: half spread in ticks or vol points × vega, and the broker's fee schedule (per lot on
  options and futures, minimum per order, closing and exercise fees). These are estimates: settlement prices are not
  executable quotes.
- **Notional** of the underlying traded, delta-weighted exposure and **delta hedge** with the index future (lots,
  residual delta, rebalancing per 1% move, one click to add it to the strategy).
- P&L at the first expiry and at a chosen horizon (later legs revalued on the surface, sticky moneyness or sticky
  strike), breakevens, maximum profit and loss, **risk-neutral probability of profit**, Greeks in currency, spot × vol
  scenario grid.

### Superficie (surface)
- *Data and forwards*: option chain, forwards and discount factors from put-call parity, comparison with futures.
- *Curves*: implied rates, forwards, dividend yield and present value of dividends, compared with dividend futures and
  the official yield curve; implied repo; dividends by period.
- *Smile* by expiry with market points; *matrix / 3D surface* on a standard grid or on a 1M–10Y × 80–120% market
  matrix, cells flagged as quoted, interpolated or extrapolated.
- *Query*: vol, Black-76 prices and Greeks by strike and by date or tenor.
- *Consistency*: butterfly, calendar, vertical spreads and Lee's wings, on the model and on raw prices.
- *Method comparison*: fit error and arbitrage of every model.
- *Export and report*: ZIP for pricers, HTML and Markdown reports.

### Analisi (analytics)
- Risk-neutral *density and probabilities* (Breeden–Litzenberger).
- *Variance swaps and volatility index* (Carr–Madan model-free replication, CBOE methodology).
- *Local and forward vol* (Dupire).
- *Realized vs implied*: volatility cone, volatility risk premium, spot-vol beta.

### Mercato (market)
- *Data quality*: completeness, stale prices, price constraints, parity outliers.
- *Open interest and volumes* by strike and expiry, put/call ratios, max pain.
- *Sentiment and OI flows*: put/call ratios on OI, value, delta and volume, OTM put share, put/call walls, traffic
  light with historical percentiles, flows between dates classified with the series' implied vol (Bollen–Whaley),
  call+put synthetics, block log.
- *Changes across dates*: surface changes, sticky strike and sticky moneyness, time series, PCA, history download.

### Rischio (risk)
- Dealer gamma and vega *exposures* (two conventions).
- *Stress*: parallel, skew and term-structure shocks with the impact on prices.

### Bibliografia
All sources by measure, with DOIs verified on doi.org and Crossref (`references.verify()` re-checks the links).

## Notebooks
One notebook per product, `notebooks/NN_<CODE>_vol_surface.ipynb`: 01 OEDV, 02 OESX, 03 OSMI, 04 ODAX, 05–12 sector
options OESB … OESU, 13 PXA and 14 MIBO (these two run once data have been imported). Open them in VS Code or
Jupyter. They are stored **without outputs** and download the latest available date on the first run. They walk
through the surface step by step, with a definition, a comment on the numbers and a bibliography in every section:

1. Data: option chain and spot
2. Forwards, discount factors and implied dividends; implied curves compared with futures and the official curve
3. Raw implied volatilities
4. Data quality
5. Smile construction methods, from the simplest to the most structured, and their comparison
6. Volatility matrix and unquoted boundaries (extrapolation)
7. Financial consistency (no arbitrage) and reading of the surface
8. Query by strike and expiry
9. Analytics: risk-neutral density, variance swaps and volatility index, local and forward vol, realized vs implied
10. Market and risk: open interest and volumes, gamma/vega exposures, stress, sentiment and OI flows
11. Changes across dates
12. Export for pricers (ZIP in `data/export/`)
13. Investment: regime, expected move, asymmetry, timing, price and applications
14. Strategy builder: plain-language explanation, contract terms, costs and fees, notional, delta hedge, payoff,
    probability of profit, scenarios
15. Full bibliography

The notebooks are generated by `notebooks/build_notebook.py` (do not edit the `.ipynb` files by hand):

```bash
python notebooks/build_notebook.py all      # regenerate all notebooks (or: ... OESX)
python -m nbconvert --to notebook --execute --inplace notebooks/02_OESX_vol_surface.ipynb
```

## Use as a Python library
The `volsurf` package can be installed and used on its own, without the app or the notebooks:

```bash
pip install -e .                       # package only (numpy, scipy, pandas, requests, plotly, …)
pip install -e ".[app]"                # + Streamlit, to run the app
pip install -e ".[notebook]"           # + nbformat/nbconvert/ipykernel, to build and execute the notebooks
pip install -e ".[app,notebook,dev]"   # everything, tests included
```

With an editable install (`-e`) the cache stays in the repository's `data/cache/`; a regular install uses
`~/.implyvol/cache`. The environment variable `VOLSURF_CACHE` moves it anywhere.

### Light interface: `volsurf.lite`
For study and scripting, `volsurf.lite` wraps the same modules used by the app (same numbers) behind simple functions
that return only **DataFrames, numbers or Plotly figures**: no definitions, explanations, bibliography or HTML.
Vols are in **%**, maturities in years, moneyness as a fraction (0.9 = 90%) on a forward (K/F) or spot (K/S) basis;
a maturity can be a tenor (`"1Y"`), a date or a number of years.

```python
from volsurf import lite as vl

md = vl.load("OESX")                     # latest business date (network on first use, then cache)
vs = vl.surface(md)                      # arbitrage-free SVI (default); vl.methods() lists the others
vl.matrix(vs)                            # vol % by maturity × moneyness;  vl.matrix(vs, base="spot") for K/S
vl.vol(vs, moneyness=0.9, tenor="1Y")    # a single vol, in %
vl.quote(vs, strike=5500, tenor="2Y")    # Black-76 call/put prices and Greeks
vl.forwards(md)                          # forward, DF, rate, dividend yield by expiry
vl.arbitrage(vs)                         # violation counts + fit RMSE
vl.plot_surface(vs).show()               # 3D surface with the market points

legs = vl.strategy_legs(vs, "Put spread", when="6M", qty=10)   # a strategy from a template
pr = vl.strategy(vs, legs, chain=md.snapshot.chain)            # legs priced at settlement, costs, Greeks
vl.strategy_summary(vs, pr)                                    # premium, max profit/loss, breakevens, P(profit)
```

No network needed on a synthetic chain (Black-76 prices with a known smile), useful to study the methods:

```python
ch = vl.synthetic_chain(atm=0.20, skew=-0.12)
vs = vl.surface_from_chain(ch, spot=2500)       # any chain: columns expiry, cp, strike, settle
vl.compare_methods(vs, ["svi_af", "essvi", "pchip"])
```

| group | functions |
|---|---|
| data and surface | `products`, `methods`, `dates`, `load`, `surface`, `synthetic_chain`, `surface_from_chain`, `chain`, `forwards`, `iv_points` |
| reading the surface | `vol`, `quote`, `matrix`, `status_matrix`, `smile`, `term_structure`, `skew`, `params`, `residuals` |
| checks | `arbitrage`, `compare_methods` |
| analytics | `density`, `probabilities`, `var_swap`, `vol_index`, `local_vol`, `forward_variance`, `rr_bf`, `expected_move`, `hedge_costs`, `realized_cone` |
| strategies | `contract_terms`, `strategy_templates`, `strategy_legs`, `strategy_fees`, `strategy`, `strategy_summary`, `strategy_hedge`, `payoff`, `strategy_scenarios` |
| charts (Plotly) | `theme`, `plot_surface`, `plot_smile`, `plot_matrix`, `plot_term_structure`, `plot_skew`, `plot_density`, `plot_forward_variance`, `plot_payoff` |

### Full modules
The underlying modules give access to everything else (curves against futures and official curves, diagnostics
with explanations, history, export):

```python
from datetime import date
from volsurf import pipeline, curves
from volsurf.surface import SurfaceSettings

md = pipeline.load_market("OESX", date(2026, 12, 4), discount="pcp")   # "pcp" | "curve" | "overnight"
vs = pipeline.build(md, SurfaceSettings(method="svi_af"))
vs.query(strike=5500, expiry=date(2027, 12, 17))         # vol, Black-76 prices, Greeks, status of the point
vs.query(moneyness=0.9, tenor="2Y")
md.fwd                                                    # forward, DF, rate, dividend yield by expiry
curves.pillar_curves(md.fwd, md.spot, md.external.rates)  # curves on standard tenors (+ currency yield curve)
```

## Data sources
- **Eurex options and futures**: public statistics API, no key (EOD settlement prices, open interest, volumes),
  `https://www.eurex.com/api/v1/overallstatistics/<productId>`. About two months of dates are available; every
  response is cached in `data/cache/`. Monthly expiries only by default (`Product.contract_types`).
- **Euronext options (PXA, MIBO)**: EOD settlement prices imported from file by the user (no download, see
  *Underlyings*). The related futures (FCE, FIB, FDIV) are imported the same way.
- **Spot**: STOXX three-month history files (`h_3m<index>.txt`) for the EURO STOXX indices and the DAX; for the SMI
  the index close published by Eurex; for PXA and MIBO the close imported with the chain. Longer histories can be
  imported from CSV in the app.
- **Rates**: EUR from the ECB (AAA euro area yield curve, Svensson, and €STR); CHF from the Swiss National Bank
  (Confederation bond spot rates and SARON). The default discounting (`pcp`) uses the discount factor implied by
  put-call parity; the external curves are used for comparison and as alternative discounting.

## Code structure
| module | content |
|---|---|
| `volsurf/products.py` | registry of underlyings (currency, exercise, index type, spot source, futures, contract terms) |
| `volsurf/data/` | Eurex client with disk cache, file import (`FileClient`, `client_for`), spot, yield curves by currency, data quality |
| `volsurf/black.py` | Black-76 prices, Greeks, implied volatility |
| `volsurf/forwards.py` | forwards, discount factors and dividends implied by put-call parity |
| `volsurf/quotes.py` | OTM implied volatility points, filters, weights |
| `volsurf/models/` | interpolation, polynomials, SABR, SVI, arbitrage-free SVI (`svi_af`, default), SSVI, eSSVI |
| `volsurf/surface.py` | queryable surface, extrapolation policies, grids |
| `volsurf/arbitrage.py` | butterfly, calendar, vertical, Lee – on the model and on raw data |
| `volsurf/curves.py` | implied rate, forward and dividend curves vs futures and official curves, implied repo |
| `volsurf/diagnostics.py` | descriptive cards (definition, result, interpretation, severity, action), HTML/MD reports |
| `volsurf/history.py` | changes across dates, sticky strike/moneyness, time series, PCA |
| `volsurf/analytics/` | density, variance swaps, local vol, realized vol, positioning, exposures, stress, sentiment, investment |
| `volsurf/strategy.py` | strategy builder: leg pricing, fee schedule, notional, delta hedge, P&L, scenarios, explanations |
| `volsurf/export.py` | ZIP package (CSV + JSON) for pricers |
| `volsurf/plots.py` | Plotly charts (dark theme for the app, light for the notebooks) |
| `volsurf/lite.py` | light interface: DataFrames, numbers and figures only |
| `volsurf/references.py` | bibliography by measure, with verified links |
| `app/` | Streamlit app |
| `notebooks/build_notebook.py` | generates one notebook per product |

## Adding an underlying
1. On the Eurex product page, *Statistics* tab, the `data-product` JSON attribute contains the `productId` (also for
   the index and dividend futures).
2. Add a `Product` at the end of `volsurf/products.py`: multiplier, tick, currency, exercise style, index type
   (price / total return), spot source, contract types, related futures, and the contract terms used by the strategy
   builder (last trading day, final settlement, hedge future size).
3. New currency: add a yield curve loader to `volsurf/data/rates.py` (`SOURCES`); without it the implied
   (put-call parity) discounting is used.
4. Add the product references to `volsurf/references.py` (`PRODUCT_REFS`).
5. No public API (e.g. Euronext): set `exchange` and `feed="file"` in the `Product`; data are imported with
   `FileClient` (`volsurf/data/filefeed.py`), and `client_for(product)` picks the right client everywhere.
6. American options (single stocks): the pipeline stops with an explicit message until price de-americanization is
   implemented.

## Version and credits
**ImplyVol 1.1.0** · Python · Streamlit · Plotly · Developed by
[Alessandro Caforio](https://www.linkedin.com/in/alessandrocaforio/) (with AI assistance).
The version is defined only in `volsurf/__init__.py` (`__version__`, semantic versioning).
To cite the project: [`CITATION.cff`](CITATION.cff).

## License
[Apache License 2.0](LICENSE). Redistributions and derivative works must keep the [`NOTICE`](NOTICE) file with the
credits.

## Disclaimer
- ImplyVol is an analysis and research tool. It is **not financial advice** nor an investment recommendation, and
  the results are provided without any warranty of accuracy. Surfaces, prices and strategy costs must be
  independently validated before any production or trading use.
- Probabilities shown by the app are **risk-neutral** (implied by option prices), not real-world forecasts; the
  strategy costs are estimates, not executable quotes.
- This repository contains code only and **does not distribute market data**. Data are downloaded at run time from
  public sources (Eurex, STOXX, ECB, SNB) or imported by the user from sources they are entitled to use; they
  remain the property of their owners and are subject to their terms of use, which users must comply with.
- Index and product names are trademarks of their respective owners (see [`NOTICE`](NOTICE)). ImplyVol is not
  affiliated with or endorsed by any of these companies.
