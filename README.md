# ImplyVol – implied volatility surfaces from Eurex listed options

**English** · [Italiano](README.it.md)

ImplyVol builds arbitrage-checked implied volatility surfaces from the official end-of-day settlement prices of
Eurex index options, and makes them ready for pricing structured products: a Streamlit app and Jupyter notebooks
on top of the Python package `volsurf`. Tested with Python 3.14 on Windows.

> The user interface, the notebooks and the code comments are in **Italian**.

Available underlyings (European-style Eurex index options, EOD settlement prices):

| code | index | currency | point value | related futures |
|---|---|---|---|---|
| OEDV | EURO STOXX® Select Dividend 30 | EUR | 10 | FEDV, FD3D (dividends) |
| OESX | EURO STOXX 50® | EUR | 10 | FESX, FEXD (dividends) |
| OSMI | SMI® | CHF | 10 | FSMI, FSMD (dividends) |
| ODAX | DAX® (total return) | EUR | 5 | FDAX |

The code is designed to be extended to other currencies and to single stocks (see *Adding an underlying*).

![ImplyVol dashboard: OESX implied volatility surface on 4 December 2026](docs/img/cruscotto.png)
*The dashboard on OESX (EURO STOXX 50), business date 4 December 2026: key indicators with the change from the
previous day, 3D surface calibrated with arbitrage-free SVI and market points, term structure and skew.*

## What it does
- **Forwards and discount factors** implied by put-call parity (weighted regression of C − P on the strike), compared
  with index futures, dividend futures and the official yield curve of the currency.
- **Implied volatility points** (Black-76) with liquidity, price and vega filters.
- **Surface models**, from the simplest to the most structured: linear / PCHIP / cubic / smoothing interpolation,
  polynomials, SABR, SVI, SSVI and eSSVI, calibrated on total variance with vega weights.
  The default, `svi_af`, is SVI calibrated expiry by expiry with a calendar constraint towards the previous expiry
  where data exist and an increasing envelope in maturity on the wings: free of static arbitrage, about 0.2 vol
  points from the settlements.
- **Extrapolation** of the unquoted boundaries (wings with Lee's bounds, short and long end), with every grid cell
  flagged as quoted, interpolated or extrapolated.
- **No-arbitrage checks**: butterfly (Durrleman), calendar, vertical spreads, Lee's wing bounds; on the model and on
  the raw quotes.
- **Query** the volatility by strike (points or % moneyness, K/F or K/S, the spot convention of market volatility matrices) and by
  expiry or tenor, with Black-76 prices and Greeks.
- **Analytics**: risk-neutral density, variance swaps and volatility index, Dupire local volatility, realized vs
  implied, open interest and positioning, dealer gamma exposure, stress scenarios, sentiment and OI flows, changes
  across dates and PCA.
- **Export** for pricers: ZIP with CSV grids, parameters, IV points, forward/discount curves, JSON and an HTML report.
- Every output comes with a **definition**, an **explanation of today's numbers** and a **bibliography** with
  verified links (`volsurf/references.py`).

## Quick start
```bash
git clone https://github.com/acaforio/implyvol.git && cd implyvol
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py   # interactive app (on Windows you can also double-click avvia_app.bat)
# notebooks: notebooks/NN_<CODE>_vol_surface.ipynb, one per product (see Notebooks below)
python -m pytest                               # tests (synthetic data, no network)
```

On first start `data/cache/` is empty: the app downloads the latest business date and, from the panel
*Mercato → Variazioni tra date*, the history available on Eurex (about two months). Dates already downloaded are
never requested again, so the local history grows over time.

## The app
Six sections, selected from the navigation bar at the top. Every panel comes with a **definition** (what it
measures, formula, assumptions), an **explanation of today's numbers** and a **bibliography** with links.
The interface is in Italian: the section names are given here with their translation.

| section | available analyses |
|---|---|
| **Cruscotto** (dashboard) | seven indicators (spot, ATM vol 1M / 1Y / 5Y, 1Y 90–110 skew, 1Y forward and dividend yield) with the change from the previous date; interactive 3D surface (implied vol or change from the previous date, market points, preset views, √T axis); term structure at 90 / 100 / 110%; skew by tenor; smile; matrix |
| **Superficie** (surface) | *data and forwards*: option chain, forwards and discount factors from put-call parity, comparison with futures · *curves*: implied rates, forwards, dividend yield and present value of dividends, compared with dividend futures and the official yield curve, implied repo, dividends by period · *smile* by expiry with market points · *matrix / 3D surface*: standard grid or 1M–10Y × 80–120% market matrix, cells flagged as quoted, interpolated or extrapolated · *query*: vol, Black-76 prices and Greeks by strike (points or % moneyness) and by date or tenor · *consistency*: butterfly, calendar, vertical spreads and Lee's wings, on the model and on raw prices · *method comparison*: error and arbitrage of every model · *export and report*: ZIP for pricers, HTML and Markdown reports |
| **Analisi** (analytics) | risk-neutral *density and probabilities* (Breeden–Litzenberger) · *variance swaps / volatility index* (Carr–Madan model-free replication, CBOE methodology) · *local / forward vol* (Dupire) · *realized vs implied*: volatility cone, volatility risk premium, spot-vol beta |
| **Mercato** (market) | *data quality*: completeness, stale prices, price constraints, parity outliers · *open interest and volumes* by strike and expiry, put/call ratios, max pain · *sentiment and OI flows*: put/call ratios on OI, value, delta and volume, OTM put share, put/call walls, traffic light with historical percentiles, flows between dates classified with the series' implied vol (Bollen–Whaley), call+put synthetics, block log · *changes across dates*: surface changes, sticky strike and sticky moneyness, time series, PCA, history download |
| **Rischio** (risk) | dealer gamma and vega *exposures* (two conventions) · *stress*: parallel, skew and term-structure shocks with the impact on prices |
| **Bibliografia** | all sources by measure, with DOIs verified on doi.org and Crossref (`references.verify()` re-checks the links) |

Sidebar: underlying and date, construction method, wing and long-end treatment, moneyness K/F (forward) or K/S
(spot), discounting (implied from parity, official curve or overnight rate), point filters, spot override and CSV
import.

## Notebooks
One notebook per product: `notebooks/NN_<CODE>_vol_surface.ipynb` (01 OEDV, 02 OESX, 03 OSMI, 04 ODAX), generated
by `notebooks/build_notebook.py`, to be opened in VS Code or Jupyter. They are stored **without outputs**: on the
first run they download the latest available date. They walk through the construction of the surface step by step,
with a definition, a comment on the numbers and a bibliography in every section:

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
13. Full bibliography

```bash
python notebooks/build_notebook.py all      # regenerate the four notebooks (or: ... OESX)
python -m nbconvert --to notebook --execute --inplace notebooks/02_OESX_vol_surface.ipynb
```

## Python usage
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

## Data sources (public, no API key)
- **Options and futures**: Eurex public statistics API (EOD settlement prices, open interest, volumes),
  `https://www.eurex.com/api/v1/overallstatistics/<productId>`. Monthly expiries only by default
  (`Product.contract_types`).
- **Spot**: STOXX three-month history files (`h_3m<index>.txt`: SD3E, SX5E, DAX); for the SMI the index close
  published by Eurex. Longer histories can be imported from CSV in the app.
- **Rates**: EUR from the ECB (AAA euro area yield curve, Svensson, and €STR); CHF from the Swiss National Bank
  (Confederation bond spot rates and SARON). The default discounting (`pcp`) uses the discount factor implied by
  put-call parity; the external curves are used for comparison and as alternative discounting.

## Code structure
| module | content |
|---|---|
| `volsurf/products.py` | registry of underlyings (currency, exercise style, index type, spot source, futures) |
| `volsurf/data/` | Eurex client with disk cache, spot (STOXX/Eurex/CSV), yield curves by currency, data quality |
| `volsurf/black.py` | Black-76 prices, Greeks, implied volatility |
| `volsurf/forwards.py` | forwards, discount factors and dividends implied by put-call parity |
| `volsurf/quotes.py` | OTM implied volatility points, filters, weights |
| `volsurf/models/` | interpolation, polynomials, SABR, SVI, arbitrage-free SVI, SSVI, eSSVI |
| `volsurf/surface.py` | queryable surface, extrapolation policies, grids |
| `volsurf/arbitrage.py` | butterfly, calendar, vertical, Lee – on the model and on raw data |
| `volsurf/curves.py` | implied rate, forward and dividend curves vs futures and official curves, implied repo |
| `volsurf/diagnostics.py` | descriptive cards (definition, result, interpretation, severity, action), HTML/MD reports |
| `volsurf/history.py` | changes across dates, sticky strike/moneyness, time series, PCA |
| `volsurf/analytics/` | density, variance swaps, local vol, realized vol, positioning, exposures, stress, sentiment |
| `volsurf/export.py` | ZIP package (CSV + JSON) for pricers |
| `app/` | Streamlit app and Plotly charts |
| `notebooks/build_notebook.py` | generates one notebook per product |

## Adding an underlying
1. On the Eurex product page, *Statistics* tab, the `data-product` JSON attribute contains the `productId`.
2. Add a `Product` at the end of `volsurf/products.py`: multiplier, tick, currency, exercise style, index type
   (price / total return), spot source, contract types, related futures.
3. New currency: add a yield curve loader to `volsurf/data/rates.py` (`SOURCES`); without it the implied
   (put-call parity) discounting is used.
4. Add the product references to `volsurf/references.py` (`PRODUCT_REFS`).
5. American options (single stocks): the pipeline stops with an explicit message until price de-americanization is
   implemented.

## Version and credits
**ImplyVol 1.0.0** · Python 3.14 · Streamlit · Plotly · Developed by
[Alessandro Caforio](https://www.linkedin.com/in/alessandrocaforio/) (with AI assistance).
The version is defined only in `volsurf/__init__.py` (`__version__`, semantic versioning).
To cite the project: [`CITATION.cff`](CITATION.cff).

## License
[Apache License 2.0](LICENSE). Redistributions and derivative works must keep the [`NOTICE`](NOTICE) file with the
credits.

## Disclaimer
- ImplyVol is an analysis and research tool. It is **not financial advice** nor an investment recommendation, and
  the results are provided without any warranty of accuracy. Surfaces and prices must be independently validated
  before any production use.
- This repository contains code only and **does not distribute market data**. Data are downloaded at run time from
  public sources (Eurex, STOXX, ECB, SNB), remain the property of their owners and are subject to their terms of
  use, which users must comply with.
- Index and product names are trademarks of their respective owners (see [`NOTICE`](NOTICE)). ImplyVol is not
  affiliated with or endorsed by any of these companies.
