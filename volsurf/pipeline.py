"""Pipeline completa: dati -> forward -> punti IV -> qualità -> superficie -> controlli."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from .arbitrage import ArbitrageReport, check_surface
from .data.clients import client_for
from .data.eurex import EurexClient, Snapshot
from .data.filefeed import FileClient
from .data.quality import QualityReport, check_import, save_report
from .data.rates import SOURCES as RATE_SOURCES
from .data.rates import load_rates
from .data.spot import SpotStore
from .curves import ExternalData
from .forwards import fit_forwards
from .products import Product, get_product
from .quotes import QuoteFilters, build_iv_points
from .surface import SurfaceSettings, VolSurface

# chiavi dello sconto usato per forward e vol implicite; 'ecb' ed 'estr' sono i vecchi nomi (solo EUR)
DISCOUNT_ALIASES = {"ecb": "curve", "estr": "overnight"}


def discount_options(currency: str) -> dict[str, str]:
    """Scelte di sconto disponibili per la valuta: chiave -> etichetta."""
    out = {"pcp": "Implicito (parità put-call)"}
    src = RATE_SOURCES.get(currency.upper())
    if src is not None:
        out["curve"] = src.curve_label
        out["overnight"] = f"{src.overnight_label} piatto"
    return out


@dataclass
class MarketData:
    snapshot: Snapshot
    spot: float | None
    spot_series: pd.Series
    fwd: pd.DataFrame
    points: pd.DataFrame
    quality: QualityReport
    external: ExternalData | None = None
    discount: str = "pcp"

    @property
    def product(self) -> Product:
        return self.snapshot.product


def prepare_prices(snap: Snapshot) -> pd.DataFrame:
    """Prezzi su cui si calcolano forward e vol implicite.

    Per le opzioni europee sono i settlement così come sono. Le opzioni americane (in generale quelle su singole
    azioni Eurex) vanno prima "de-americanizzate", cioè ricondotte a prezzi europei equivalenti (albero binomiale con
    dividendi discreti): non è ancora implementato e la pipeline si ferma con un messaggio esplicito."""
    if not snap.product.is_european:
        raise NotImplementedError(
            f"{snap.product.code}: opzioni con esercizio {snap.product.exercise}. Black-76 e la parità put-call non "
            "sono esatti: serve la de-americanizzazione dei prezzi (albero con dividendi discreti), non ancora "
            "implementata.")
    return snap.chain


def load_market(code: str = "OEDV", busdate: date | None = None, client: EurexClient | FileClient | None = None,
                filters: QuoteFilters | None = None, history: dict | None = None,
                spot_override: float | None = None, refresh_spot: bool = True,
                discount: str = "pcp") -> MarketData:
    """discount: 'pcp' (DF implicito nella parità put-call), 'curve' (curva esterna della valuta: BCE AAA per EUR,
    Confederazione per CHF), 'overnight' (tasso overnight piatto: €STR, SARON). Alias: 'ecb' = 'curve',
    'estr' = 'overnight'. Se la curva esterna non è disponibile si usa 'pcp'."""
    prod = get_product(code)
    client = client or client_for(prod)
    if client.product.code != prod.code:   # il client è legato a un prodotto: catena e spot devono coincidere
        raise ValueError(f"{type(client).__name__} per {client.product.code}, richiesto {prod.code}: usare "
                         f"client_for('{prod.code}')")
    snap = client.snapshot(busdate)
    chain = prepare_prices(snap)
    store = SpotStore.for_product(prod, client)
    series = store.refresh() if refresh_spot else store.load()
    ext = load_external(prod, client, snap.busdate)
    spot = spot_override or store.on(snap.busdate, series) or ext.eurex_spot
    discount = DISCOUNT_ALIASES.get(discount, discount)
    rc = ext.rates
    df_curve = None
    if discount == "curve" and rc is not None and rc.has_curve:
        df_curve = rc.df
    elif discount == "overnight" and rc is not None and rc.overnight is not None:
        r = rc.overnight
        df_curve = lambda T: float(np.exp(-r * T))
    elif discount != "pcp":
        discount = "pcp"  # curva esterna non disponibile
    fwd = fit_forwards(chain, snap.busdate, prod.tick, spot, df_curve)
    pts = build_iv_points(chain, fwd, snap.busdate, prod.tick, filters, spot)
    if history is None:
        # usa gli snapshot in cache dei giorni precedenti per i controlli sui prezzi stantii
        history = {}
        for d in client.cached_dates():
            if d < snap.busdate and len(history) < 3:
                try:
                    history[d] = client.snapshot(d)
                except Exception:
                    pass
    q = check_import(snap, fwd, pts, prod.tick, history)
    try:
        save_report(q, client)
    except OSError:
        pass
    return MarketData(snap, spot, series, fwd, pts, q, ext, discount)


def load_external(prod: Product, client: EurexClient | FileClient, busdate: date) -> ExternalData:
    """Future sull'indice, future sui dividendi (stessa borsa delle opzioni) e curva di sconto della valuta; ogni
    fonte è opzionale. Con i dati da file i future ci sono solo se importati."""
    ext = ExternalData(currency=prod.currency, index_futures_code=prod.index_futures_code,
                       div_futures_code=prod.div_futures_code, total_return=prod.is_total_return,
                       exchange=prod.source_label)
    if prod.index_futures_code and (prod.index_futures_id or prod.is_file_feed):
        try:
            ext.futures, ext.futures_header = client.futures_overview(prod.index_futures_id, prod.index_futures_code,
                                                                      busdate)
        except Exception:
            pass
    ext.eurex_spot = client.underlying_close(busdate)
    if prod.div_futures_code and (prod.div_futures_id or prod.is_file_feed):
        try:
            ext.div_futures, _ = client.futures_overview(prod.div_futures_id, prod.div_futures_code, busdate)
        except Exception:
            pass
    try:
        ext.rates = load_rates(prod.currency, busdate, client.cache_dir, offline=client.offline)
    except Exception:
        ext.rates = None
    return ext


def build(md: MarketData, settings: SurfaceSettings | None = None, multiplier: float | None = None) -> VolSurface:
    mult = multiplier if multiplier is not None else md.snapshot.product.multiplier
    return VolSurface(md.points, md.fwd, md.snapshot.busdate, settings or SurfaceSettings(), md.spot, mult,
                      md.snapshot.product.currency)


def check(vs: VolSurface, extra_tenors=True) -> ArbitrageReport:
    from .surface import DEFAULT_TENORS, tenor_to_years
    extra = [tenor_to_years(t) for t in DEFAULT_TENORS] if extra_tenors else None
    return check_surface(vs, extra_T=extra)
