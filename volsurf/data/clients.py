"""Scelta del client dati di un prodotto: API Eurex o file importati (vedi Product.feed)."""
from __future__ import annotations

from ..products import Product, get_product
from .eurex import EurexClient
from .filefeed import FileClient


def client_for(product: Product | str, **kwargs) -> EurexClient | FileClient:
    """Client con l'interfaccia comune (trading_dates, cached_dates, snapshot, futures_overview, underlying_close,
    cached_underlying_closes, history) per il prodotto: EurexClient se feed="api", FileClient se feed="file"."""
    prod = get_product(product) if isinstance(product, str) else product
    return FileClient(prod, **kwargs) if prod.is_file_feed else EurexClient(prod, **kwargs)
