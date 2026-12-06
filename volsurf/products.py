"""Registro dei sottostanti/prodotti supportati.

Per aggiungere un nuovo sottostante basta inserire un `Product` nel registro
(gli ID si leggono dalla pagina prodotto Eurex: l'attributo HTML `data-product`
contiene il productId, il JSON della pagina contiene `productGroupId`).

I campi descrivono anche ciò che cambia tra sottostanti diversi, così che il
resto della libreria non dipenda da un prodotto specifico:
- `currency`        valuta del contratto: sceglie la curva di sconto esterna (vedi data/rates.py)
                    e l'unità degli importi (premi, nozionali, esposizioni);
- `exercise`        "European" (Black-76 e parità put-call esatti) o "American" (azioni: richiede la
                    de-americanizzazione dei prezzi, non ancora implementata → la pipeline si ferma);
- `asset_class`     "index" o "equity";
- `index_type`      "price" (i dividendi abbassano il forward) o "total_return" (dividendi reinvestiti
                    nell'indice: il forward riflette quasi solo tasso e repo);
- `spot_source`     "stoxx" (file STOXX a 3 mesi), "eurex" (prezzo di chiusura del sottostante
                    nell'header dell'API Eurex), "csv" (solo import manuale);
- `contract_types`  contractType Eurex da scaricare: M mensili/trimestrali/annuali, W settimanali,
                    E fine mese, D giornaliere.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Product:
    code: str                     # codice Eurex (es. OEDV)
    name: str
    stats_product_id: int         # productId usato da /api/v1/overallstatistics
    product_group_id: int
    isin: str
    underlying_name: str
    underlying_code: str          # codice dell'indice (per STOXX: nome del file h_3m<codice>.txt)
    underlying_isin: str
    multiplier: float = 10.0      # unità di valuta per punto indice (o per unità di sottostante)
    tick: float = 0.1             # minimo scatto di prezzo (punti indice); per tick a scaglioni il più piccolo
    currency: str = "EUR"
    exercise: str = "European"
    settlement: str = "Cash"
    asset_class: str = "index"
    index_type: str = "price"
    spot_source: str = "stoxx"
    contract_types: tuple[str, ...] = ("M",)
    page_url: str = ""
    underlying_url: str = ""
    notes: dict = field(default_factory=dict)
    # prodotti Eurex collegati (productId dell'API statistiche): future sull'indice, future sui dividendi
    index_futures_id: int | None = None
    index_futures_code: str = ""
    div_futures_id: int | None = None
    div_futures_code: str = ""

    @property
    def is_total_return(self) -> bool:
        return self.index_type == "total_return"

    @property
    def is_european(self) -> bool:
        return self.exercise.lower() == "european"


_INDEX_OPTION_NOTES = {
    "last_trading_day": "3° venerdì del mese di scadenza",
    "daily_settlement": "Black-76 (Eurex), con dividendi attesi e tassi",
}

PRODUCTS: dict[str, Product] = {
    "OEDV": Product(
        code="OEDV",
        name="EURO STOXX® Select Dividend 30 Index Options",
        stats_product_id=47590,
        product_group_id=17244,
        isin="DE000A0ME676",
        underlying_name="EURO STOXX® Select Dividend 30",
        underlying_code="SD3E",
        underlying_isin="CH0020751589",
        multiplier=10.0,
        tick=0.1,
        page_url="https://www.eurex.com/ex-en/markets/idx/stx/select/"
                 "EURO-STOXX-Select-Dividend-30-Index-Options-253730",
        notes={**_INDEX_OPTION_NOTES, "final_settlement": "media dei valori indice 11:50-12:00 CET"},
        index_futures_id=41970, index_futures_code="FEDV",
        div_futures_id=69658, div_futures_code="FD3D",
    ),
    "OESX": Product(
        code="OESX",
        name="EURO STOXX 50® Index Options",
        stats_product_id=69660,
        product_group_id=13370,
        isin="DE0009652396",
        underlying_name="EURO STOXX 50®",
        underlying_code="SX5E",
        underlying_isin="EU0009658145",
        multiplier=10.0,
        tick=0.1,
        page_url="https://www.eurex.com/ex-en/markets/idx/stx/euro-stoxx-50-derivatives/products/"
                 "EURO-STOXX-50-Index-Options-46548",
        notes={**_INDEX_OPTION_NOTES, "final_settlement": "media dei valori indice 11:50-12:00 CET",
               "scadenze": "fino a 10 anni; esistono anche settimanali (W) e fine mese (E), escluse di default"},
        index_futures_id=34652, index_futures_code="FESX",
        div_futures_id=54036, div_futures_code="FEXD",
    ),
    "OSMI": Product(
        code="OSMI",
        name="SMI® Options",
        stats_product_id=69710,
        product_group_id=13400,
        isin="CH0008616382",
        underlying_name="SMI®",
        underlying_code="SMI",
        underlying_isin="CH0009980894",
        multiplier=10.0,
        tick=0.1,
        currency="CHF",
        spot_source="eurex",      # SMI non è sul sito STOXX: chiusura dall'header Eurex
        page_url="https://www.eurex.com/ex-en/markets/idx/country/six/SMI-Options-69710",
        notes={**_INDEX_OPTION_NOTES,
               "scadenze": "fino a 5 anni; esistono anche settimanali (W), escluse di default"},
        index_futures_id=34674, index_futures_code="FSMI",
        div_futures_id=69704, div_futures_code="FSMD",
    ),
    "ODAX": Product(
        code="ODAX",
        name="DAX® Options",
        stats_product_id=70044,
        product_group_id=13394,
        isin="DE0008469495",
        underlying_name="DAX®",
        underlying_code="DAX",
        underlying_isin="DE0008469008",
        multiplier=5.0,
        tick=0.1,                 # a scaglioni: 0.1 fino a 25 pti di premio, 0.5 fino a 250, 1.0 oltre
        index_type="total_return",
        page_url="https://www.eurex.com/ex-en/markets/idx/dax/DAX-Options-139884",
        notes={**_INDEX_OPTION_NOTES,
               "tick": "0.1 sotto 25 punti di premio, 0.5 tra 25 e 250, 1.0 oltre 250",
               "indice": "DAX è un indice total return (performance): i dividendi sono reinvestiti",
               "scadenze": "fino a 5 anni; esistono anche settimanali (W), escluse di default"},
        index_futures_id=34642, index_futures_code="FDAX",
        div_futures_id=None, div_futures_code="",   # i future DivDAX sono su un indice diverso
    ),
}


def get_product(code: str) -> Product:
    try:
        return PRODUCTS[code.upper()]
    except KeyError as exc:
        raise KeyError(f"Prodotto {code!r} non registrato. Disponibili: {list(PRODUCTS)}") from exc
