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
                    E fine mese, D giornaliere;
- `history_days`    sedute di storico da scaricare di default (None → DEFAULT_HISTORY_DAYS in data/eurex.py,
                    minimo 3);
- `exchange`        borsa di quotazione ("eurex", "euronext"): nomi nella UI e nei testi (`source_label`);
- `feed`            come arrivano i dati: "api" (API statistiche Eurex, `EurexClient`) o "file" (settlement
                    importati dall'utente, `FileClient` in data/filefeed.py). Il client giusto lo sceglie
                    `data.clients.client_for(product)`.
Con `spot_source="exchange"` lo spot è la chiusura del sottostante importata con la catena (o caricata da CSV).
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _it(x: float, dec: int = 0) -> str:
    """Numero in formato italiano (punto per le migliaia, virgola per i decimali)."""
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _g(x: float) -> str:
    return f"{x:g}".replace(".", ",")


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
    history_days: int | None = None  # sedute di storico da scaricare; None → data.eurex.DEFAULT_HISTORY_DAYS
    page_url: str = ""
    underlying_url: str = ""
    notes: dict = field(default_factory=dict)
    # prodotti Eurex collegati (productId dell'API statistiche): future sull'indice, future sui dividendi
    index_futures_id: int | None = None
    index_futures_code: str = ""
    div_futures_id: int | None = None
    div_futures_code: str = ""
    exchange: str = "eurex"
    feed: str = "api"
    # condizioni del contratto (verificate il 07/12/2026 sulle pagine ufficiali di Eurex, Euronext e Borsa Italiana)
    last_trading: str = ""        # ultimo giorno e ora di negoziazione
    final_settlement: str = ""    # come si determina il prezzo di regolamento finale
    max_term: str = ""            # scadenze quotate
    futures_multiplier: float | None = None   # valuta per punto del future sull'indice (copertura delta)
    futures_tick: float | None = None
    futures_months: str = ""      # scadenze del future sull'indice
    futures_max_months: int = 9   # durata massima delle scadenze trimestrali del future (per la copertura delta)

    @property
    def source_label(self) -> str:
        """Nome della borsa per la UI e i testi (es. "Eurex", "Euronext")."""
        return {"eurex": "Eurex", "euronext": "Euronext"}.get(self.exchange, self.exchange.title())

    @property
    def is_file_feed(self) -> bool:
        return self.feed == "file"

    @property
    def is_total_return(self) -> bool:
        return self.index_type == "total_return"

    @property
    def is_european(self) -> bool:
        return self.exercise.lower() == "european"

    def terms(self, spot: float | None = None) -> list[tuple[str, str]]:
        """Condizioni del contratto in forma (voce, valore), per la UI e i report. Con lo spot aggiunge il
        controvalore del sottostante di un contratto."""
        ccy, m = self.currency, self.multiplier
        tick = self.notes.get("tick") or f"{_g(self.tick)} punti = {_g(self.tick * m)} {ccy} per contratto"
        rows = [
            ("contratto", f"{self.name} ({self.code}), {self.source_label}"),
            ("sottostante", self.underlying_name + (" – indice total return (dividendi reinvestiti)"
                                                    if self.is_total_return else "")),
            ("valore del punto (lotto)", f"{_g(m)} {ccy} per punto indice; un lotto = un contratto"),
            ("tick", tick),
            ("esercizio", "europeo (solo a scadenza)" if self.is_european else self.exercise),
            ("regolamento", "in contanti (cash settlement), il giorno di borsa successivo alla scadenza"
             if self.settlement.lower() == "cash" else self.settlement),
            ("ultimo giorno di negoziazione", self.last_trading or self.notes.get("last_trading_day", "–")),
            ("prezzo di regolamento finale", self.final_settlement or self.notes.get("final_settlement", "–")),
            ("scadenze", self.max_term or self.notes.get("scadenze", "–")),
        ]
        if spot:
            rows.append(("controvalore di un contratto", f"{_it(spot * m)} {ccy} (indice {_it(spot, 2)} × {_g(m)} {ccy})"))
        if self.index_futures_code and self.futures_multiplier:
            rows.append(("future per la copertura delta",
                         f"{self.index_futures_code}: {_g(self.futures_multiplier)} {ccy} per punto"
                         + (f", tick {_g(self.futures_tick)} punti" if self.futures_tick else "")
                         + (f"; {self.futures_months}" if self.futures_months else "")
                         + (f". Un future vale come {_g(self.futures_multiplier / m)} contratti di opzione per "
                            "punto indice" if self.futures_multiplier != m else "")))
        return rows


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
        last_trading="3° venerdì del mese di scadenza (o il giorno di borsa precedente), fine negoziazione alle 12:00 CET",
        final_settlement="media dei valori dell'indice calcolati tra le 11:50 e le 12:00 CET del giorno di scadenza",
        max_term="fino a 6 anni e 11 mesi",
        futures_multiplier=10.0, futures_tick=0.5, futures_months="3 scadenze trimestrali (mar/giu/set/dic)",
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
        last_trading="3° venerdì del mese di scadenza (o il giorno di borsa precedente), fine negoziazione alle 12:00 CET",
        final_settlement="media dei valori dell'indice calcolati tra le 11:50 e le 12:00 CET del giorno di scadenza",
        max_term="fino a 10 anni; esistono anche settimanali (W) e fine mese (E), escluse di default",
        futures_multiplier=10.0, futures_tick=1.0, futures_max_months=36,
        futures_months="fino a 36 mesi, trimestrali (mar/giu/set/dic)",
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
        last_trading="il giorno di borsa che precede il giorno di regolamento finale (3° venerdì del mese di "
                     "scadenza)",
        final_settlement="valore dell'SMI sui prezzi di apertura dei titoli componenti su SIX Swiss Exchange nel "
                         "giorno di regolamento finale",
        max_term="fino a 5 anni; esistono anche settimanali (W), escluse di default",
        futures_multiplier=10.0, futures_tick=1.0, futures_max_months=36,
        futures_months="fino a 36 mesi, trimestrali (mar/giu/set/dic)",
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
        last_trading="3° venerdì del mese di scadenza (o il giorno di borsa precedente), fino all'asta intraday "
                     "Xetra delle 13:00 CET",
        final_settlement="valore del DAX sui prezzi dell'asta intraday Xetra (inizio alle 13:00 CET) dei titoli "
                         "componenti",
        max_term="fino a 5 anni; esistono anche settimanali (W), escluse di default",
        futures_multiplier=25.0, futures_tick=1.0, futures_max_months=36,
        futures_months="fino a 36 mesi, trimestrali (mar/giu/set/dic); esistono Mini-DAX (5 EUR) e Micro-DAX (1 EUR)",
        index_futures_id=34642, index_futures_code="FDAX",
        div_futures_id=None, div_futures_code="",   # i future DivDAX sono su un indice diverso
    ),
}


# Opzioni sugli indici settoriali EURO STOXX® (verificati il 07/12/2026 sulle pagine prodotto Eurex, sui file STOXX
# e sulla chiusura che Eurex pubblica nell'header dei future settoriali). Contratto comune: 50 EUR per punto,
# esercizio europeo, settlement giornaliero con Black-76 di Eurex, settlement finale sulla media 11:50-12:00 CET.
# Liquidità molto diversa: OESB è scambiata (OI ≈ 9,7 mln di contratti al 04/12/2026); le altre hanno OI quasi
# nullo e i settlement sono in gran parte il modello di Eurex su una griglia di strike rada.
_SECTOR_URL = "https://www.eurex.com/ex-en/markets/idx/stx/sectors/"


def _sector(code: str, sector: str, stats_id: int, isin: str, index_code: str, index_isin: str, page_slug: str,
            fut_id: int, fut_code: str, div_id: int | None = None, div_code: str = "", tick: float = 0.1,
            max_years: int = 5, **notes) -> Product:
    return Product(
        code=code,
        name=f"EURO STOXX® {sector} Options",
        stats_product_id=stats_id,
        product_group_id=13364,
        isin=isin,
        underlying_name=f"EURO STOXX® {sector}",
        underlying_code=index_code,
        underlying_isin=index_isin,
        multiplier=50.0,
        tick=tick,
        page_url=f"{_SECTOR_URL}eso/EURO-STOXX-{page_slug}",
        underlying_url=f"https://www.stoxx.com/index/{index_code.lower()}/",
        notes={**_INDEX_OPTION_NOTES, "final_settlement": "media dei valori indice 11:50-12:00 CET",
               "scadenze": f"fino a {max_years} anni", **notes},
        last_trading="3° venerdì del mese di scadenza (o il giorno di borsa precedente), fine negoziazione alle 12:00 CET",
        final_settlement="media dei valori dell'indice calcolati tra le 11:50 e le 12:00 CET del giorno di scadenza",
        max_term=notes.get("scadenze", f"fino a {max_years} anni"),
        futures_multiplier=50.0, futures_tick=tick,
        futures_months="3 scadenze trimestrali (mar/giu/set/dic)",
        index_futures_id=fut_id, index_futures_code=fut_code,
        div_futures_id=div_id, div_futures_code=div_code,
    )


PRODUCTS.update({
    "OESB": _sector("OESB", "Banks", 69680, "DE0007923518", "SX7E", "EU0009658426", "Banks-Options-253752",
                    34686, "FESB", 69718, "FEBD", tick=0.05,
                    scadenze="fino a 5 anni; esistono anche settimanali (W), escluse di default"),
    "OEST": _sector("OEST", "Telecommunications", 69968, "DE0007923542", "SXKE", "EU0009658566",
                    "Telecommunications-Options-253946", 69960, "FEST", 69768, "FETD"),
    "OESF": _sector("OESF", "Financial Services", 69816, "DE0007200719", "SXFE", "EU0009658467",
                    "Financial-Services-Options-253832", 69810, "FESF", max_years=2),
    "OESH": _sector("OESH", "Health Care", 69852, "DE0007923526", "SXDE", "EU0009658343",
                    "Health-Care-Options-253854", 69840, "FESH", max_years=2),
    "OESI": _sector("OESI", "Insurance", 69882, "DE0005303564", "SXIE", "EU0009658442",
                    "Insurance-Options-253874", 69868, "FESI", 69732, "FEID"),
    "OESY": _sector("OESY", "Technology", 69956, "DE0007923534", "SX8E", "EU0009658541",
                    "Technology-Options-253944", 69946, "FESY", max_years=2),
    # Energy: indice ICB 2020 (SXENP), diverso dal vecchio Oil & Gas (SXEE), che ha i suoi future sui dividendi
    "OESJ": _sector("OESJ", "Energy", 2238680, "DE000A2QBEV6", "SXENP", "CH0462353894",
                    "Energy-Options-2238682", 2238552, "FESJ",
                    indice="EURO STOXX Energy (ICB 2020, codice SXENP); i future sui dividendi Oil & Gas (FEED) "
                           "riguardano un altro indice"),
    "OESU": _sector("OESU", "Utilities", 69992, "DE0007200685", "SX6E", "EU0009658582",
                    "Utilities-Options-253992", 69976, "FESU", 69786, "FEUD"),
})


# Euronext: nessuna API pubblica dei settlement utilizzabile da programma (robots.txt e condizioni d'uso del sito);
# i dati si importano da file (data/filefeed.py). Specifiche dalle pagine ufficiali dei contratti.
_EURONEXT_NOTES = {
    "dati": "settlement EOD importati da file dall'utente (fonte con licenza o provider), vedi data/filefeed.py",
}
PRODUCTS.update({
    "PXA": Product(
        code="PXA",
        name="CAC 40® Index Options (Euronext Paris)",
        stats_product_id=0,
        product_group_id=0,
        isin="",
        underlying_name="CAC 40®",
        underlying_code="CAC40",
        underlying_isin="FR0003500008",
        multiplier=10.0,
        tick=0.1,
        currency="EUR",
        spot_source="exchange",
        page_url="https://live.euronext.com/en/resources/contracts-specifications/index-options-cac-40",
        notes={**_EURONEXT_NOTES,
               "last_trading_day": "3° venerdì del mese di scadenza, fine negoziazione alle 16:00 CET",
               "final_settlement": "EDSP: media dei valori dell'indice tra le 15:40 e le 16:00 CET",
               "scadenze": "3 mensili, trimestrali fino a 24 mesi, annuali (dicembre) fino a 60 mesi",
               "tick": "0,10 punti sul book centrale (1 EUR a contratto)"},
        last_trading="3° venerdì del mese di scadenza (o il giorno lavorativo precedente), fine negoziazione alle "
                     "16:00 CET",
        final_settlement="EDSP: media aritmetica dei valori del CAC 40 calcolati tra le 15:40 e le 16:00 CET",
        max_term="mensili a 1, 2, 3 mesi; trimestrali fino a 24 mesi; annuali (dicembre) a 36, 48, 60 mesi",
        futures_multiplier=10.0, futures_tick=0.5, futures_max_months=12,
        futures_months="mensili a 1, 2, 3 mesi, trimestrali fino a 12 mesi, semestrali fino a 60 mesi",
        index_futures_code="FCE",
        exchange="euronext",
        feed="file",
    ),
    "MIBO": Product(
        code="MIBO",
        name="FTSE MIB Index Options (Euronext Derivatives Milan)",
        stats_product_id=0,
        product_group_id=0,
        isin="",
        underlying_name="FTSE MIB",
        underlying_code="FTSEMIB",
        underlying_isin="",
        multiplier=2.5,
        tick=1.0,
        currency="EUR",
        spot_source="exchange",
        page_url="https://www.borsaitaliana.it/derivati/specifichecontrattuali/mibo.htm",
        notes={**_EURONEXT_NOTES,
               "last_trading_day": "3° venerdì del mese di scadenza, alle 9:05",
               "final_settlement": "FTSE MIB calcolato sui prezzi dell'asta di apertura del giorno di scadenza",
               "scadenze": "fino a 7 anni: 2 mensili, trimestrali, semestrali (giugno/dicembre), annuali (dicembre)",
               "tick": "1 punto fino a 99, 2 punti da 100 a 498, 5 punti da 500 (premio in punti indice)"},
        last_trading="3° venerdì del mese di scadenza (o il giorno di borsa precedente), fine negoziazione alle 9:05",
        final_settlement="valore del FTSE MIB sui prezzi dell'asta di apertura dei titoli componenti nel giorno di "
                         "scadenza",
        max_term="fino a 7 anni: 2 mensili, 4 trimestrali, semestrali (giugno/dicembre) nei primi 2 anni, annuali "
                 "(dicembre) dal 3° al 6°",
        futures_multiplier=5.0, futures_tick=5.0, futures_max_months=12,
        futures_months="4 scadenze trimestrali (mar/giu/set/dic); esiste il mini FTSE MIB",
        index_futures_code="FIB",
        div_futures_code="FDIV",
        exchange="euronext",
        feed="file",
    ),
})


def get_product(code: str) -> Product:
    try:
        return PRODUCTS[code.upper()]
    except KeyError as exc:
        raise KeyError(f"Prodotto {code!r} non registrato. Disponibili: {list(PRODUCTS)}") from exc
