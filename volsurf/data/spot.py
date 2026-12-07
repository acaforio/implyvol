"""Livelli di chiusura del sottostante (es. SD3E, SX5E, DAX, SMI).

Fonti (campo `Product.spot_source`):
- "stoxx": file pubblico STOXX con gli ultimi ~3 mesi
  https://www.stoxx.com/document/Indices/Current/HistoricalData/h_3m<code>.txt
  (lo storico completo h_<code>.txt non è accessibile senza licenza). Copre gli indici STOXX e DAX.
- "eurex": prezzo di chiusura del sottostante pubblicato da Eurex nell'header dell'API statistiche
  (`underlyingClosingPrice`), letto dalle date in cache: utile per indici non STOXX (es. SMI) e per le azioni.
- "exchange": chiusura del sottostante importata insieme alla catena (prodotti con dati da file, es. Euronext:
  colonna `underlying_close` o argomento di FileClient.import_chain); funziona come "eurex".
- "csv": solo import manuale.
Con le fonti "stoxx" e "csv" le chiusure Eurex in cache riempiono le date mancanti.
Ogni aggiornamento viene unito a un CSV locale, quindi lo storico cresce nel tempo.
È possibile caricare uno storico più lungo da CSV (colonne: date, close).
"""
from __future__ import annotations

import io
import logging
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

from .eurex import DEFAULT_CACHE, USER_AGENT

log = logging.getLogger(__name__)
STOXX_3M = "https://www.stoxx.com/document/Indices/Current/HistoricalData/h_3m{code}.txt"


class SpotStore:
    def __init__(self, index_code: str = "SD3E", cache_dir: Path | str | None = None, offline: bool = False,
                 source: str = "stoxx", eurex_closes: Callable[[], pd.Series] | None = None):
        """eurex_closes: funzione che restituisce le chiusure Eurex in cache (es. EurexClient.cached_underlying_closes)."""
        self.code = index_code.upper()
        self.path = Path(cache_dir or DEFAULT_CACHE) / "spot" / f"{self.code}.csv"
        self.offline = offline
        self.source = source
        self.eurex_closes = eurex_closes

    @classmethod
    def for_product(cls, product, client, offline: bool | None = None) -> "SpotStore":
        """Store dello spot di un prodotto, con la fonte dichiarata nel registro e le chiusure Eurex del client."""
        return cls(product.underlying_code, client.cache_dir, client.offline if offline is None else offline,
                   product.spot_source, client.cached_underlying_closes)

    def load(self) -> pd.Series:
        if self.path.exists():
            df = pd.read_csv(self.path, parse_dates=["date"])
            return df.set_index("date")["close"].sort_index()
        return pd.Series(dtype=float, name="close")

    def _save(self, s: pd.Series) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        s.rename("close").rename_axis("date").reset_index().to_csv(self.path, index=False)

    def merge(self, new: pd.Series) -> pd.Series:
        old = self.load()
        s = pd.concat([old, new])
        s = s[~s.index.duplicated(keep="last")].sort_index()
        self._save(s)
        return s

    def _merge_eurex(self, primary: bool) -> pd.Series | None:
        """Unisce le chiusure Eurex in cache: come fonte principale (primary) o solo sulle date mancanti."""
        if self.eurex_closes is None:
            return None
        try:
            ex = self.eurex_closes()
        except Exception as exc:  # pragma: no cover
            log.warning("Chiusure Eurex non leggibili: %s", exc)
            return None
        if ex is None or ex.empty:
            return None
        old = self.load()
        s = pd.concat([old, ex]) if primary else old.combine_first(ex)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        if len(s) != len(old) or primary:
            self._save(s)
        return s

    def refresh(self) -> pd.Series:
        """Aggiorna la serie dalla fonte del prodotto e la unisce alla cache locale."""
        if self.source in ("eurex", "exchange"):
            s = self._merge_eurex(primary=True)
            return s if s is not None else self.load()
        if self.source == "stoxx" and not self.offline:
            self._refresh_stoxx()
        s = self._merge_eurex(primary=False)
        return s if s is not None else self.load()

    def _refresh_stoxx(self) -> pd.Series:
        """Scarica il file STOXX a 3 mesi e lo unisce alla cache locale."""
        try:
            r = requests.get(STOXX_3M.format(code=self.code.lower()), timeout=30,
                             headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            new = parse_stoxx(r.text, self.code)
            if new.empty:
                raise ValueError("file STOXX vuoto")
            return self.merge(new)
        except Exception as exc:
            log.warning("Download spot STOXX non riuscito (%s): uso la cache locale", exc)
            return self.load()

    def import_csv(self, file_or_text) -> pd.Series:
        """Importa uno storico (CSV con colonne date/close, o formato STOXX con ';')."""
        text = file_or_text.read() if hasattr(file_or_text, "read") else str(file_or_text)
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        if ";" in text.splitlines()[0]:
            s = parse_stoxx(text, self.code)
        else:
            df = pd.read_csv(io.StringIO(text))
            cols = {c.lower(): c for c in df.columns}
            dcol = cols.get("date") or df.columns[0]
            vcol = cols.get("close") or cols.get("indexvalue") or df.columns[1]
            s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").values,
                          index=pd.to_datetime(df[dcol], dayfirst=False), name="close").dropna()
        return self.merge(s)

    def on(self, d: date, series: pd.Series | None = None) -> float | None:
        s = self.load() if series is None else series
        ts = pd.Timestamp(d)
        if ts in s.index:
            return float(s.loc[ts])
        return None


def parse_stoxx(text: str, code: str | None = None) -> pd.Series:
    df = pd.read_csv(io.StringIO(text), sep=";")
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df.columns = [c.strip().lower() for c in df.columns]
    if code and "symbol" in df:
        df = df[df["symbol"].str.upper() == code.upper()]
    idx = pd.to_datetime(df["date"], format="%d.%m.%Y")
    return pd.Series(pd.to_numeric(df["indexvalue"], errors="coerce").values, index=idx, name="close").dropna()
