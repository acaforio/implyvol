"""Client per l'API pubblica delle statistiche Eurex (prezzi di settlement EOD).

Endpoint (gli stessi usati dalla scheda "Statistics" della pagina prodotto):
  overview : /api/v1/overallstatistics/<productId>?busdate=YYYYMMDD&filtertype=overview
  detail   : /api/v1/overallstatistics/<productId>?filtertype=detail&productdate=YYYYMMDD
             &busdate=YYYYMMDD&contracttype=M

Ogni risposta viene salvata in cache su disco (data/cache/<CODE>/<busdate>/...),
così lo storico si accumula nel tempo e le date già scaricate non vengono
richieste di nuovo.

Dati provvisori: un file scaricato entro la sua stessa business date (data di modifica del file ≤ busdate) può
contenere settlement non ancora definitivi o corretti in seguito da Eurex. Dal giorno successivo viene riscaricato
una sola volta; se Eurex non risponde o non ha più la data si tiene il file esistente.
"""
from __future__ import annotations

import json
import os
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

from ..products import Product, get_product

log = logging.getLogger(__name__)

BASE_URL = "https://www.eurex.com/api/v1/overallstatistics"
def _default_cache() -> Path:
    """Cache su disco: VOLSURF_CACHE se impostata (es. prove con dati sintetici); altrimenti data/cache/ del
    repository se il package gira dal sorgente (anche con `pip install -e .`); altrimenti ~/.implyvol/cache."""
    if os.environ.get("VOLSURF_CACHE"):
        return Path(os.environ["VOLSURF_CACHE"])
    repo = Path(__file__).resolve().parents[2]
    if (repo / "pyproject.toml").exists() and (repo / "volsurf").is_dir():
        return repo / "data" / "cache"
    return Path.home() / ".implyvol" / "cache"


DEFAULT_CACHE = _default_cache()
USER_AGENT = "Mozilla/5.0 (volsurf research client)"

# Storico da scaricare: numero di sedute (date di trading Eurex) a ritroso dall'ultima disponibile.
# Unico punto in cui è definito il default di tutta l'app; Product.history_days lo sostituisce per un prodotto.
DEFAULT_HISTORY_DAYS = 5
# Minimo: 2 date bastano per le Δ del cruscotto e il confronto tra date, il sentiment ne richiede 3.
MIN_HISTORY_DAYS = 3
ALL_DATES = "all"  # valore esplicito per scaricare tutte le date esposte da Eurex (circa 2 mesi)


def resolve_history_days(days: int | str | None, product: Product | None = None) -> int | None:
    """Numero di sedute da scaricare: None → default del prodotto (`history_days`) o DEFAULT_HISTORY_DAYS;
    "all" → tutte le date disponibili (restituisce None). Valori sotto MIN_HISTORY_DAYS sono un errore."""
    if isinstance(days, str):
        if days.strip().lower() == ALL_DATES:
            return None
        days = int(days)
    if days is None:
        days = (product.history_days if product is not None and product.history_days else DEFAULT_HISTORY_DAYS)
    days = int(days)
    if days < MIN_HISTORY_DAYS:
        raise ValueError(f"Servono almeno {MIN_HISTORY_DAYS} sedute di storico (richieste: {days})")
    return days


def last_sessions(dates, days: int | None) -> list[date]:
    """Le ultime `days` date (sedute) in ordine crescente; tutte se days è None."""
    ds = sorted(set(dates))
    return ds if days is None else ds[-days:]


def _fmt(d: date | str) -> str:
    if isinstance(d, str):
        return d.replace("-", "")
    return d.strftime("%Y%m%d")


def _parse(d: str) -> date:
    return datetime.strptime(d.replace("-", ""), "%Y%m%d").date()


def _has_rows(data: dict) -> bool:
    """La risposta contiene dati (panoramica o dettaglio)?"""
    return any(data.get(k) for k in ("dataRows", "dataRowsCall", "dataRowsPut"))


@dataclass
class Snapshot:
    """Fotografia di un giorno: catena completa + metadati."""
    product: Product
    busdate: date
    chain: pd.DataFrame          # una riga per (expiry, cp, strike)
    overview: pd.DataFrame       # una riga per scadenza (OI e volumi aggregati)
    raw_meta: dict

    @property
    def expiries(self) -> list[date]:
        return sorted(self.chain["expiry"].unique())


class EurexClient:
    def __init__(self, product: Product | str = "OEDV", cache_dir: Path | str | None = None,
                 pause: float = 0.25, timeout: float = 30.0, offline: bool = False):
        self.product = get_product(product) if isinstance(product, str) else product
        if self.product.is_file_feed:
            raise ValueError(f"{self.product.code} non è sull'API Eurex (dati da file): usare "
                             f"volsurf.data.clients.client_for('{self.product.code}')")
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE
        self.source_label = self.product.source_label
        self.pause = pause
        self.timeout = timeout
        self.offline = offline
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    # ------------------------------------------------------------------ HTTP + cache
    def _pdir(self, busdate: str) -> Path:
        return self.cache_dir / self.product.code / busdate

    @staticmethod
    def is_provisional(cache_file: Path, today: date | None = None) -> bool:
        """True se il file è stato scaricato entro la sua business date (nome della cartella) e quella data è
        passata: i settlement potrebbero non essere definitivi."""
        try:
            bd = _parse(cache_file.parent.name)
        except ValueError:
            return False
        saved = datetime.fromtimestamp(cache_file.stat().st_mtime).date()
        return saved <= bd < (today or date.today())

    def _get(self, params: dict, cache_file: Path | None, use_cache: bool = True,
             product_id: int | None = None) -> dict:
        if use_cache and cache_file is not None and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if self.offline or not self.is_provisional(cache_file):
                return cached
            # file provvisorio: si riscarica una volta; se non si riesce si tiene quello in cache
            try:
                fresh = self._fetch(params, product_id)
            except RuntimeError as exc:
                log.warning("Aggiornamento di %s non riuscito (%s): tengo il file in cache", cache_file, exc)
                cache_file.touch()  # non riprovare a ogni lettura
                return cached
            if not _has_rows(fresh) and _has_rows(cached):
                cache_file.touch()  # Eurex non ha più la data: il file in cache resta valido
                return cached
            cache_file.write_text(json.dumps(fresh), encoding="utf-8")
            return fresh
        if self.offline:
            raise FileNotFoundError(f"Modalità offline e cache assente: {cache_file}")
        data = self._fetch(params, product_id)
        if cache_file is not None:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding="utf-8")
        return data

    def _fetch(self, params: dict, product_id: int | None = None) -> dict:
        url = f"{BASE_URL}/{product_id or self.product.stats_product_id}"
        last_exc = None
        for attempt in range(3):
            try:
                r = self._session.get(url, params=params, timeout=self.timeout)
                r.raise_for_status()
                data = r.json()
                break
            except (requests.RequestException, ValueError) as exc:  # pragma: no cover - rete
                last_exc = exc
                time.sleep(1.0 + attempt)
        else:  # pragma: no cover
            raise RuntimeError(f"Richiesta Eurex fallita {params}: {last_exc}")
        time.sleep(self.pause)
        return data

    # ------------------------------------------------------------------ API
    def trading_dates(self, refresh: bool = True) -> list[date]:
        """Date di business disponibili sul sito (circa 2 mesi) unite a quelle in cache."""
        dates: set[date] = set()
        if not self.offline and refresh:
            try:
                data = self._get({"busdate": _fmt(date.today()), "filtertype": "overview"}, None)
                for s in data.get("header", {}).get("tradingDates", []):
                    dates.add(datetime.strptime(s.split()[0], "%d-%m-%Y").date())
            except Exception as exc:  # pragma: no cover - rete
                log.warning("Impossibile leggere tradingDates: %s", exc)
        dates.update(self.cached_dates())
        return sorted(dates, reverse=True)

    def cached_dates(self) -> list[date]:
        root = self.cache_dir / self.product.code
        if not root.exists():
            return []
        out = []
        for p in root.iterdir():
            if p.is_dir() and (p / "overview.json").exists():
                try:
                    out.append(_parse(p.name))
                except ValueError:
                    pass
        return sorted(out, reverse=True)

    def latest_date(self) -> date:
        dates = self.trading_dates()
        if not dates:
            raise RuntimeError("Nessuna data di business disponibile")
        return dates[0]

    def overview(self, busdate: date | str) -> dict:
        b = _fmt(busdate)
        data = self._get({"busdate": b, "filtertype": "overview"}, self._pdir(b) / "overview.json")
        if not data.get("dataRows"):
            # non mettiamo in cache risposte vuote (data non valida o non ancora pubblicata)
            f = self._pdir(b) / "overview.json"
            if f.exists():
                f.unlink()
            raise ValueError(f"Nessun dato Eurex per {self.product.code} alla data {b}")
        return data

    def detail(self, busdate: date | str, expiry: date | str, contract_type: str = "M") -> dict:
        b, e = _fmt(busdate), _fmt(expiry)
        params = {"filtertype": "detail", "productdate": e, "busdate": b, "contracttype": contract_type}
        return self._get(params, self._pdir(b) / f"detail_{e}_{contract_type}.json")

    def futures_overview(self, product_id: int, code: str, busdate: date | str) -> tuple[pd.DataFrame, dict]:
        """Settlement giornalieri di un prodotto future collegato (es. FEDV, FD3D) per una data.
        Restituisce (tabella per scadenza, header con underlyingClosingPrice)."""
        b = _fmt(busdate)
        data = self._get({"busdate": b, "filtertype": "overview"}, self._pdir(b) / f"futures_{code}.json",
                         product_id=product_id)
        rows = [{"expiry": _parse(r["date"]), "settle": float(r.get("dSettle") or 0.0),
                 "last": float(r.get("last") or 0.0), "volume": float(r.get("volume") or 0.0),
                 "open_interest": float(r.get("openInt") or 0.0), "contract_type": r.get("contractType", "M")}
                for r in data.get("dataRows") or []]
        if not rows:
            f = self._pdir(b) / f"futures_{code}.json"
            if f.exists():
                f.unlink()
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("expiry").reset_index(drop=True)
        return df, data.get("header", {})

    def _selected_rows(self, ov: dict) -> list[dict]:
        """Righe dell'overview con i contractType del prodotto (es. solo M). Se una data di scadenza compare con
        più tipi selezionati si tiene il primo nell'ordine di `product.contract_types`."""
        allowed = list(self.product.contract_types)
        best: dict[str, dict] = {}
        for r in ov["dataRows"]:
            ctype = r.get("contractType", "M")
            if ctype not in allowed:
                continue
            cur = best.get(r["date"])
            if cur is None or allowed.index(ctype) < allowed.index(cur.get("contractType", "M")):
                best[r["date"]] = r
        return [best[d] for d in sorted(best)]

    def underlying_close(self, busdate: date | str) -> float | None:
        """Chiusura del sottostante pubblicata da Eurex (header `underlyingClosingPrice`) letta dalla cache:
        overview delle opzioni o, se è zero, dei future collegati. None se non disponibile."""
        d = self._pdir(_fmt(busdate))
        for f in [d / "overview.json", *sorted(d.glob("futures_*.json"))]:
            try:
                v = float(json.loads(f.read_text(encoding="utf-8")).get("header", {}).get("underlyingClosingPrice") or 0)
            except (OSError, ValueError):
                continue
            if v > 0:
                return round(v, 4)
        return None

    def cached_underlying_closes(self) -> pd.Series:
        """Serie delle chiusure del sottostante da tutte le date in cache (fonte spot 'eurex')."""
        vals = {pd.Timestamp(d): self.underlying_close(d) for d in self.cached_dates()}
        s = pd.Series({k: v for k, v in vals.items() if v}, dtype=float, name="close")
        return s.sort_index()

    def snapshot(self, busdate: date | str | None = None) -> Snapshot:
        """Scarica (o legge dalla cache) tutta la catena per una data (solo i contractType del prodotto)."""
        bd = _parse(_fmt(busdate)) if busdate is not None else self.latest_date()
        ov = self.overview(bd)
        rows_ov = []
        rows = []
        for r in self._selected_rows(ov):
            exp = _parse(r["date"])
            ctype = r.get("contractType", "M")
            rows_ov.append({
                "expiry": exp, "contract_type": ctype,
                "call_oi": r.get("callOpenInterest", 0.0), "put_oi": r.get("putOpenInterest", 0.0),
                "call_volume": r.get("callVolume", 0.0), "put_volume": r.get("putVolume", 0.0),
            })
            det = self.detail(bd, exp, ctype)
            for side, key in (("C", "dataRowsCall"), ("P", "dataRowsPut")):
                for q in det.get(key) or []:
                    rows.append({
                        "busdate": bd, "expiry": exp, "contract_type": ctype, "cp": side,
                        "strike": float(q["strike"]), "settle": float(q.get("dSettle") or 0.0),
                        "open_interest": float(q.get("openInterest") or 0.0),
                        "volume": float(q.get("volume") or 0.0),
                        "open": float(q.get("open") or 0.0), "high": float(q.get("high") or 0.0),
                        "low": float(q.get("low") or 0.0), "last": float(q.get("last") or 0.0),
                        "version": float(q.get("versionNumber") or 0.0),
                    })
        chain = pd.DataFrame(rows)
        if chain.empty:
            raise ValueError(f"Catena vuota per {self.product.code} alla data {bd}")
        chain = chain.sort_values(["expiry", "cp", "strike"]).reset_index(drop=True)
        return Snapshot(self.product, bd, chain, pd.DataFrame(rows_ov), ov.get("meta", {}))

    def history(self, start: date | None = None, end: date | None = None,
                progress=None, with_futures: bool = True, days: int | str | None = None) -> dict[date, Snapshot]:
        """Snapshot delle ultime `days` sedute disponibili (date Eurex unite a quelle in cache), scaricate una
        sola volta: le date già in cache si leggono dal disco (salvo i dati provvisori).
        days: None → default del prodotto o DEFAULT_HISTORY_DAYS (5); "all" → tutte le date disponibili;
        minimo MIN_HISTORY_DAYS (3). Con start o end e days=None si prendono tutte le date dell'intervallo;
        con days esplicito si prendono le ultime `days` sedute dell'intervallo.
        with_futures: scarica anche i future collegati (indice e dividendi) delle stesse date, che servono al
        confronto forward − future e come spot Eurex di riserva."""
        if days is None and (start is not None or end is not None):
            days = ALL_DATES
        n = resolve_history_days(days, self.product)
        dates = last_sessions([d for d in self.trading_dates()
                               if (start is None or d >= start) and (end is None or d <= end)], n)
        futs = [(pid, code) for pid, code in ((self.product.index_futures_id, self.product.index_futures_code),
                                              (self.product.div_futures_id, self.product.div_futures_code))
                if pid and code] if with_futures else []
        out = {}
        for i, d in enumerate(dates):
            try:
                out[d] = self.snapshot(d)
            except Exception as exc:
                log.warning("Snapshot %s non disponibile: %s", d, exc)
            for pid, code in futs:
                try:
                    self.futures_overview(pid, code, d)
                except Exception as exc:
                    log.warning("Future %s del %s non disponibile: %s", code, d, exc)
            if progress:
                progress(i + 1, len(dates), d)
        return out


def year_fraction(start: date, end: date) -> float:
    """ACT/365F: convenzione standard per la volatilità implicita."""
    return (end - start).days / 365.0


def expiry_time(busdate: date, expiry: date) -> float:
    """Tempo a scadenza: il settlement finale è alle 12:00 CET del giorno di scadenza,
    il settlement giornaliero è a fine giornata; si usa ACT/365F sui giorni di calendario
    meno mezza giornata (minimo 1 giorno)."""
    days = (expiry - busdate).days - 0.5
    return max(days, 0.5) / 365.0


__all__ = ["EurexClient", "Snapshot", "year_fraction", "expiry_time", "DEFAULT_HISTORY_DAYS",
           "MIN_HISTORY_DAYS", "ALL_DATES", "resolve_history_days", "last_sessions"]


def main(argv: list[str] | None = None) -> int:
    """Riga di comando: scarica lo storico Eurex in cache.

        python -m volsurf.data.eurex OESX OSMI          # ultime 5 sedute (default) per OESX e OSMI
        python -m volsurf.data.eurex all --days 10      # ultime 10 sedute per tutti i prodotti
        python -m volsurf.data.eurex ODAX --days all    # tutte le date esposte da Eurex (circa 2 mesi)
    """
    import argparse
    from ..products import PRODUCTS

    ap = argparse.ArgumentParser(prog="python -m volsurf.data.eurex",
                                 description="Scarica in cache i settlement Eurex delle ultime sedute.")
    ap.add_argument("codes", nargs="+", help="codici prodotto (es. OESX) oppure 'all'")
    ap.add_argument("--days", default=None,
                    help=f"sedute a ritroso dall'ultima disponibile (minimo {MIN_HISTORY_DAYS}; default: quello del "
                         f"prodotto o {DEFAULT_HISTORY_DAYS}) oppure 'all'")
    ap.add_argument("--no-futures", action="store_true", help="non scaricare i future collegati")
    a = ap.parse_args(argv)
    every = [c.lower() for c in a.codes] == ["all"]
    codes = [c for c in PRODUCTS if not PRODUCTS[c].is_file_feed] if every else [c.upper() for c in a.codes]
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    for c in codes:
        if PRODUCTS.get(c) is not None and PRODUCTS[c].is_file_feed:
            print(f"{c}: dati da file ({PRODUCTS[c].source_label}), niente da scaricare: usare FileClient.import_chain")
            continue
        cl = EurexClient(c)
        n = resolve_history_days(a.days, cl.product)
        print(f"{c}: {'tutte le date disponibili' if n is None else f'ultime {n} sedute'}", flush=True)
        got = cl.history(days=a.days, with_futures=not a.no_futures,
                         progress=lambda i, tot, d: print(f"  {i}/{tot} {d}", flush=True))
        print(f"{c}: {len(got)} date pronte, {len(cl.cached_dates())} in cache", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
