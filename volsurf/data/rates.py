"""Curve di sconto esterne per valuta, da fonti ufficiali gratuite (senza chiave).

Ogni valuta ha un loader registrato in `SOURCES` che restituisce una `RateCurve` con:
- una **curva di tassi zero** (struttura per scadenza), per lo sconto e per il confronto con il tasso implicito
  nelle opzioni;
- un **tasso overnight** (riferimento OIS), per lo sconto piatto.

Valute disponibili:
- **EUR**: curva AAA dell'area euro (BCE, modello Svensson; dataflow YC, serie
  B.U2.EUR.4F.G_N_A.SV_C_YM.{BETA0..3,TAU1,TAU2}; tassi in %, composti in continuo) ed €STR
  (dataflow EST, serie B.EU000A2X2A25.WT).
- **CHF**: tassi spot delle obbligazioni della Confederazione (BNS, cubo `rendeiduebd`, scadenze 1–30 anni) e SARON
  (BNS, cubo `snbgwdzid`, fixing di chiusura). La BNS non dichiara la capitalizzazione dei tassi spot: si assume
  quella annuale e si converte in continua con ln(1 + r). Ai livelli attuali (< 1%) la differenza è sotto 0.1 bp.
  Tra 0 e 1 anno la curva interpola linearmente tra SARON e il tasso a 1 anno.

Per aggiungere una valuta (es. USD con SOFR, GBP con SONIA): scrivere un loader `(busdate) -> RateCurve | None`
e registrarlo in `SOURCES` con le etichette.

Cache: data/cache/rates/<VALUTA>/<YYYYMMDD>.json (per EUR si legge anche il vecchio data/cache/ecb/). Si salva solo
una curva "definitiva": data della curva uguale alla business date, oppure business date più vecchia di 10 giorni
(le fonti pubblicano con qualche giorno di ritardo e non si vuole congelare in cache un dato provvisorio).
"""
from __future__ import annotations

import csv
import io
import json
import logging
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Callable

import numpy as np
import requests

from .eurex import DEFAULT_CACHE, USER_AGENT

log = logging.getLogger(__name__)

ECB = "https://data-api.ecb.europa.eu/service/data"
SV_KEY = "YC/B.U2.EUR.4F.G_N_A.SV_C_YM.BETA0+BETA1+BETA2+BETA3+TAU1+TAU2"
ESTR_KEY = "EST/B.EU000A2X2A25.WT"
SNB = "https://data.snb.ch/api/cube"
SNB_CURVE_CUBE = "rendeiduebd"   # tassi spot Confederazione (D0=CHF, D1=1J..30J)
SNB_SARON_CUBE = "snbgwdzid"     # tassi ufficiali giornalieri, D0=SARON


def svensson(T, b0, b1, b2, b3, t1, t2):
    """Tasso spot Svensson (in %, composto in continuo)."""
    T = np.maximum(np.asarray(T, float), 1e-6)
    x1, x2 = T / t1, T / t2
    f1 = (1 - np.exp(-x1)) / x1
    f2 = f1 - np.exp(-x1)
    f3 = (1 - np.exp(-x2)) / x2 - np.exp(-x2)
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


@dataclass
class RateCurve:
    """Curva di sconto esterna di una valuta: tassi zero continui in decimali e tasso overnight."""
    currency: str
    curve_name: str                # es. "BCE AAA (Svensson)"
    curve_short: str               # etichetta breve per tabelle e grafici, es. "BCE AAA"
    curve_date: date | None
    kind: str                      # "svensson" | "nodes" | "none"
    params: dict                   # svensson: BETA0..TAU2 (in %); nodes: {"T": [...], "r": [...]} (decimali, continui)
    overnight: float | None        # in decimali
    overnight_name: str            # es. "€STR", "SARON"
    overnight_date: date | None
    source: str = ""

    @property
    def has_curve(self) -> bool:
        return self.kind in ("svensson", "nodes") and bool(self.params)

    def zero(self, T):
        """Tasso zero continuo in decimali."""
        T = np.asarray(T, float)
        if self.kind == "svensson":
            p = self.params
            return svensson(T, p["BETA0"], p["BETA1"], p["BETA2"], p["BETA3"], p["TAU1"], p["TAU2"]) / 100.0
        if self.kind == "nodes":
            return np.interp(T, np.asarray(self.params["T"], float), np.asarray(self.params["r"], float))
        raise ValueError(f"Nessuna curva di tassi per {self.currency}")

    def df(self, T):
        T = np.asarray(T, float)
        return np.exp(-self.zero(T) * T)

    # ---------------------------------------------------------------- cache
    def to_json(self) -> str:
        d = asdict(self)
        for k in ("curve_date", "overnight_date"):
            d[k] = d[k].isoformat() if d[k] else None
        return json.dumps(d)

    @classmethod
    def from_json(cls, text: str) -> "RateCurve":
        d = json.loads(text)
        for k in ("curve_date", "overnight_date"):
            d[k] = date.fromisoformat(d[k]) if d[k] else None
        return cls(**d)


# --------------------------------------------------------------------------- HTTP
def _get_text(url: str, accept: str = "text/csv") -> str:
    r = requests.get(url, timeout=30, headers={"User-Agent": USER_AGENT, "Accept": accept})
    r.raise_for_status()
    return r.text


def _csv(url: str, delimiter: str = ",", skip_until: str | None = None) -> list[dict]:
    text = _get_text(url).lstrip("﻿")
    if skip_until:  # i CSV BNS hanno un'intestazione (CubeId, PublishingDate) prima della tabella
        i = text.find(skip_until)
        text = text[i:] if i >= 0 else ""
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


# --------------------------------------------------------------------------- EUR (BCE)
def _load_eur(busdate: date) -> RateCurve | None:
    start, end = (busdate - timedelta(days=10)).isoformat(), busdate.isoformat()
    rows = _csv(f"{ECB}/{SV_KEY}?startPeriod={start}&endPeriod={end}&format=csvdata")
    by_date: dict[str, dict] = {}
    for r in rows:
        by_date.setdefault(r["TIME_PERIOD"], {})[r["DATA_TYPE_FM"]] = float(r["OBS_VALUE"])
    full = sorted(d for d, v in by_date.items() if len(v) == 6)
    if not full:
        return None
    cd = full[-1]
    est = _csv(f"{ECB}/{ESTR_KEY}?startPeriod={start}&endPeriod={end}&format=csvdata")
    est = sorted((r["TIME_PERIOD"], float(r["OBS_VALUE"])) for r in est if r.get("OBS_VALUE"))
    on, on_d = (est[-1][1] / 100.0, date.fromisoformat(est[-1][0])) if est else (None, None)
    return RateCurve("EUR", "BCE AAA (Svensson)", "BCE AAA", date.fromisoformat(cd), "svensson", by_date[cd],
                     on, "€STR", on_d, "ECB Data Portal (YC, EST)")


def _legacy_eur(path: Path) -> RateCurve:
    """Vecchio formato della cache BCE (data/cache/ecb/<data>.json)."""
    d = json.loads(path.read_text(encoding="utf-8"))
    return RateCurve("EUR", "BCE AAA (Svensson)", "BCE AAA", date.fromisoformat(d["curve_date"]), "svensson",
                     d["params"], d["estr"], "€STR", date.fromisoformat(d["estr_date"]) if d["estr_date"] else None,
                     "ECB Data Portal (YC, EST)")


# --------------------------------------------------------------------------- CHF (BNS)
def _load_chf(busdate: date) -> RateCurve | None:
    start, end = (busdate - timedelta(days=14)).isoformat(), busdate.isoformat()
    q = f"data/csv/en?fromDate={start}&toDate={end}"
    rows = _csv(f"{SNB}/{SNB_CURVE_CUBE}/{q}", ";", '"Date"')
    by_date: dict[str, dict[float, float]] = {}
    for r in rows:
        if r.get("D0") != "CHF" or not r.get("Value"):
            continue
        tenor = float(r["D1"].rstrip("J"))
        by_date.setdefault(r["Date"], {})[tenor] = np.log1p(float(r["Value"]) / 100.0)  # annuale -> continuo
    sar = [(r["Date"], float(r["Value"]) / 100.0) for r in _csv(f"{SNB}/{SNB_SARON_CUBE}/{q}", ";", '"Date"')
           if r.get("D0") == "SARON" and r.get("Value")]
    sar.sort()
    on, on_d = (sar[-1][1], date.fromisoformat(sar[-1][0])) if sar else (None, None)
    full = sorted(d for d, v in by_date.items() if len(v) >= 10)
    if not full and on is None:
        return None
    if full:
        cd = full[-1]
        nodes = sorted(by_date[cd].items())
        T = [t for t, _ in nodes]
        r = [v for _, v in nodes]
        if on is not None:
            T, r = [0.0] + T, [float(on)] + r
        return RateCurve("CHF", "Confederazione CHF (BNS, tassi spot)", "Confederazione", date.fromisoformat(cd),
                         "nodes", {"T": T, "r": r}, on, "SARON", on_d, "BNS data portal (rendeiduebd, snbgwdzid)")
    return RateCurve("CHF", "Confederazione CHF (BNS, tassi spot)", "Confederazione", None, "none", {}, on, "SARON",
                     on_d, "BNS data portal (snbgwdzid)")


# --------------------------------------------------------------------------- registro
@dataclass(frozen=True)
class RateSource:
    curve_label: str          # etichetta per il selettore dello sconto
    overnight_label: str
    loader: Callable[[date], RateCurve | None]


SOURCES: dict[str, RateSource] = {
    "EUR": RateSource("Curva BCE AAA (Svensson)", "€STR", _load_eur),
    "CHF": RateSource("Curva Confederazione (BNS)", "SARON", _load_chf),
}


def _cache_path(cache_dir: Path, currency: str, busdate: date) -> Path:
    return cache_dir / "rates" / currency / f"{busdate:%Y%m%d}.json"


def _is_final(curve: RateCurve, busdate: date) -> bool:
    if (date.today() - busdate).days > 10:
        return True
    dates = [d for d in (curve.curve_date, curve.overnight_date) if d]
    return bool(dates) and min(dates) >= busdate


def load_rates(currency: str, busdate: date, cache_dir: Path | str | None = None,
               offline: bool = False) -> RateCurve | None:
    """Curva di sconto esterna della valuta alla data (o all'ultimo giorno pubblicato prima); None se la valuta non
    ha una fonte registrata o i dati non sono disponibili."""
    currency = currency.upper()
    cache_dir = Path(cache_dir or DEFAULT_CACHE)
    path = _cache_path(cache_dir, currency, busdate)
    if path.exists():
        return RateCurve.from_json(path.read_text(encoding="utf-8"))
    legacy = cache_dir / "ecb" / f"{busdate:%Y%m%d}.json"
    if currency == "EUR" and legacy.exists():
        return _legacy_eur(legacy)
    src = SOURCES.get(currency)
    if src is None or offline:
        return None
    try:
        curve = src.loader(busdate)
    except Exception as exc:  # pragma: no cover - rete
        log.warning("Curva %s non disponibile: %s", currency, exc)
        return None
    if curve is not None and _is_final(curve, busdate):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(curve.to_json(), encoding="utf-8")
    return curve


def load_ecb(busdate: date, cache_dir: Path | str | None = None, offline: bool = False) -> RateCurve | None:
    """Compatibilità: curva EUR (BCE AAA + €STR)."""
    return load_rates("EUR", busdate, cache_dir, offline)
