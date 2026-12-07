"""Catene di opzioni importate da file (mercati senza un'API pubblica utilizzabile, es. Euronext).

Perché un import da file e non un downloader: per CAC 40 (Euronext Paris) e FTSE MIB (Euronext Derivatives Milan)
non c'è un'API pubblica delle statistiche come quella di Eurex; le pagine prezzi del sito Euronext non vanno
interrogate da programmi (robots.txt e condizioni d'uso: i dati restano di Euronext e l'uso commerciale o la
redistribuzione richiedono una licenza). L'utente importa quindi i settlement di fine giornata da una fonte
che ha il diritto di usare (file EOD con licenza, esportazione del proprio provider o del broker).

Formato di ingresso (CSV, TXT o Excel; nomi di colonna in italiano o in inglese, maiuscole indifferenti):
- obbligatorie: scadenza (`expiry`, `scadenza`, `maturity`), tipo (`cp`, `call_put`, `tipo`, `type`: C/P, Call/Put),
  strike (`strike`), prezzo di settlement (`settle`, `settlement`, `settlement_price`, `prezzo`);
- facoltative: data di business (`busdate`, `data`, `date`, `trade_date`; se manca la si passa come argomento,
  se c'è un file può contenere più date), open interest (`open_interest`, `oi`), volume (`volume`), tipo di
  contratto (`contract_type`: M/W/E/D), ultimo prezzo (`last`), chiusura del sottostante
  (`underlying_close`, `spot`, `sottostante`).
La scadenza si accetta come data (gg/mm/aaaa, aaaa-mm-gg, aaaammgg) o come mese (aaaa-mm, "Dec-27", "12/2027"):
in questo caso si prende il **terzo venerdì** del mese, la scadenza standard delle opzioni su indice Euronext.

Ogni data importata è salvata in `data/cache/<CODE>/<aaaammgg>/` in forma normalizzata (`chain.csv`, `meta.json`
con la chiusura del sottostante, `futures_<CODE>.csv` per i future collegati): da lì `FileClient` espone la
stessa interfaccia di `EurexClient`, quindi pipeline, app e notebook funzionano senza differenze.
"""
from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ..products import Product, get_product
from .eurex import (ALL_DATES, DEFAULT_CACHE, Snapshot, _fmt, _parse, last_sessions, resolve_history_days)

log = logging.getLogger(__name__)

CHAIN_FILE = "chain.csv"
META_FILE = "meta.json"

# nome normalizzato -> sinonimi accettati (confronto su minuscole senza spazi, punti, trattini e underscore)
COLUMNS = {
    "busdate": ("busdate", "businessdate", "data", "date", "tradedate", "tradingdate", "datariferimento",
                "dataseduta", "seduta"),
    "expiry": ("expiry", "expirydate", "expiration", "expirationdate", "maturity", "maturitydate", "scadenza",
               "datascadenza"),
    "cp": ("cp", "callput", "putcall", "tipo", "type", "optiontype", "tipoopzione", "pc"),
    "strike": ("strike", "strikeprice", "exerciseprice", "prezzoesercizio", "prezzodiesercizio"),
    "settle": ("settle", "settlement", "settlementprice", "dsettle", "prezzo", "prezzosettlement",
               "prezzodisettlement", "prezzodichiusura", "settl", "settlprice"),
    "open_interest": ("openinterest", "oi", "openint", "posizioniaperte"),
    "volume": ("volume", "volumes", "contratti", "volumecontratti"),
    "contract_type": ("contracttype", "tipocontratto"),
    "last": ("last", "lastprice", "ultimo", "ultimoprezzo"),
    "underlying_close": ("underlyingclose", "underlyingclosingprice", "underlying", "spot", "sottostante",
                         "chiusurasottostante", "indexclose"),
}
REQUIRED = ("expiry", "cp", "strike", "settle")
FUT_COLUMNS = {k: COLUMNS[k] for k in ("busdate", "expiry", "settle", "open_interest", "volume", "last")}
_MONTHS = {m: i + 1 for i, m in enumerate(("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct",
                                            "nov", "dec"))}
_MONTHS.update({"gen": 1, "mag": 5, "giu": 6, "lug": 7, "ago": 8, "set": 9, "ott": 10, "dic": 12})


@dataclass
class ImportReport:
    """Esito di un import: righe lette e tenute, date e scadenze, righe scartate per motivo."""
    product: str
    rows_read: int = 0
    rows_kept: int = 0
    dates: list[date] = field(default_factory=list)
    expiries: dict[date, int] = field(default_factory=dict)   # data -> numero di scadenze
    dropped: dict[str, int] = field(default_factory=dict)
    replaced: list[date] = field(default_factory=list)          # date già in cache sovrascritte
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        if not self.dates:
            return f"{self.product}: nessuna riga valida importata ({self.rows_read} lette)."
        ds = ", ".join(d.strftime("%d/%m/%Y") for d in self.dates)
        txt = (f"{self.product}: {self.rows_kept} righe su {self.rows_read} importate, {len(self.dates)} date ({ds}), "
               f"{max(self.expiries.values())} scadenze nella data più ricca.")
        if self.dropped:
            txt += " Scartate: " + ", ".join(f"{k} {v}" for k, v in self.dropped.items()) + "."
        if self.replaced:
            txt += " Date già presenti sostituite: " + ", ".join(d.strftime("%d/%m/%Y") for d in self.replaced) + "."
        if self.warnings:
            txt += " " + " ".join(self.warnings)
        return txt


# ---------------------------------------------------------------------------------------------- lettura e parsing
def _key(name) -> str:
    return re.sub(r"[\s._\-/()%]", "", str(name).lower())


def read_table(src, sheet: int | str = 0) -> pd.DataFrame:
    """Legge un CSV/TXT (separatore , ; o tab, rilevato da solo) o un file Excel da percorso, bytes o file aperto
    (anche l'oggetto caricato con st.file_uploader)."""
    name = str(getattr(src, "name", src) if not isinstance(src, (bytes, bytearray)) else "")
    if isinstance(src, pd.DataFrame):
        return src.copy()
    raw = src.read() if hasattr(src, "read") else (src if isinstance(src, (bytes, bytearray)) else
                                                   Path(src).read_bytes())
    if name.lower().endswith((".xlsx", ".xlsm", ".xls")) or raw[:2] == b"PK":
        return pd.read_excel(io.BytesIO(raw), sheet_name=sheet)
    text = raw.decode("utf-8-sig", errors="replace")
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    sep = max((";", "\t", ","), key=first.count)
    df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
    return df


def _rename(df: pd.DataFrame, spec: dict) -> pd.DataFrame:
    out = {}
    keys = {_key(c): c for c in df.columns}
    for norm, syns in spec.items():
        for s in syns:
            if s in keys and keys[s] not in out.values():
                out[norm] = keys[s]
                break
    return df[list(out.values())].rename(columns={v: k for k, v in out.items()})


def _num(s: pd.Series) -> pd.Series:
    """Numeri con punto o virgola decimale e separatori delle migliaia (1.234,5 / 1,234.5 / 1234,5)."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)

    def conv(x):
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return np.nan
        t = str(x).strip().replace(" ", "").replace(" ", "").replace("'", "")
        if t in ("", "-", "–", "n.d.", "nd", "na", "nan"):
            return np.nan
        if "," in t and "." in t:
            t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
        elif "," in t:   # una sola virgola = decimale (convenzione europea); più virgole = migliaia
            t = t.replace(",", ".") if t.count(",") == 1 else t.replace(",", "")
        try:
            return float(t)
        except ValueError:
            return np.nan
    return s.map(conv).astype(float)


def third_friday(year: int, month: int) -> date:
    d = date(year, month, 15)
    return d + timedelta(days=(4 - d.weekday()) % 7)


def _date_one(x, month_ok: bool = False) -> date | None:
    """Una data da stringa, numero o Timestamp. Con month_ok, un mese (aaaa-mm, Dec-27, 12/2027) diventa il terzo
    venerdì del mese."""
    if x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and not x.strip()):
        return None
    if isinstance(x, (pd.Timestamp, datetime)):
        return x.date()
    if isinstance(x, date):
        return x
    if isinstance(x, (int, float, np.integer, np.floating)):
        v = int(x)
        if 19000101 <= v <= 21001231:
            return datetime.strptime(str(v), "%Y%m%d").date()
        if 20000 < v < 80000:   # numero seriale di Excel
            return (datetime(1899, 12, 30) + timedelta(days=v)).date()
        return None
    t = str(x).strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%d/%m/%Y", "%d.%m.%Y", "%d-%m-%Y", "%Y/%m/%d", "%d/%m/%y", "%d-%b-%Y",
                "%d %b %Y", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(t, fmt).date()
        except ValueError:
            pass
    if month_ok:
        m = re.fullmatch(r"(\d{4})[-/](\d{1,2})", t) or None
        if m:
            return third_friday(int(m.group(1)), int(m.group(2)))
        m = re.fullmatch(r"(\d{1,2})[-/](\d{4})", t)
        if m:
            return third_friday(int(m.group(2)), int(m.group(1)))
        m = re.fullmatch(r"([A-Za-z]{3})[a-z]*[\s\-/]?(\d{2}|\d{4})", t)
        if m and m.group(1).lower() in _MONTHS:
            y = int(m.group(2))
            return third_friday(y + 2000 if y < 100 else y, _MONTHS[m.group(1).lower()])
    try:
        return pd.to_datetime(t, dayfirst=True).date()
    except (ValueError, TypeError):
        return None


def _cp(x) -> str | None:
    t = str(x).strip().upper()
    if t in ("C", "CALL", "CE", "1"):
        return "C"
    if t in ("P", "PUT", "PE", "2"):
        return "P"
    return None


def normalize_chain(raw: pd.DataFrame, busdate: date | str | None = None,
                    underlying_close: float | None = None, product: str = "") -> tuple[pd.DataFrame, ImportReport]:
    """Tabella grezza -> catena normalizzata (busdate, expiry, contract_type, cp, strike, settle, open_interest,
    volume, last, underlying_close) e report. Le righe non valide sono scartate e contate per motivo."""
    rep = ImportReport(product=product, rows_read=len(raw))
    df = _rename(raw, COLUMNS)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne obbligatorie mancanti: {', '.join(missing)}. Colonne trovate: "
                         f"{', '.join(map(str, raw.columns))}. Sinonimi accettati: "
                         + "; ".join(f"{c}: {', '.join(COLUMNS[c][:4])}" for c in REQUIRED))
    if "busdate" in df.columns:
        df["busdate"] = df["busdate"].map(_date_one)
        if busdate is not None:
            df["busdate"] = df["busdate"].fillna(_parse(_fmt(busdate)))
    elif busdate is not None:
        df["busdate"] = _parse(_fmt(busdate))
    else:
        raise ValueError("Data di business assente: aggiungere una colonna 'busdate' o passare busdate.")
    df["expiry"] = df["expiry"].map(lambda x: _date_one(x, month_ok=True))
    df["cp"] = df["cp"].map(_cp)
    for c in ("strike", "settle", "open_interest", "volume", "last", "underlying_close"):
        if c in df.columns:
            df[c] = _num(df[c])
    for c in ("open_interest", "volume", "last"):
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(0.0)
    if "contract_type" not in df.columns:
        df["contract_type"] = "M"
    df["contract_type"] = df["contract_type"].fillna("M").astype(str).str.strip().str.upper().replace("", "M")
    if underlying_close:
        df["underlying_close"] = float(underlying_close)
    elif "underlying_close" not in df.columns:
        df["underlying_close"] = np.nan

    def drop(mask, why):
        n = int(mask.sum())
        if n:
            rep.dropped[why] = rep.dropped.get(why, 0) + n
        return df[~mask]

    df = drop(df["busdate"].isna(), "data non leggibile")
    df = drop(df["expiry"].isna(), "scadenza non leggibile")
    df = drop(df["cp"].isna(), "tipo diverso da C/P")
    df = drop(~(df["strike"] > 0), "strike non valido")
    df = drop(df["settle"].isna() | (df["settle"] < 0), "settlement mancante o negativo")
    df = drop(df["expiry"] <= df["busdate"], "scadenza non successiva alla data")
    before = len(df)
    df = df.drop_duplicates(["busdate", "expiry", "contract_type", "cp", "strike"], keep="last")
    if len(df) < before:
        rep.dropped["duplicati"] = before - len(df)
    cols = ["busdate", "expiry", "contract_type", "cp", "strike", "settle", "open_interest", "volume", "last",
            "underlying_close"]
    df = df[cols].sort_values(["busdate", "expiry", "cp", "strike"]).reset_index(drop=True)
    rep.rows_kept = len(df)
    rep.dates = sorted(df["busdate"].unique())
    rep.expiries = {d: int(g["expiry"].nunique()) for d, g in df.groupby("busdate")}
    for d, g in df.groupby("busdate"):
        n_c, n_p = int((g["cp"] == "C").sum()), int((g["cp"] == "P").sum())
        if min(n_c, n_p) == 0:
            rep.warnings.append(f"{d:%d/%m/%Y}: solo {'call' if n_p == 0 else 'put'}, la parità put-call non è "
                                "applicabile.")
    return df, rep


# ---------------------------------------------------------------------------------------------- client
class FileClient:
    """Stessa interfaccia di EurexClient per un prodotto i cui dati arrivano da file importati.
    Niente rete: le date disponibili sono quelle importate in cache."""

    def __init__(self, product: Product | str, cache_dir: Path | str | None = None, offline: bool = True, **_):
        self.product = get_product(product) if isinstance(product, str) else product
        self.cache_dir = Path(cache_dir) if cache_dir else DEFAULT_CACHE
        self.offline = True   # nessun download: SpotStore e curve leggono solo dalla cache
        self.source_label = self.product.source_label

    def _pdir(self, busdate) -> Path:
        return self.cache_dir / self.product.code / _fmt(busdate)

    @staticmethod
    def is_provisional(cache_file: Path, today: date | None = None) -> bool:
        return False

    # ------------------------------------------------------------------ import
    def import_chain(self, src, busdate: date | str | None = None, underlying_close: float | None = None,
                     sheet: int | str = 0) -> ImportReport:
        """Importa uno o più giorni di settlement da file (vedi docstring del modulo). Una data già presente viene
        sostituita per intero."""
        df, rep = normalize_chain(read_table(src, sheet), busdate, underlying_close, self.product.code)
        for d, g in df.groupby("busdate"):
            p = self._pdir(d)
            if (p / CHAIN_FILE).exists():
                rep.replaced.append(d)
            p.mkdir(parents=True, exist_ok=True)
            g.drop(columns=["busdate", "underlying_close"]).to_csv(p / CHAIN_FILE, index=False)
            spot = g["underlying_close"].dropna()
            meta = self._meta(d)
            meta.update({"source": str(getattr(src, "name", src))[-200:] if not isinstance(src, (bytes, bytearray,
                                                                                                    pd.DataFrame))
                         else "", "imported": datetime.now().isoformat(timespec="seconds")})
            if not spot.empty:
                meta["underlying_close"] = float(spot.median())
            (p / META_FILE).write_text(json.dumps(meta, indent=1), encoding="utf-8")
        return rep

    def import_futures(self, src, kind: str = "index", busdate: date | str | None = None,
                       sheet: int | str = 0) -> int:
        """Importa i settlement dei future collegati (kind 'index' o 'dividend'): colonne expiry e settle (OI,
        volume facoltativi; busdate come colonna o argomento). Restituisce il numero di righe salvate."""
        code = self.product.index_futures_code if kind == "index" else self.product.div_futures_code
        if not code:
            raise ValueError(f"{self.product.code}: nessun future di tipo '{kind}' nel registro.")
        df = _rename(read_table(src, sheet), FUT_COLUMNS)
        if "expiry" not in df.columns or "settle" not in df.columns:
            raise ValueError("Servono almeno le colonne scadenza e settlement del future.")
        if "busdate" in df.columns:
            df["busdate"] = df["busdate"].map(_date_one)
        if busdate is not None:
            df["busdate"] = df.get("busdate", pd.Series(index=df.index, dtype=object)).fillna(_parse(_fmt(busdate)))
        if "busdate" not in df.columns:
            raise ValueError("Data di business assente: aggiungere una colonna 'busdate' o passare busdate.")
        df["expiry"] = df["expiry"].map(lambda x: _date_one(x, month_ok=True))
        df["settle"] = _num(df["settle"])
        for c in ("open_interest", "volume", "last"):
            df[c] = _num(df[c]).fillna(0.0) if c in df.columns else 0.0
        df = df.dropna(subset=["busdate", "expiry", "settle"])
        df = df[df["settle"] > 0]
        n = 0
        for d, g in df.groupby("busdate"):
            p = self._pdir(d)
            p.mkdir(parents=True, exist_ok=True)
            g = g.assign(contract_type="M").drop(columns=["busdate"]).sort_values("expiry")
            g.to_csv(p / f"futures_{code}.csv", index=False)
            n += len(g)
        return n

    def delete_date(self, busdate) -> None:
        """Toglie una data importata (catena, meta e future)."""
        p = self._pdir(busdate)
        for f in [p / CHAIN_FILE, p / META_FILE, *p.glob("futures_*.csv"), p / "quality.json"]:
            if f.exists():
                f.unlink()

    # ------------------------------------------------------------------ interfaccia comune
    def _meta(self, busdate) -> dict:
        f = self._pdir(busdate) / META_FILE
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def cached_dates(self) -> list[date]:
        root = self.cache_dir / self.product.code
        if not root.exists():
            return []
        out = []
        for p in root.iterdir():
            if p.is_dir() and (p / CHAIN_FILE).exists():
                try:
                    out.append(_parse(p.name))
                except ValueError:
                    pass
        return sorted(out, reverse=True)

    def trading_dates(self, refresh: bool = True) -> list[date]:
        return self.cached_dates()

    def latest_date(self) -> date:
        dates = self.cached_dates()
        if not dates:
            raise RuntimeError(f"Nessuna data importata per {self.product.code}: usare FileClient.import_chain "
                               "(o la sezione Mercato → Importa dati dell'app).")
        return dates[0]

    def futures_overview(self, product_id, code: str, busdate) -> tuple[pd.DataFrame, dict]:
        f = self._pdir(busdate) / f"futures_{code}.csv"
        df = pd.read_csv(f, parse_dates=["expiry"]) if f.exists() else pd.DataFrame()
        if not df.empty:
            df["expiry"] = df["expiry"].dt.date
            df = df.sort_values("expiry").reset_index(drop=True)
        close = self.underlying_close(busdate)
        return df, ({"underlyingClosingPrice": close} if close else {})

    def underlying_close(self, busdate) -> float | None:
        v = self._meta(busdate).get("underlying_close")
        return round(float(v), 4) if v else None

    def cached_underlying_closes(self) -> pd.Series:
        vals = {pd.Timestamp(d): self.underlying_close(d) for d in self.cached_dates()}
        return pd.Series({k: v for k, v in vals.items() if v}, dtype=float, name="close").sort_index()

    def snapshot(self, busdate: date | str | None = None) -> Snapshot:
        bd = _parse(_fmt(busdate)) if busdate is not None else self.latest_date()
        f = self._pdir(bd) / CHAIN_FILE
        if not f.exists():
            raise ValueError(f"Nessun dato importato per {self.product.code} alla data {bd}")
        ch = pd.read_csv(f, parse_dates=["expiry"], dtype={"contract_type": str, "cp": str})
        ch["expiry"] = ch["expiry"].dt.date
        ch = ch[ch["contract_type"].isin(self.product.contract_types)]
        # scadenze doppie (stessa data con più tipi): si tiene il primo tipo nell'ordine del prodotto
        order = {t: i for i, t in enumerate(self.product.contract_types)}
        first = ch.assign(_o=ch["contract_type"].map(order)).groupby("expiry")["_o"].transform("min")
        ch = ch[ch["contract_type"].map(order) == first]
        if ch.empty:
            raise ValueError(f"Catena vuota per {self.product.code} alla data {bd} (tipi {self.product.contract_types})")
        ch.insert(0, "busdate", bd)
        for c in ("open", "high", "low", "version"):
            ch[c] = 0.0
        ch = ch.sort_values(["expiry", "cp", "strike"]).reset_index(drop=True)
        g = ch.groupby(["expiry", "contract_type", "cp"])
        ov = (pd.concat({"oi": g["open_interest"].sum(), "vol": g["volume"].sum()}, axis=1).unstack("cp", fill_value=0.0))
        ov.columns = [f"{'call' if cp == 'C' else 'put'}_{'oi' if k == 'oi' else 'volume'}" for k, cp in ov.columns]
        for c in ("call_oi", "put_oi", "call_volume", "put_volume"):
            if c not in ov.columns:
                ov[c] = 0.0
        ov = ov.reset_index()[["expiry", "contract_type", "call_oi", "put_oi", "call_volume", "put_volume"]]
        return Snapshot(self.product, bd, ch, ov, self._meta(bd))

    def history(self, start: date | None = None, end: date | None = None, progress=None,
                with_futures: bool = True, days: int | str | None = None) -> dict[date, Snapshot]:
        """Snapshot delle date importate (non si scarica nulla): stesso taglio di EurexClient.history."""
        if days is None and (start is not None or end is not None):
            days = ALL_DATES
        n = resolve_history_days(days, self.product)
        dates = last_sessions([d for d in self.cached_dates()
                               if (start is None or d >= start) and (end is None or d <= end)], n)
        out = {}
        for i, d in enumerate(dates):
            try:
                out[d] = self.snapshot(d)
            except Exception as exc:
                log.warning("Snapshot %s non disponibile: %s", d, exc)
            if progress:
                progress(i + 1, len(dates), d)
        return out
