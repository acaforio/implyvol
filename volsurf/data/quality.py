"""Controlli di qualità sui dati importati (a ogni download).

Esito per scadenza: "pulito" / "con riserve" / "scartato", con l'elenco dei problemi.
Il log viene scritto in data/cache/<CODE>/<busdate>/quality.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

DEFINITION = """**Qualità dei dati all'import.** Prima di costruire la superficie si verifica che i prezzi di
settlement scaricati siano completi e coerenti:
- *completezza*: scadenze presenti rispetto al giorno precedente, strike con call **e** put, numero minimo di strike;
- *settlement stantii*: prezzi identici per N giorni consecutivi (tipico di strike/scadenze senza aggiornamento del modello);
- *data*: la data di business deve essere un giorno lavorativo pubblicato dalla borsa;
- *vincoli di prezzo*: prezzo ≥ valore intrinseco scontato e ≤ limite superiore (DF·F per le call, DF·K per le put);
  prezzi vicini al tick (0,1 punti) hanno vol implicita poco affidabile;
- *parità put-call*: residui della regressione C−P = DF·(F−K) oltre 3 tick = prezzi incoerenti tra call e put;
- *versioni*: `versionNumber` > 0 indica settlement rettificati;
- *dividendi impliciti*: il valore attuale cumulato dei dividendi (S − DF·F) deve crescere con la scadenza (tolleranza
  4·10⁻⁴ del forward, circa 1 punto su OEDV); non si applica agli indici total return (es. DAX)."""


@dataclass
class QualityReport:
    busdate: date
    by_expiry: pd.DataFrame
    issues: pd.DataFrame
    global_issues: list = field(default_factory=list)

    @property
    def status_counts(self) -> dict:
        return self.by_expiry["esito"].value_counts().to_dict()

    def to_json(self) -> str:
        return json.dumps({
            "busdate": str(self.busdate),
            "by_expiry": self.by_expiry.astype(str).to_dict("records"),
            "issues": self.issues.astype(str).to_dict("records"),
            "global_issues": self.global_issues,
        }, ensure_ascii=False, indent=1)


def check_import(snapshot, fwd: pd.DataFrame, points: pd.DataFrame, tick: float = 0.1,
                 history: dict | None = None, stale_days: int = 3, min_strikes: int = 7) -> QualityReport:
    chain = snapshot.chain
    bd = snapshot.busdate
    issues = []
    glob = []
    if bd.weekday() >= 5:
        glob.append(f"La data {bd} è un fine settimana: verificare la data di business.")
    fw = fwd.set_index("expiry")

    # scadenze mancanti rispetto alla data precedente (non ancora scadute)
    prev_snap = None
    if history:
        prev_dates = sorted(d for d in history if d < bd)
        if prev_dates:
            prev_snap = history[prev_dates[-1]]
            missing = [e for e in prev_snap.expiries if e > bd and e not in snapshot.expiries]
            for e in missing:
                glob.append(f"Scadenza {e} presente il {prev_dates[-1]} ma assente oggi.")

    # settlement stantii: invariati per stale_days giorni
    stale = pd.Series(0, index=pd.MultiIndex.from_frame(chain[["expiry", "cp", "strike"]]))
    if history:
        prev = sorted((d for d in history if d < bd), reverse=True)[:stale_days]
        if len(prev) == stale_days:
            cur = chain.set_index(["expiry", "cp", "strike"])["settle"]
            same = pd.Series(True, index=cur.index)
            for d in prev:
                old = history[d].chain.set_index(["expiry", "cp", "strike"])["settle"].reindex(cur.index)
                same &= np.isclose(old, cur) & old.notna()
            stale = same.astype(int)

    rows = []
    for e, g in chain.groupby("expiry"):
        F = fw.loc[e, "F"] if e in fw.index else np.nan
        DF = fw.loc[e, "DF"] if e in fw.index else np.nan
        piv = g.pivot_table(index="strike", columns="cp", values="settle", aggfunc="first")
        n_str = len(piv)
        both = int(piv.dropna().shape[0]) if {"C", "P"} <= set(piv.columns) else 0
        one_side = n_str - both
        if n_str < min_strikes:
            issues.append((e, "completezza", f"solo {n_str} strike (minimo contrattuale {min_strikes})"))
        if one_side:
            issues.append((e, "completezza", f"{one_side} strike con un solo lato (call o put)"))
        # vincoli di prezzo
        w = np.where(g["cp"] == "C", 1.0, -1.0)
        intrinsic = DF * np.maximum(w * (F - g["strike"]), 0)
        upper = np.where(w > 0, DF * F, DF * g["strike"])
        below = int(((g["settle"] < intrinsic - tick) & (g["settle"] > 0)).sum())
        above = int((g["settle"] > upper + tick).sum())
        near_tick = int(((g["settle"] > 0) & (g["settle"] <= 2 * tick)).sum())
        zero = int((g["settle"] <= 0).sum())
        if below:
            issues.append((e, "vincoli di prezzo", f"{below} prezzi sotto il valore intrinseco scontato"))
        if above:
            issues.append((e, "vincoli di prezzo", f"{above} prezzi sopra il limite superiore"))
        if near_tick:
            issues.append((e, "tick", f"{near_tick} prezzi ≤ 2 tick (vol implicita poco affidabile)"))
        # parità put-call
        if e in fw.index:
            r = fw.loc[e]
            if r["method"] == "interp":
                issues.append((e, "parità put-call", "forward non stimabile: interpolato dalle scadenze vicine"))
            elif r["max_abs_resid"] > 3 * tick:
                issues.append((e, "parità put-call", f"residuo massimo {r['max_abs_resid']:.2f} punti (> 3 tick)"))
            if r["outliers"]:
                issues.append((e, "parità put-call", f"strike esclusi dalla regressione: {r['outliers']}"))
            if r["method"] == "pcp-fixed-df":
                issues.append((e, "parità put-call", "DF anomalo: ricalcolato dal tasso interpolato"))
        ver = int((g["version"] > 0).sum())
        if ver:
            issues.append((e, "versioni", f"{ver} settlement rettificati (versionNumber > 0)"))
        n_stale = int(stale.loc[e].sum()) if e in stale.index.get_level_values(0) else 0
        if n_stale:
            issues.append((e, "stantii", f"{n_stale} prezzi invariati negli ultimi {stale_days} giorni"))
        oi = g["open_interest"].sum()
        vol = g["volume"].sum()
        pts = points[(points["expiry"] == e) & points["used"]]
        n_used = len(pts)
        if n_used < 3:
            esito = "scartato"
        elif any(i[0] == e and i[1] in ("parità put-call", "vincoli di prezzo", "completezza") for i in issues):
            esito = "con riserve"
        else:
            esito = "pulito"
        rows.append({"expiry": e, "strike": n_str, "strike C+P": both, "punti IV usati": n_used,
                     "OI totale": oi, "volume": vol, "zero": zero, "≤2 tick": near_tick,
                     "stantii": n_stale, "esito": esito})

    # dividendi impliciti non monotoni (soglia relativa al livello: 4e-4·F ≈ 1 punto su OEDV, ≈ 10 sul DAX);
    # non si applica agli indici total return, dove i dividendi sono reinvestiti e S − DF·F segue il repo
    total_return = bool(getattr(getattr(snapshot, "product", None), "is_total_return", False))
    if "div_pv" in fwd and fwd["div_pv"].notna().all() and not total_return:
        f = fwd.sort_values("T")
        d = f["div_pv"].diff()
        for (_, r), dd in zip(f.iterrows(), d):
            if pd.notna(dd) and dd < -max(1.0, 4e-4 * float(r["F"])):
                issues.append((r["expiry"], "dividendi impliciti",
                               f"PV dividendi in calo di {dd:.1f} punti rispetto alla scadenza precedente "
                               "(dividendo implicito negativo nel periodo)"))
                be = pd.DataFrame(rows)
                idx = be.index[be["expiry"] == r["expiry"]]
                for i in idx:
                    if rows[i]["esito"] == "pulito":
                        rows[i]["esito"] = "con riserve"

    rep = QualityReport(bd, pd.DataFrame(rows), pd.DataFrame(issues, columns=["expiry", "controllo", "dettaglio"]), glob)
    return rep


def save_report(rep: QualityReport, client) -> None:
    p = client.cache_dir / client.product.code / rep.busdate.strftime("%Y%m%d") / "quality.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(rep.to_json(), encoding="utf-8")


def explain(rep: QualityReport, exchange: str = "Eurex") -> str:
    c = rep.status_counts
    n = len(rep.by_expiry)
    lines = [f"Su {n} scadenze: **{c.get('pulito', 0)} pulite**, **{c.get('con riserve', 0)} con riserve**, "
             f"**{c.get('scartato', 0)} scartate**."]
    if rep.global_issues:
        lines.append("Problemi generali: " + "; ".join(rep.global_issues))
    if not rep.issues.empty:
        top = rep.issues["controllo"].value_counts()
        lines.append("Segnalazioni per tipo: " + ", ".join(f"{k} ({v})" for k, v in top.items()) + ".")
        if "dividendi impliciti" in top:
            lines.append("Un PV dei dividendi che **cala** tra due scadenze implica un dividendo negativo: di solito "
                         f"indica che {exchange} ha settlato una scadenza (spesso quella di giugno, meno liquida) con "
                         "ipotesi di dividendo non allineate. La vol implicita di quella scadenza resta corretta "
                         "rispetto al **suo** forward, ma per un pricer di strutturati conviene usare una curva "
                         "dividendi lisciata.")
        if "tick" in top:
            lines.append("I prezzi a ridosso del tick sono esclusi dalla calibrazione: un errore di 0,05 punti "
                         "su un prezzo di 0,2 è un errore del 25%.")
    else:
        lines.append("Nessuna anomalia rilevata: i settlement sono coerenti tra call e put e con i limiti di prezzo.")
    lines.append(f"Nota: i settlement di strike non scambiati sono calcolati da {exchange} con il proprio modello"
                 f"{' (Black-76)' if exchange == 'Eurex' else ''}: sono coerenti ma riflettono le ipotesi di "
                 f"{exchange}, non transazioni.")
    return "\n\n".join(lines)
