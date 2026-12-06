"""Schede descrittive (definizione, esito, interpretazione, gravità, azione) e report.

Ogni scheda è generata in modo deterministico da regole e soglie: nessun testo
"inventato", solo la lettura dei numeri calcolati.
"""
from __future__ import annotations

import html
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd

from volsurf import app_label, credits_html, credits_markdown

SEVERITY = {"info": "ℹ️ informativa", "monitor": "⚠️ da monitorare", "block": "⛔ bloccante per il pricing"}


@dataclass
class Card:
    title: str
    definition: str
    outcome: str
    interpretation: str = ""
    severity: str = "info"
    action: str = ""
    tables: dict = field(default_factory=dict)

    @property
    def severity_label(self):
        return SEVERITY[self.severity]

    def to_markdown(self) -> str:
        s = [f"### {self.title}", f"**Gravità:** {self.severity_label}", "", "**Definizione**", "",
             self.definition, "", "**Esito**", "", self.outcome]
        if self.interpretation:
            s += ["", "**Interpretazione**", "", self.interpretation]
        if self.action:
            s += ["", f"**Azione suggerita:** {self.action}"]
        for name, df in self.tables.items():
            if df is not None and len(df):
                s += ["", f"*{name}*", "", df.head(30).to_markdown(index=False, floatfmt=".4g")]
        return "\n".join(s)


# --------------------------------------------------------------------------- definizioni
DEF_BUTTERFLY = (
    "Arbitraggio **butterfly** (statico, per singola scadenza): la densità risk-neutral del sottostante "
    "deve essere non negativa, cioè il prezzo delle call è convesso nello strike, ∂²C/∂K² ≥ 0. In varianza "
    "totale w(k)=σ²T, k=ln(K/F), è equivalente alla condizione di Durrleman: "
    "g(k) = (1 − k·w′/(2w))² − (w′²/4)·(1/w + 1/4) + w″/2 ≥ 0. "
    "In prezzo: un butterfly C(K−h) − 2C(K) + C(K+h) deve valere ≥ 0.")
DEF_CALENDAR = (
    "Arbitraggio **calendar**: a moneyness forward fissata k, la varianza totale w(k,T) deve essere non "
    "decrescente in T, ovvero la varianza forward tra due scadenze (w₂−w₁)/(T₂−T₁) deve essere ≥ 0 "
    "(con dividendi proporzionali/forward moneyness è equivalente a calendar spread di prezzo non negativo).")
DEF_VERTICAL = ("Arbitraggio **vertical spread**: il prezzo delle call deve essere decrescente nello strike con "
                "pendenza compresa tra −DF e 0: −DF ≤ ∂C/∂K ≤ 0.")
DEF_LEE = ("**Formula dei momenti di Lee** (2004): per |k|→∞ la varianza totale cresce al più linearmente, con "
           "pendenza |∂w/∂k| ≤ 2; pendenze maggiori implicano momenti infiniti/prezzi incoerenti nelle ali.")
DEF_SMOOTH = ("**Smoothing**: il metodo scelto sostituisce i punti di mercato con una funzione liscia. Si misura "
              "quanto la superficie si discosta dai settlement (residui in vol e in prezzo) e come cambia la "
              "densità implicita (Breeden–Litzenberger, q(K)=1/DF·∂²C/∂K²) tra dati grezzi e superficie.")


def _zone_text(df):
    if df.empty or "zona" not in df:
        return ""
    z = df["zona"].value_counts()
    return ", ".join(f"{k}: {v}" for k, v in z.items())


def arbitrage_cards(rep, vs) -> list[Card]:
    s = rep.summary
    method = vs.spec.label
    wings = vs.settings.wings
    cards = []
    # ---------------- butterfly
    bf = rep.butterfly
    if bf.empty:
        out = f"Superato su {s['n_maturities']} maturità (griglia k ∈ [{s['k_range'][0]:.1f}; {s['k_range'][1]:.1f}])."
        sev, act, interp = "info", "", ("Densità implicita non negativa ovunque: la superficie è utilizzabile per "
                                        "prezzare digitali, barriere e payoff sensibili alla densità.")
    else:
        inside = s.get("butterfly_inside_n", 0)
        worst = bf.loc[bf["g"].idxmin()]
        out = (f"**Violato** in {len(bf)} punti ({_zone_text(bf)}). Caso peggiore: {worst['maturità']}, "
               f"moneyness {worst['moneyness']:.0%} (strike {worst['strike']:.0f}), g={worst['g']:.3g}, "
               f"butterfly da 50 punti = {worst['butterfly_pti']:.2f} punti ({worst['butterfly_cash']:.0f} {getattr(vs, 'currency', 'EUR')} per contratto).")
        mats = ", ".join(bf["maturità"].unique()[:8])
        cause_data = rep.summary.get("market_butterfly_n", 0) > 0
        interp = (f"Maturità coinvolte: {mats}. Una g(k) negativa significa densità negativa: un butterfly avrebbe "
                  "costo negativo (arbitraggio). ")
        if cause_data:
            interp += "Anche i settlement grezzi violano la convessità: la causa è (anche) **nei dati**. "
        else:
            interp += ("I settlement grezzi **non** violano la convessità: la violazione è introdotta dal **metodo** "
                       f"({method}, ali '{wings}'). ")
        if inside == 0:
            interp += ("Tutte le violazioni sono nelle zone estrapolate: tipico delle ali piatte, che creano un "
                       "'gomito' al bordo del quotato.")
        else:
            interp += (f"{inside} violazioni sono dentro l'intervallo quotato: il metodo oscilla tra i punti "
                       "(interpolatori cubici/polinomi).")
        interp += " Impatto: prezzi errati di digitali, barriere e opzioni molto OTM; vol locale non definita."
        sev = "block" if inside > 0 or worst["butterfly_cash"] < -5 else "monitor"
        act = ("Usare SVI senza arbitraggio (svi_af), SSVI o eSSVI, oppure le ali 'linear'/'model' al posto di 'flat'; "
               "escludere dalla calibrazione i punti isolati vicino al tick.")
    cards.append(Card("Arbitraggio butterfly (densità)", DEF_BUTTERFLY, out, interp, sev, act,
                      {"Violazioni butterfly": bf}))
    # ---------------- calendar
    cal = rep.calendar
    if cal.empty:
        out, sev, act = "Superato: la varianza totale cresce con la maturità per ogni moneyness.", "info", ""
        interp = ("Varianze forward non negative: coerente per prodotti forward-start, cliquet, autocallable "
                  "e per l'interpolazione in tempo.")
    else:
        inside = s.get("calendar_inside_n", 0)
        worst = cal.loc[cal["dw"].idxmin()]
        out = (f"**Violato** in {len(cal)} punti ({_zone_text(cal)}). Caso peggiore tra {worst['da']} e "
               f"{worst['a']} a moneyness {worst['moneyness']:.0%}: Δw={worst['dw']:.4f} "
               f"(varianza forward {worst['var_forward']:.4f}, vol {worst['dvol_pti']:+.1f} punti).")
        interp = ("Varianza forward negativa: un calendar spread avrebbe valore negativo. ")
        if rep.summary.get("market_calendar_n", 0) > 0:
            interp += "Anche i dati grezzi mostrano varianze totali decrescenti: causa (anche) nei settlement. "
        if inside == 0:
            interp += ("Le violazioni sono solo nelle zone estrapolate: le ali di scadenze diverse, estrapolate "
                       "in modo indipendente, si incrociano. ")
        interp += "Impatto: prodotti forward-start, cliquet e autocallable (sensibili alla struttura per scadenza)."
        sev = "block" if inside > 0 else "monitor"
        act = ("Usare SVI senza arbitraggio (svi_af) o un metodo di superficie (SSVI/eSSVI) con ali 'model'; per i metodi per scadenza limitarsi "
               "all'intervallo quotato.")
    cards.append(Card("Arbitraggio calendar (struttura per scadenza)", DEF_CALENDAR, out, interp, sev, act,
                      {"Violazioni calendar": cal}))
    # ---------------- vertical
    v = rep.vertical
    cards.append(Card("Vertical spread (monotonia)", DEF_VERTICAL,
                      "Superato." if v.empty else f"**Violato** in {len(v)} punti.",
                      "" if v.empty else "Prezzi call crescenti nello strike o pendenza < −DF: tipicamente "
                                         "causato da polinomi con ali esplosive.",
                      "info" if v.empty else "block",
                      "" if v.empty else "Cambiare metodo o politica sulle ali.", {"Violazioni vertical": v}))
    # ---------------- Lee
    wdf = rep.wings
    bad = wdf[~wdf["ok"]] if not wdf.empty else wdf
    cards.append(Card("Ali (formula di Lee)", DEF_LEE,
                      "Pendenze entro i limiti su tutte le maturità." if bad.empty else
                      f"**{len(bad)} ali** con pendenza > 2.",
                      "Ali coerenti: l'estrapolazione a strike lontani non genera prezzi incoerenti." if bad.empty
                      else "Ali troppo ripide: prezzi di opzioni molto OTM sovrastimati e momenti infiniti.",
                      "info" if bad.empty else "monitor", "" if bad.empty else "Usare ali 'linear' (pendenza limitata a 2).",
                      {"Pendenze delle ali": wdf}))
    return cards


def smoothing_card(vs) -> Card:
    r = vs.residuals()
    ev = r["err_vol"] * 100
    ep = r["err_price"]
    top = r.reindex(ev.abs().sort_values(ascending=False).index).head(8)
    top_tbl = pd.DataFrame({"scadenza": top["expiry"].astype(str), "strike": top["strike"], "cp": top["cp"],
                            "settle": top["settle"], "vol mercato %": top["iv"] * 100,
                            "vol modello %": top["model_iv"] * 100, "Δ vol (pti)": top["err_vol"] * 100,
                            "Δ prezzo (pti)": top["err_price"], "OI": top["open_interest"]})
    thr = 0.5
    n_out = int((ev.abs() > thr).sum())
    out = (f"Metodo **{vs.spec.label}**: {len(r)} punti calibrati; errore medio assoluto "
           f"{ev.abs().mean():.2f} punti di vol (RMSE {np.sqrt((ev ** 2).mean()):.2f}, max {ev.abs().max():.2f}); "
           f"in prezzo RMSE {np.sqrt((ep ** 2).mean()):.2f} punti indice "
           f"({np.sqrt((ep ** 2).mean()) * vs.multiplier:.0f} {getattr(vs, 'currency', 'EUR')}/contratto). "
           f"{n_out} punti si scostano più di {thr} punti di vol.")
    if ev.abs().max() < 0.05:
        interp = ("Il metodo **interpola** esattamente i settlement: nessuno smoothing, quindi eventuale rumore o "
                  "incoerenza dei dati passa intatto nella superficie (vedi controlli di arbitraggio).")
    else:
        worst = top.iloc[0]
        far = abs(worst["k"]) > 0.3
        interp = (f"Lo scostamento maggiore è a {worst['expiry']} strike {worst['strike']:.0f} "
                  f"({'ala profonda, vega bassa' if far else 'zona centrale'}): ")
        interp += ("nelle ali il peso (vega) è piccolo, quindi il fit privilegia la zona ATM dove l'errore di vol "
                   "pesa di più in prezzo." if far else
                   "uno scostamento in zona ATM indica che il metodo è troppo rigido per la forma dello smile.")
        if vs.spec.arbitrage_free:
            interp += " Il metodo rinuncia a parte dell'aderenza per garantire l'assenza di arbitraggio."
    sev = "info" if np.sqrt((ev ** 2).mean()) < 0.5 else ("monitor" if np.sqrt((ev ** 2).mean()) < 1.5 else "block")
    act = "" if sev == "info" else "Valutare un metodo più flessibile (SVI o SVI senza arbitraggio) o rivedere i filtri sui punti."
    return Card("Smoothing: scostamento dai dati", DEF_SMOOTH, out, interp, sev, act,
                {"Punti più spostati": top_tbl})


def surface_summary(vs, arb_rep=None, quality=None, density_ok: bool | None = None) -> Card:
    th = vs.pillars(["3M", "1Y", "3Y", "5Y"], include_expiries=False)
    atm = {r["label"]: float(vs.vol_k(0.0, r["T"])) for _, r in th.iterrows()}
    sk = {}
    for _, r in th.iterrows():
        v90 = float(vs.vol_k(np.log(0.9), r["T"]))
        v110 = float(vs.vol_k(np.log(1.1), r["T"]))
        v100 = atm[r["label"]]
        sk[r["label"]] = (v90 - v110, (v90 + v110) / 2 - v100)
    term = "crescente" if atm["5Y"] > atm["3M"] + 0.005 else ("decrescente" if atm["5Y"] < atm["3M"] - 0.005 else "piatta")
    lines = [
        f"**Livello**: vol ATM forward 3M {atm['3M']:.1%}, 1Y {atm['1Y']:.1%}, 3Y {atm['3Y']:.1%}, 5Y {atm['5Y']:.1%} "
        f"(struttura per scadenza {term}).",
        "**Skew** (vol 90% − vol 110%): " + ", ".join(f"{k} {v[0] * 100:.1f} pti" for k, v in sk.items()) +
        "; **curvatura** (butterfly 90/100/110): " + ", ".join(f"{k} {v[1] * 100:.2f} pti" for k, v in sk.items()) + ".",
    ]
    if sk["3M"][0] > sk["5Y"][0]:
        lines.append("Lo skew si appiattisce con la maturità (in varianza totale cresce più lentamente del livello), "
                     "comportamento tipico degli indici azionari.")
    f = vs.fwd
    if f["div_yield"].notna().any():
        lines.append(f"**Forward/dividendi**: dividend yield implicito tra {f['div_yield'].min():.2%} e "
                     f"{f['div_yield'].max():.2%}, tasso implicito tra {f['rate'].min():.2%} e {f['rate'].max():.2%}.")
    lines.append(f"**Qualità del fit**: RMSE {vs.fit_info['rmse_vol'] * 100:.2f} punti di vol su {vs.fit_info['n']} punti.")
    reasons, ok = [], True
    if arb_rep is not None:
        s = arb_rep.summary
        if s["butterfly_n"] or s["calendar_n"] or s["vertical_n"]:
            inside = s.get("butterfly_inside_n", 0) + s.get("calendar_inside_n", 0) + s["vertical_n"]
            if inside:
                ok = False
                reasons.append(f"{inside} violazioni di arbitraggio dentro l'area quotata")
            else:
                reasons.append(f"{s['butterfly_n'] + s['calendar_n']} violazioni solo nelle zone estrapolate")
        else:
            reasons.append("nessuna violazione di arbitraggio statico")
    if vs.fit_info["rmse_vol"] > 0.015:
        ok = False
        reasons.append("fit impreciso (RMSE > 1,5 punti di vol)")
    if quality is not None:
        sc = quality.status_counts
        if sc.get("scartato", 0):
            reasons.append(f"{sc['scartato']} scadenze scartate dal controllo qualità")
        if sc.get("con riserve", 0):
            reasons.append(f"{sc['con riserve']} scadenze con riserve")
    verdict = "✅ **adatta al pricing**" if ok and (arb_rep is None or not arb_rep.summary["butterfly_n"] + arb_rep.summary["calendar_n"]) \
        else ("🟡 **adatta con cautela**" if ok else "❌ **non adatta al pricing**")
    lines.append(f"**Giudizio**: {verdict} — " + "; ".join(reasons) + ".")
    sev = "info" if "✅" in verdict else ("monitor" if "🟡" in verdict else "block")
    return Card("Lettura della superficie", "Sintesi automatica di livello, skew, curvatura, struttura per scadenza, "
                "forward/dividendi, qualità del fit e consistenza; giudizio di utilizzabilità per il pricing.",
                "\n\n".join(lines), "", sev,
                "" if sev == "info" else "Vedi le schede di arbitraggio e smoothing per le azioni correttive.")


def generic_card(title, definition, explanation, severity="info", action="", tables=None) -> Card:
    return Card(title, definition, explanation, "", severity, action, tables or {})


# --------------------------------------------------------------------------- report
def to_markdown(cards: list[Card], title: str, meta: dict | None = None) -> str:
    s = [f"# {title}", f"_Generato con {app_label()} il {datetime.now():%d/%m/%Y %H:%M}_", ""]
    for k, v in (meta or {}).items():
        s.append(f"- **{k}**: {v}")
    s.append("")
    for c in cards:
        s += [c.to_markdown(), "", "---", ""]
    s.append(f"_{credits_markdown()}_")
    return "\n".join(s)


def to_html(cards: list[Card], title: str, meta: dict | None = None, extra_tables: dict | None = None) -> str:
    import markdown_it  # disponibile con jupyter/nbconvert

    md = markdown_it.MarkdownIt("commonmark").enable("table")
    body = [f"<h1>{html.escape(title)}</h1><p><em>Generato con {html.escape(app_label())} il {datetime.now():%d/%m/%Y %H:%M}</em></p><ul>"]
    for k, v in (meta or {}).items():
        body.append(f"<li><b>{html.escape(str(k))}</b>: {html.escape(str(v))}</li>")
    body.append("</ul>")
    for name, df in (extra_tables or {}).items():
        body.append(f"<h2>{html.escape(name)}</h2>" + df.to_html(float_format=lambda x: f"{x:.4g}", border=0))
    for c in cards:
        body.append(f"<section class='card sev-{c.severity}'><h2>{html.escape(c.title)}</h2>"
                    f"<p class='sev'>{c.severity_label}</p><h4>Definizione</h4>{md.render(c.definition)}"
                    f"<h4>Esito</h4>{md.render(c.outcome)}")
        if c.interpretation:
            body.append(f"<h4>Interpretazione</h4>{md.render(c.interpretation)}")
        if c.action:
            body.append(f"<p><b>Azione suggerita:</b> {html.escape(c.action)}</p>")
        for name, df in c.tables.items():
            if df is not None and len(df):
                body.append(f"<details><summary>{html.escape(name)} ({len(df)})</summary>"
                            + df.head(200).to_html(index=False, float_format=lambda x: f"{x:.4g}", border=0)
                            + "</details>")
        body.append("</section>")
    body.append(f"<footer class='credits'>{credits_html()}</footer>")
    css = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#222}"
           "table{border-collapse:collapse;font-size:12px}td,th{border-bottom:1px solid #ddd;padding:3px 6px;text-align:right}"
           ".card{border-left:5px solid #7aa;padding:.3em 1em;margin:1.2em 0;background:#fafafa}"
           ".sev-monitor{border-color:#e0a800}.sev-block{border-color:#c0392b}.sev{font-weight:600}"
           ".credits{margin-top:2.5em;padding-top:.8em;border-top:1px solid #e3e3e3;font-size:12px;color:#777}"
           ".credits a{color:inherit;text-decoration:underline;text-decoration-color:#bbb}")
    return f"<!DOCTYPE html><html lang='it'><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>{css}</style></head><body>{''.join(body)}</body></html>"
