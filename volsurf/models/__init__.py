"""Registro dei metodi di costruzione dello smile/superficie, in ordine di complessità."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .interp import InterpSmile
from .poly import PolySmile
from .sabr import SABRSmile
from .ssvi import ESSVISurface, SSVISurface
from .svi import SVISmile


def _svi_af() -> SVISmile:
    """SVI senza arbitraggio: griglia butterfly fitta con margine; il vincolo di calendar verso la scadenza
    precedente lo passa VolSurface (sequential), l'inviluppo crescente in T lo applica VolSurface (envelope)."""
    m = SVISmile(grid_points=161, g_margin=1e-3)
    m.name = "svi_af"
    m.description = ("SVI raw per scadenza calibrata in sequenza dalla più breve alla più lunga (Gatheral-Jacquier "
                     "2014, §5). Vincoli: butterfly (g di Durrleman ≥ 0.001 su 161 punti), ali di Lee, calendar "
                     "w(k) ≥ w_prev(k) dove almeno una delle due scadenze ha dati. Sulle ali dove entrambe "
                     "estrapolano il calendar è garantito dall'inviluppo crescente in T, w~_i = max(w_i, w~_{i-1}), "
                     "che non introduce arbitraggio butterfly.")
    return m


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    level: int                  # 1 = più semplice
    kind: str                   # "slice" (per scadenza) | "surface" (globale)
    factory: Callable
    arbitrage_free: bool
    summary: str
    sequential: bool = False    # "slice" calibrate in ordine di scadenza, ognuna vincolata alle vicine
    envelope: bool = False      # inviluppo crescente in T della varianza totale (riparazione del calendar)


METHODS: dict[str, MethodSpec] = {m.key: m for m in [
    MethodSpec("linear", "1a · Interpolazione lineare", 1, "slice", lambda: InterpSmile("linear"), False,
               "Unisce i punti di mercato con segmenti: esatto sui dati, angoloso, nessuna garanzia di non-arbitraggio."),
    MethodSpec("pchip", "1b · Cubica monotona (PCHIP)", 1, "slice", lambda: InterpSmile("pchip"), False,
               "Interpolazione cubica a tratti senza oscillazioni: liscia ed esatta sui dati."),
    MethodSpec("cubic", "1c · Spline cubica naturale", 1, "slice", lambda: InterpSmile("cubic"), False,
               "Massima regolarità (C2) ma può oscillare tra i punti e creare arbitraggi."),
    MethodSpec("smoothing", "1d · Spline di smoothing", 2, "slice", lambda: InterpSmile("smoothing"), False,
               "Spline pesata che liscia il rumore (tolleranza ~0.25 punti di vol) invece di interpolare."),
    MethodSpec("poly2", "2a · Polinomio quadratico", 2, "slice", lambda: PolySmile(2), False,
               "Livello + skew + curvatura: la parametrizzazione 'da desk' più diffusa."),
    MethodSpec("poly3", "2b · Polinomio cubico", 2, "slice", lambda: PolySmile(3), False,
               "Aggiunge asimmetria della curvatura; più flessibile ma meno stabile sulle ali."),
    MethodSpec("sabr", "3 · SABR (β=1)", 3, "slice", lambda: SABRSmile(1.0), False,
               "Modello stocastico di Hagan: alpha, rho, nu interpretabili; da verificare l'arbitraggio sulle ali."),
    MethodSpec("svi", "4 · SVI raw (vincolato)", 4, "slice", lambda: SVISmile(), True,
               "Standard di mercato equity: 5 parametri per scadenza, ali lineari (Lee), vincoli butterfly."),
    MethodSpec("svi_af", "4b · SVI senza arbitraggio", 4, "slice", _svi_af, True,
               "SVI per scadenza calibrata in sequenza (Gatheral-Jacquier 2014, §5) con vincolo di calendar verso la "
               "scadenza precedente dove ci sono dati e inviluppo crescente in T sulle ali: aderenza di SVI, "
               "nessun arbitraggio statico.", sequential=True, envelope=True),
    MethodSpec("ssvi", "5a · SSVI (superficie)", 5, "surface", lambda: SSVISurface(), True,
               "Parametrizzazione globale priva di arbitraggio statico (butterfly + calendar) per costruzione."),
    MethodSpec("essvi", "5b · eSSVI (parametri per scadenza)", 5, "surface", lambda: ESSVISurface(), True,
               "SSVI estesa (Hendriks-Martini): theta, rho, psi per scadenza con vincoli di non-arbitraggio; precisione da SVI, coerenza da SSVI."),
]}

__all__ = ["METHODS", "MethodSpec", "InterpSmile", "PolySmile", "SABRSmile", "SVISmile", "SSVISurface", "ESSVISurface"]
