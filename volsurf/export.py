"""Export della superficie per i pricer (CSV/JSON): griglia vol, parametri, curva forward/DF/dividendi."""
from __future__ import annotations

import io
import json
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd

from . import app_label
from .surface import DEFAULT_MONEYNESS, DEFAULT_TENORS


def surface_payload(vs, moneyness=None, tenors=None) -> dict:
    vol, stat, K, pil = vs.grid(moneyness, tenors, include_expiries=True)
    fw = vs.fwd.copy()
    fw["expiry"] = fw["expiry"].astype(str)
    if vs.core is not None:
        params = {k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in vs.core.params.items()}
    else:
        params = {str(e): m.params for e, m in zip(vs.expiries, vs.slices)}
    return {
        "meta": {"busdate": str(vs.busdate), "method": vs.settings.method, "method_label": vs.spec.label,
                 "wings": vs.settings.wings, "long_end": vs.settings.long_end,
                 "moneyness_base": vs.settings.moneyness_base, "spot": vs.spot,
                 "currency": getattr(vs, "currency", "EUR"), "multiplier": vs.multiplier,
                 "convention": "k=ln(K/F(T)), w=sigma^2*T, T=ACT/365F, Black-76",
                 "generated": datetime.now().isoformat(timespec="seconds"), "generator": app_label(),
                 "fit": vs.fit_info},
        "params": params,
        "forward_curve": fw.drop(columns=["outliers"], errors="ignore").to_dict("records"),
        "grid": {"maturities": pil.to_dict("records"), "moneyness": list(vol.columns),
                 "vol": vol.to_numpy().tolist(), "status": stat.to_numpy().tolist(), "strike": K.to_numpy().tolist()},
    }


def to_zip(vs, moneyness=None, tenors=None, report_html: str | None = None,
           extra_tables: dict | None = None) -> bytes:
    """extra_tables: {nome_file: DataFrame} aggiuntivi (es. curve tassi/forward/dividendi)."""
    vol, stat, K, pil = vs.grid(moneyness or DEFAULT_MONEYNESS, tenors or DEFAULT_TENORS)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("vol_grid.csv", vol.to_csv())
        z.writestr("status_grid.csv", stat.to_csv())
        z.writestr("strike_grid.csv", K.to_csv())
        z.writestr("forward_curve.csv", vs.fwd.drop(columns=["outliers"], errors="ignore").to_csv(index=False))
        z.writestr("params.csv", vs.params_table().to_csv(index=False))
        z.writestr("iv_points.csv", vs.points.to_csv(index=False))
        z.writestr("surface.json", json.dumps(surface_payload(vs, moneyness, tenors), default=str, indent=1))
        for name, t in (extra_tables or {}).items():
            if t is not None and len(t):
                z.writestr(name if name.endswith(".csv") else f"{name}.csv", t.to_csv(index=False))
        if report_html:
            z.writestr("report.html", report_html)
    return buf.getvalue()
