"""Costruttori di grafici Plotly di ImplyVol (usati dall'app, dai notebook e da `volsurf.lite`).

Tema scuro di default (app); `set_theme("light")` per notebook e report su sfondo bianco.

Palette validata (skill dataviz, gradini per superficie scura): categorica in ordine fisso, sequenziale blu
(scuro = valori bassi, chiaro = valori alti), divergente blu↔rosso con punto medio grigio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
SEQ = [[0.0, "#0e3d7e"], [0.2, "#1757ac"], [0.4, "#2370cd"], [0.6, "#338ced"], [0.8, "#84b9f3"], [1.0, "#cce3fd"]]
DIV = [[0, "#1757ac"], [0.25, "#519ced"], [0.5, "#383838"], [0.75, "#eb6263"], [1, "#c62828"]]
STATUS = {"good": "#0aac23", "warning": "#fbb315", "critical": "#dc3c3d"}
INK, INK2 = "#e6e8eb", "#9c9c9c"
GRID, AXIS = "#262c36", "#474747"
CARD = "#161b22"
FONT = "Segoe UI, system-ui, -apple-system, sans-serif"
HOVER_BG, HOVER_BORDER, SCENE_BG, MESH, ISO = "#1f2630", "#3a4350", "rgba(22,27,34,0.55)", "rgba(230,232,235,0.16)",     "rgba(13,17,23,0.55)"

_DARK = dict(SERIES=SERIES, SEQ=SEQ, DIV=DIV, INK=INK, INK2=INK2, GRID=GRID, AXIS=AXIS, HOVER_BG=HOVER_BG,
             HOVER_BORDER=HOVER_BORDER, SCENE_BG=SCENE_BG, MESH=MESH, ISO=ISO, CARD=CARD)
_LIGHT = dict(SERIES=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
              SEQ=[[0.0, "#cce3fd"], [0.2, "#9dc8f7"], [0.4, "#6aabf1"], [0.6, "#338ced"], [0.8, "#1b64be"],
                   [1.0, "#0e3d7e"]],
              DIV=[[0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f4a3a3"], [1, "#c62828"]],
              INK="#191919", INK2="#666666", GRID="#e7e7e7", AXIS="#c2c2c2", HOVER_BG="#ffffff",
              HOVER_BORDER="#c2c2c2", SCENE_BG="rgba(249,249,249,0.9)", MESH="rgba(25,25,25,0.12)",
              ISO="rgba(255,255,255,0.6)", CARD="#ffffff")


def set_theme(name: str = "dark"):
    """'dark' per l'app (tema scuro), 'light' per notebook e report su sfondo bianco."""
    globals().update(_LIGHT if name == "light" else _DARK)


def _layout(fig, title=None, x=None, y=None, height=420):
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=INK), x=0, xanchor="left") if title else None,
        height=height, margin=dict(l=55, r=20, t=56 if title else 28, b=48),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", hovermode="closest",
        font=dict(family=FONT, color=INK2, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, font=dict(color=INK2), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=HOVER_BG, bordercolor=HOVER_BORDER, font=dict(color=INK, family=FONT)))
    fig.update_xaxes(title=x, gridcolor=GRID, zeroline=False, linecolor=AXIS, tickcolor=AXIS, title_font=dict(color=INK2))
    fig.update_yaxes(title=y, gridcolor=GRID, zeroline=False, linecolor=AXIS, tickcolor=AXIS, title_font=dict(color=INK2))
    return fig


def smile(vs, idx_list, x_mode="moneyness", show_excluded=True, base="forward"):
    """x_mode: 'moneyness' (K/F, oppure K/S se base='spot') o 'strike'."""
    fig = go.Figure()
    S = vs.spot if base == "spot" and vs.spot else None

    def xm(K, F_):
        if x_mode != "moneyness":
            return K
        return K / S * 100 if S else K / F_ * 100

    for n, i in enumerate(idx_list):
        col = SERIES[n % len(SERIES)]
        e, T, F = vs.expiries[i], vs.Ts[i], vs.Fs[i]
        k, v = vs.smile(i)
        xx = xm(F * np.exp(k), F)
        lab = e.strftime("%b-%y")
        fig.add_trace(go.Scatter(x=xx, y=v * 100, mode="lines", line=dict(color=col, width=2), name=f"{lab} modello",
                                 legendgroup=lab, hovertemplate="%{x:.1f}<br>vol %{y:.2f}%<extra>" + lab + "</extra>"))
        p = vs.points[vs.points["expiry"] == e]
        u = p[p["used"]]
        xu = xm(u["strike"], u["F"])
        fig.add_trace(go.Scatter(x=xu, y=u["iv"] * 100, mode="markers", name=f"{lab} mercato (OTM)", legendgroup=lab,
                                 marker=dict(color=col, size=8, line=dict(color=CARD, width=1.5)),
                                 customdata=np.c_[u["strike"], u["settle"], u["cp"], u["open_interest"]],
                                 hovertemplate="K %{customdata[0]:.0f} %{customdata[2]}<br>settle %{customdata[1]}"
                                               "<br>vol %{y:.2f}%<br>OI %{customdata[3]:.0f}<extra>" + lab + "</extra>"))
        if show_excluded:
            x_ = p[~p["used"] & p["iv"].notna()]
            xe = xm(x_["strike"], x_["F"])
            fig.add_trace(go.Scatter(x=xe, y=x_["iv"] * 100, mode="markers", name=f"{lab} esclusi", legendgroup=lab,
                                     marker=dict(color=col, size=8, symbol="x-thin", line=dict(color=col, width=1.5)),
                                     opacity=0.55, customdata=np.c_[x_["strike"], x_["reason"]],
                                     hovertemplate="K %{customdata[0]:.0f}<br>%{customdata[1]}<br>vol %{y:.2f}%<extra></extra>"))
    xl = ("moneyness K/S (%)" if S else "moneyness K/F (%)") if x_mode == "moneyness" else "strike (punti indice)"
    return _layout(fig, None, xl, "vol implicita (%)")


def residuals(res: pd.DataFrame):
    fig = go.Figure()
    for n, (e, g) in enumerate(res.groupby("expiry")):
        fig.add_trace(go.Scatter(x=g["moneyness"] * 100, y=g["err_vol"] * 100, mode="markers",
                                 marker=dict(size=8, color=SERIES[n % len(SERIES)]), name=e.strftime("%b-%y"),
                                 hovertemplate="%{x:.1f}%<br>errore %{y:.2f} pti<extra></extra>"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    return _layout(fig, None, "moneyness K/F (%)", "modello − mercato (punti vol)", 320)


def surface3d(vol: pd.DataFrame, pil: pd.DataFrame, mny, height=560):
    """Superficie 3D dalla matrice (righe = pillar, colonne = moneyness)."""
    return surface3d_pro(np.asarray(mny, float) * 100, pil["T"].to_numpy(), vol.to_numpy() * 100, height=height)


def surface3d_pro(x, y, z, points: pd.DataFrame | None = None, ztitle="vol implicita (%)", height=640,
                  camera="prospettiva", colorbar_title="vol %", log_T=False, diverging=False,
                  xtitle="moneyness K/F (%)"):
    """Superficie 3D con reticolo, curve di livello e punti di mercato sovrapposti.
    x: moneyness (%), y: maturity (anni), z[i, j] valore per y[i], x[j]. points: colonne x, y, z, label.
    La scala colori è tagliata al 2°–98° percentile, così le ali estreme non appiattiscono i colori."""
    yy = np.sqrt(y) if log_T else y
    zmin, zmax = float(np.nanmin(z)), float(np.nanmax(z))
    if diverging:
        m = float(np.nanpercentile(np.abs(z), 98)) or 1.0
        cmin, cmax, cs = -m, m, DIV
    else:
        cmin, cmax, cs = float(np.nanpercentile(z, 2)), float(np.nanpercentile(z, 98)), SEQ
    step = max(round((cmax - cmin) / 10, 1), 0.1)
    fig = go.Figure()
    fig.add_trace(go.Surface(
        x=x, y=yy, z=z, colorscale=cs, cmin=cmin, cmax=cmax, opacity=1.0, showscale=True,
        colorbar=dict(title=dict(text=colorbar_title, font=dict(color=INK2)), thickness=12, len=0.6, x=0.98,
                      tickfont=dict(color=INK2), outlinewidth=0),
        contours=dict(z=dict(show=True, color=ISO, width=1, start=cmin, end=cmax, size=step),
                      x=dict(show=True, color=MESH, width=1),
                      y=dict(show=True, color=MESH, width=1)),
        lighting=dict(ambient=0.7, diffuse=0.65, specular=0.18, roughness=0.75, fresnel=0.1),
        lightposition=dict(x=-1000, y=-2000, z=3000),
        customdata=np.broadcast_to(np.asarray(y, float)[:, None], z.shape)[..., None],
        hovertemplate="moneyness %{x:.1f}%<br>maturity %{customdata[0]:.2f} anni<br>"
                      + ztitle.split(" (")[0] + " %{z:.2f}<extra></extra>", name="superficie"))
    if points is not None and len(points):
        py = np.sqrt(points["y"]) if log_T else points["y"]
        fig.add_trace(go.Scatter3d(
            x=points["x"], y=py, z=points["z"], mode="markers", name="settlement di mercato (OTM)",
            marker=dict(size=2.6, color=INK, line=dict(width=0), opacity=0.9),
            customdata=np.c_[points["y"], points["label"] if "label" in points else [""] * len(points)],
            hovertemplate="mercato · %{customdata[1]}<br>moneyness %{x:.1f}%<br>vol %{z:.2f}%<extra></extra>"))
    eyes = {"prospettiva": dict(x=1.55, y=-1.35, z=0.62), "lato strike": dict(x=0.0, y=-2.2, z=0.25),
            "lato scadenze": dict(x=2.2, y=0.0, z=0.25), "dall'alto": dict(x=0.0, y=-0.05, z=2.3)}
    ax = dict(gridcolor=GRID, zerolinecolor=GRID, showbackground=True, backgroundcolor=SCENE_BG,
              color=INK2, title_font=dict(color=INK2, size=12), tickfont=dict(color=INK2, size=10), showspikes=False)
    yticks = {}
    if log_T:
        tv = [t for t in [1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7, 10] if y.min() - 1e-9 <= t <= y.max() + 1e-9]
        yticks = dict(tickvals=np.sqrt(tv), ticktext=[f"{t * 12:.0f}M" if t < 1 else f"{t:g}Y" for t in tv])
    pad = 0.04 * (zmax - zmin)
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=6, b=0), paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK2),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0)", font=dict(color=INK2)),
        hoverlabel=dict(bgcolor=HOVER_BG, bordercolor=HOVER_BORDER, font=dict(color=INK, family=FONT)),
        scene=dict(xaxis=dict(title=xtitle, **ax),
                   yaxis=dict(title="maturity", **ax, **yticks),
                   zaxis=dict(title=ztitle, range=[zmin - pad, zmax + pad], **ax),
                   aspectratio=dict(x=1.45, y=1.3, z=0.72),
                   camera=dict(eye=eyes.get(camera, eyes["prospettiva"]), center=dict(x=0, y=0, z=-0.12))))
    return fig


def term_structure(ind: pd.DataFrame, height=300):
    """Vol ATM / 90% / 110% per tenor (3 serie: slot categorici validati su tutte le coppie)."""
    fig = go.Figure()
    T = ind["T"]
    for n, (lab, col) in enumerate([("ATM", "atm"), ("90%", "v90"), ("110%", "v110")]):
        fig.add_trace(go.Scatter(x=T, y=ind[col] * 100, mode="lines+markers", name=f"vol {lab}",
                                 line=dict(color=SERIES[n], width=2), marker=dict(size=7),
                                 customdata=ind.index, hovertemplate="%{customdata}: %{y:.2f}%<extra>" + lab + "</extra>"))
    fig = _layout(fig, None, "maturity", "vol (%)", height)
    fig.update_xaxes(type="log", tickvals=[1 / 12, 0.25, 0.5, 1, 2, 3, 5, 7],
                     ticktext=["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y"])
    return fig


def skew_bars(ind: pd.DataFrame, height=260):
    fig = go.Figure(go.Bar(x=list(ind.index), y=ind["skew_90_110"] * 100, marker_color=SERIES[0],
                           marker_line_width=0, hovertemplate="%{x}: %{y:.2f} pti<extra>skew 90−110</extra>"))
    fig.update_traces(marker_cornerradius=4)
    return _layout(fig, None, None, "skew 90−110 (pti vol)", height)


def heatmap(df: pd.DataFrame, title=None, diverging=False, fmt=".1f", mask: pd.DataFrame | None = None,
            unit="%", height=None):
    z = df.to_numpy(dtype=float)
    text = np.vectorize(lambda v: "" if not np.isfinite(v) else format(v, fmt))(z)
    if mask is not None:
        text = np.where(mask.to_numpy(), np.char.add(text.astype(str), " ⚠"), text)
    kw = {}
    if diverging:
        m = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1
        kw = dict(colorscale=DIV, zmid=0, zmin=-m, zmax=m)
    else:
        kw = dict(colorscale=SEQ)
    fig = go.Figure(go.Heatmap(z=z, x=list(df.columns), y=list(df.index), text=text, texttemplate="%{text}",
                               textfont=dict(size=10), xgap=2, ygap=2,
                               colorbar=dict(title=unit, thickness=12, outlinewidth=0, tickfont=dict(color=INK2)),
                               hovertemplate="%{y} · %{x}<br>%{z:" + fmt + "}" + unit + "<extra></extra>", **kw))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, None, None, height or max(300, 26 * len(df) + 90))


def lines(df: pd.DataFrame, x, ycols, title=None, ylab=None, xlab=None, height=360, dash_cols=()):
    fig = go.Figure()
    for n, c in enumerate(ycols):
        fig.add_trace(go.Scatter(x=df[x], y=df[c], mode="lines+markers", name=c,
                                 line=dict(color=SERIES[n % len(SERIES)], width=2, dash="dash" if c in dash_cols else None),
                                 marker=dict(size=7)))
    return _layout(fig, title, xlab or x, ylab, height)


def bars(x, y, name=None, title=None, xlab=None, ylab=None, color=None, height=340, horizontal=False):
    color = color or SERIES[0]
    fig = go.Figure(go.Bar(x=y if horizontal else x, y=x if horizontal else y, name=name, marker_color=color,
                           orientation="h" if horizontal else "v"))
    return _layout(fig, title, xlab, ylab, height)


def grouped_bars(df: pd.DataFrame, cols, title=None, xlab=None, ylab=None, height=360):
    fig = go.Figure()
    for n, c in enumerate(cols):
        fig.add_trace(go.Bar(x=df.index.astype(str), y=df[c], name=c, marker_color=SERIES[n % len(SERIES)]))
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08)
    return _layout(fig, title, xlab, ylab, height)


def density(d: pd.DataFrame, raw: pd.DataFrame | None, spot=None, F=None):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["K"], y=d["density"], mode="lines", name="densità dalla superficie",
                             line=dict(color=SERIES[0], width=2)))
    if raw is not None and len(raw):
        fig.add_trace(go.Scatter(x=raw["K"], y=raw["density"], mode="markers", name="densità grezza (settlement)",
                                 marker=dict(color=SERIES[1], size=8)))
    if F:
        fig.add_vline(x=F, line=dict(color=INK2, dash="dot"), annotation_text="forward",
                      annotation_font_color=INK2)
    return _layout(fig, None, "indice a scadenza", "densità risk-neutral", 380)


# ------------------------------------------------------------------ sezione Investimento
def _hex_rgba(h, a):
    h = h.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def price_cone(mv: pd.DataFrame, spot=None, height=380):
    """Cono implicito dei prezzi: banda ±1σ lognormale per maturity attorno al forward."""
    fig = go.Figure()
    x = mv["T"]
    fig.add_trace(go.Scatter(x=x, y=mv["banda +1σ"], mode="lines", line=dict(color=SERIES[0], width=1.5),
                             name="+1σ", hovertemplate="%{y:,.0f}<extra>+1σ</extra>"))
    fig.add_trace(go.Scatter(x=x, y=mv["banda −1σ"], mode="lines", line=dict(color=SERIES[0], width=1.5),
                             fill="tonexty", fillcolor=_hex_rgba(SERIES[0], 0.16), name="−1σ",
                             hovertemplate="%{y:,.0f}<extra>−1σ</extra>"))
    fig.add_trace(go.Scatter(x=x, y=mv["forward"], mode="lines+markers", line=dict(color=SERIES[1], width=2),
                             marker=dict(size=6), name="forward", customdata=mv["tenor"],
                             hovertemplate="%{customdata}: %{y:,.0f}<extra>forward</extra>"))
    if spot:
        fig.add_hline(y=spot, line=dict(color=INK2, dash="dot"), annotation_text="spot", annotation_font_color=INK2)
    fig = _layout(fig, None, "maturity (anni)", "livello dell'indice", height)
    fig.update_xaxes(type="log", tickvals=[1 / 12, 0.25, 0.5, 1, 2, 3, 5], ticktext=["1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y"])
    return fig


def vol_cone(cc: pd.DataFrame, height=360):
    """Cono della vol realizzata (min–max e 25–75%) con la vol implicita ATM sullo stesso orizzonte."""
    fig = go.Figure()
    x = cc["finestra"]
    for lo, hi, a, nm in (("min %", "max %", 0.12, "realizzata min–max"), ("25% %", "75% %", 0.28, "realizzata 25–75%")):
        fig.add_trace(go.Scatter(x=x, y=cc[hi], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=cc[lo], mode="lines", line=dict(width=0), fill="tonexty",
                                 fillcolor=_hex_rgba(SERIES[0], a), name=nm, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=cc["realizzata attuale %"], mode="lines+markers", name="realizzata attuale",
                             line=dict(color=SERIES[0], width=2), marker=dict(size=7)))
    fig.add_trace(go.Scatter(x=x, y=cc["implicita ATM %"], mode="lines+markers", name="implicita ATM",
                             line=dict(color=SERIES[1], width=2), marker=dict(size=7)))
    return _layout(fig, None, "finestra / orizzonte", "vol (%)", height)


def density_lognormal(d: pd.DataFrame, F=None, spot=None, height=380):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d["K"], y=d["density"], mode="lines", name="risk-neutral (smile)",
                             line=dict(color=SERIES[0], width=2)))
    fig.add_trace(go.Scatter(x=d["K"], y=d["lognormale"], mode="lines", name="lognormale (vol ATM)",
                             line=dict(color=SERIES[1], width=2, dash="dash")))
    for x, lab, pos in ((F, "forward", "top right"), (spot, "spot", "top left")):
        if x:
            fig.add_vline(x=x, line=dict(color=INK2, dash="dot"), annotation_text=lab, annotation_font_color=INK2,
                          annotation_position=pos)
    lo = float(d.loc[d["density"] > d["density"].max() * 1e-3, "K"].min())
    hi = float(d.loc[d["density"] > d["density"].max() * 1e-3, "K"].max())
    fig = _layout(fig, None, "indice a scadenza", "densità", height)
    fig.update_xaxes(range=[lo, hi])
    return fig


def forward_vol_bars(fv: pd.DataFrame, height=340):
    """Vol forward tra scadenze quotate consecutive (asse a categorie: una scadenza per punto) e vol ATM; le gobbe
    segnalate come possibili eventi sono evidenziate."""
    x = pd.to_datetime(fv["a"]).dt.strftime("%b-%y")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=fv["vol forward %"], mode="lines+markers", name="vol forward tra scadenze",
                             line=dict(color=SERIES[0], width=2, shape="hv"), marker=dict(size=6),
                             customdata=fv["da"], hovertemplate="%{customdata} → %{x}: %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=fv["vol ATM %"], mode="lines", name="vol ATM a scadenza",
                             line=dict(color=SERIES[1], width=2)))
    ev = fv["evento?"].to_numpy()
    if ev.any():
        fig.add_trace(go.Scatter(x=x[ev], y=fv.loc[ev, "vol forward %"], mode="markers", name="gobba (possibile evento)",
                                 marker=dict(color=STATUS["warning"], size=13, symbol="diamond",
                                             line=dict(color=INK, width=1))))
    fig = _layout(fig, None, "scadenza finale dell'intervallo", "vol (%)", height)
    fig.update_xaxes(type="category")
    return fig


# ------------------------------------------------------------------ strategy builder
def payoff(prof: pd.DataFrame, ref=None, breakevens=(), ccy="EUR", horizon_label="oggi", height=420):
    """P&L della strategia a scadenza (linea piena) e all'orizzonte (tratteggio), con zero, riferimento e
    breakeven. prof: colonne indice, 'a scadenza' ed eventualmente 'orizzonte' (da strategy.profiles)."""
    fig = go.Figure()
    y = prof["a scadenza"]
    fig.add_trace(go.Scatter(x=prof["indice"], y=y.where(y >= 0), mode="lines", line=dict(width=0),
                             fill="tozeroy", fillcolor=_hex_rgba(STATUS["good"], 0.12), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=prof["indice"], y=y.where(y <= 0), mode="lines", line=dict(width=0),
                             fill="tozeroy", fillcolor=_hex_rgba(STATUS["critical"], 0.10), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=prof["indice"], y=y, mode="lines", name="a scadenza",
                             line=dict(color=SERIES[0], width=2.5),
                             hovertemplate="indice %{x:,.0f}: %{y:,.0f} " + ccy + "<extra>a scadenza</extra>"))
    if "orizzonte" in prof:
        fig.add_trace(go.Scatter(x=prof["indice"], y=prof["orizzonte"], mode="lines", name=horizon_label,
                                 line=dict(color=SERIES[1], width=2, dash="dash"),
                                 hovertemplate="indice %{x:,.0f}: %{y:,.0f} " + ccy + "<extra>" + horizon_label
                                               + "</extra>"))
    fig.add_hline(y=0, line=dict(color=AXIS, width=1))
    if ref:
        fig.add_vline(x=ref, line=dict(color=INK2, dash="dot"), annotation_text="spot",
                      annotation_font_color=INK2, annotation_position="top left")
    for b in breakevens:
        if prof["indice"].min() <= b <= prof["indice"].max():
            fig.add_vline(x=b, line=dict(color=INK2, dash="dash", width=1), annotation_text=f"BE {b:,.0f}",
                          annotation_font_color=INK2, annotation_position="bottom right")
    return _layout(fig, None, "indice", f"P&L ({ccy})", height)
