"""Test su dati sintetici con risultati noti (nessun accesso alla rete)."""
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from volsurf import black
from volsurf.analytics import density, exposures, localvol, stress, varswap
from volsurf.arbitrage import check_surface
from volsurf.data.eurex import expiry_time
from volsurf.diagnostics import arbitrage_cards
from volsurf.forwards import fit_forwards
from volsurf.history import compare
from volsurf.models.ssvi import ESSVISurface, SSVISurface, phi_power, ssvi_w
from volsurf.models.svi import SVISmile, svi_raw
from volsurf.quotes import build_iv_points
from volsurf.surface import SurfaceSettings, VolSurface

BD = date(2026, 12, 3)
EXPIRIES = [BD + timedelta(days=d) for d in (30, 91, 182, 365, 730, 1095, 1825)]
R, Q, S0 = 0.03, 0.035, 2500.0


def synthetic_chain(volfun, strikes=np.arange(1000, 4001, 50), tick=None):
    rows = []
    for e in EXPIRIES:
        T = expiry_time(BD, e)
        F = S0 * np.exp((R - Q) * T)
        DF = np.exp(-R * T)
        for K in strikes:
            sig = volfun(np.log(K / F), T)
            for cp in "CP":
                p = float(black.price(F, K, T, sig, DF, cp))
                if tick:
                    p = round(p / tick) * tick
                rows.append({"busdate": BD, "expiry": e, "contract_type": "M", "cp": cp, "strike": float(K),
                             "settle": p, "open_interest": 100.0, "volume": 0.0, "open": 0, "high": 0, "low": 0,
                             "last": 0, "version": 0})
    return pd.DataFrame(rows)


def flat(k, T):
    return 0.2


def build(volfun=flat, method="ssvi", **kw):
    ch = synthetic_chain(volfun)
    fw = fit_forwards(ch, BD, 0.1, S0)
    pts = build_iv_points(ch, fw, BD, 0.1, spot=S0)
    return VolSurface(pts, fw, BD, SurfaceSettings(method, **kw), S0), ch, fw, pts


# ---------------------------------------------------------------- Black-76
def test_black_roundtrip():
    F, T, DF = 2500.0, 1.3, 0.96
    K = np.array([1500, 2000, 2500, 3000, 3500.0])
    sig = np.array([0.35, 0.25, 0.18, 0.15, 0.17])
    for cp in "CP":
        p = black.price(F, K, T, sig, DF, cp)
        iv = black.implied_vol(p, F, K, T, DF, cp)
        np.testing.assert_allclose(iv, sig, atol=1e-8)


def test_black_put_call_parity_and_bounds():
    F, K, T, DF, s = 2500.0, 2300.0, 2.0, 0.94, 0.2
    c, p = black.price(F, K, T, s, DF, "C"), black.price(F, K, T, s, DF, "P")
    assert abs((c - p) - DF * (F - K)) < 1e-9
    assert np.isnan(black.implied_vol(DF * (F - K) * 0.5, F, K, T, DF, "C"))  # sotto l'intrinseco


# ---------------------------------------------------------------- forward
def test_forward_from_parity():
    ch = synthetic_chain(flat, tick=0.1)
    fw = fit_forwards(ch, BD, 0.1, S0)
    for _, r in fw.iterrows():
        T = r["T"]
        assert abs(r["F"] / (S0 * np.exp((R - Q) * T)) - 1) < 2e-4
        assert abs(r["DF"] - np.exp(-R * T)) < 2e-4
        assert abs(r["div_yield"] - Q) < 2e-3


# ---------------------------------------------------------------- modelli
def test_svi_recovers_params():
    p = dict(a=0.01, b=0.1, rho=-0.5, m=0.05, sigma=0.2)
    k = np.linspace(-0.8, 0.5, 30)
    T = 1.0
    iv = np.sqrt(svi_raw(k, **p) / T)
    m = SVISmile().fit(k, iv, T)
    assert m.fit_info["rmse_vol"] < 5e-4
    np.testing.assert_allclose(m.vol(k), iv, atol=1e-3)


def test_ssvi_recovers_surface():
    rho, eta, gamma = -0.6, 1.0, 0.4
    Ts = np.array([0.25, 0.5, 1.0, 2.0])
    thetas = 0.04 * Ts
    slices = []
    for T, th in zip(Ts, thetas):
        k = np.linspace(-0.6, 0.4, 21)
        w = ssvi_w(k, th, rho, phi_power(th, eta, gamma))
        slices.append({"T": T, "k": k, "iv": np.sqrt(w / T)})
    s = SSVISurface().fit(slices)
    assert s.fit_info["rmse_vol"] < 2e-3
    assert abs(s.rho - rho) < 0.05
    e = ESSVISurface().fit(slices)
    assert e.fit_info["rmse_vol"] < 2e-3


@pytest.mark.parametrize("method", ["linear", "pchip", "svi", "svi_af", "ssvi", "essvi"])
def test_flat_surface_reproduced(method):
    vs, *_ = build(flat, method)
    for T in (0.1, 0.5, 1.0, 3.0, 6.0):
        for k in (-0.3, 0.0, 0.2):
            assert abs(float(vs.vol_k(k, T)) - 0.2) < 2e-3, (method, T, k)
    q = vs.query(moneyness=0.9, tenor="18M")
    assert abs(q["iv"] - 0.2) < 2e-3


# ---------------------------------------------------------------- arbitraggio
def test_no_arbitrage_on_clean_surface():
    vs, *_ = build(lambda k, T: 0.2 - 0.1 * k, "essvi")
    rep = check_surface(vs)
    assert rep.summary["butterfly_n"] == 0 and rep.summary["calendar_n"] == 0
    cards = arbitrage_cards(rep, vs)
    assert cards[0].severity == "info" and "Superato" in cards[0].outcome


def _skew_decay(k, T):
    # smile con skew e convessità che si smorzano con T: SVI libero tende a incrociare le scadenze sulle ali
    return 0.2 - 0.25 * k / np.sqrt(1 + 4 * T) + 0.5 * k * k * np.exp(-T)


def test_svi_af_registered_and_default():
    from volsurf.models import METHODS
    assert "svi_af" in METHODS and METHODS["svi_af"].arbitrage_free
    assert METHODS["svi_af"].sequential and METHODS["svi_af"].envelope
    assert SurfaceSettings().method == "svi_af"


def test_svi_af_no_static_arbitrage():
    vs, *_ = build(_skew_decay, "svi_af")
    rep = check_surface(vs)
    assert rep.summary["butterfly_n"] == 0 and rep.summary["calendar_n"] == 0
    # aderenza: i vincoli costano al più 0.1 punti vol di RMSE rispetto a SVI libero, scadenza per scadenza
    free, *_ = build(_skew_decay, "svi")
    for a, b in zip(vs.slice_info, free.slice_info):
        assert a["rmse_vol"] <= b["rmse_vol"] + 1e-3
    # varianza totale non decrescente in T anche lontano dal quotato e oltre l'ultima scadenza
    k = np.linspace(-2.0, 1.5, 71)
    Ts = np.concatenate([vs.Ts, [vs.Ts[-1] + 1.0, vs.Ts[-1] + 5.0]])
    W = np.array([vs.total_var(k, np.full_like(k, T)) for T in Ts])
    assert np.all(np.diff(W, axis=0) >= -1e-10)


def test_long_end_adds_constant_forward_variance():
    vs, *_ = build(_skew_decay, "svi_af")
    k = np.linspace(-1.0, 0.6, 33)
    Tn = vs.Ts[-1]
    d1 = vs.total_var(k, np.full_like(k, Tn + 1.0)) - vs.total_var(k, np.full_like(k, Tn))
    d3 = vs.total_var(k, np.full_like(k, Tn + 3.0)) - vs.total_var(k, np.full_like(k, Tn))
    np.testing.assert_allclose(d1, d1[0], atol=1e-10)   # stesso incremento su tutti i k: w', w'' invariati
    np.testing.assert_allclose(d3, 3 * d1, rtol=1e-8)   # lineare in T (varianza forward ATM costante)
    assert d1[0] >= 0


def test_detects_injected_butterfly():
    # smile con un "dente" a k=0: densità negativa
    bump = lambda k, T: 0.2 + 0.08 * np.exp(-(k / 0.03) ** 2)
    vs, *_ = build(bump, "linear")
    rep = check_surface(vs)
    assert rep.summary["butterfly_n"] > 0
    bf = rep.butterfly
    assert (bf["moneyness"].between(0.9, 1.1)).any()
    card = arbitrage_cards(rep, vs)[0]
    assert card.severity in ("monitor", "block") and "Violato" in card.outcome


def test_detects_calendar():
    # vol molto più alta sulla scadenza breve -> varianza totale decrescente
    vs, *_ = build(lambda k, T: 0.6 if T < 0.1 else 0.15, "linear")
    rep = check_surface(vs)
    assert rep.summary["calendar_n"] > 0


# ---------------------------------------------------------------- variazioni
def test_compare_identity_and_shift():
    vsA, *_ = build(lambda k, T: 0.2 - 0.1 * k, "svi")
    res = compare(vsA, vsA)
    assert np.abs(res["delta_grid"].to_numpy()).max() < 1e-9
    vsB, *_ = build(lambda k, T: 0.21 - 0.1 * k, "svi")
    res = compare(vsA, vsB)
    np.testing.assert_allclose(res["delta_grid"].to_numpy(), 1.0, atol=0.05)
    assert np.abs(res["indicators"]["Δ skew 90-110 (pti)"]).max() < 0.05


# ---------------------------------------------------------------- analytics
def test_density_flat():
    vs, *_ = build(flat, "ssvi")
    T = 1.0
    d = density.rnd(vs, T, k_lo=-2.5, k_hi=2.0, n=2001)
    F = float(vs.curve.forward(T))
    m = density.moments(d, F)
    assert abs(m["massa"] - 1) < 2e-3
    assert abs(m["media S_T"] / F - 1) < 2e-3
    p = density.prob_level(vs, T, 2600)
    assert abs(p["P(S_T > L)"] - p["N(d2) senza smile"]) < 2e-3


def test_varswap_flat():
    vs, *_ = build(flat, "ssvi")
    kv = varswap.var_strike_surface(vs, 1.0)
    assert abs(np.sqrt(kv) - 0.2) < 2e-3


def test_localvol_flat():
    vs, *_ = build(flat, "ssvi")
    lv = localvol.local_vol_grid(vs, tenors=["6M", "1Y", "2Y"], mny=[0.9, 1.0, 1.1])
    np.testing.assert_allclose(lv["local"].to_numpy(), 20.0, atol=0.3)


def test_stress_parallel_equals_vega():
    vs, *_ = build(flat, "ssvi")
    res = stress.run(vs, stress.Scenario("p1", parallel=1.0), tenors=["1Y"], mny=[1.0])
    T = 1.0
    F = float(vs.curve.forward(T))
    DF = float(vs.curve.df(T))
    vega = black.greeks(F, F, T, 0.2, DF, "C")["vega"]
    assert abs(res["dcall"].iloc[0, 0] - vega) / vega < 0.01


def test_gex_manual():
    vs, ch, fw, pts = build(flat, "ssvi")
    small = ch[(ch["expiry"] == EXPIRIES[3]) & ch["strike"].isin([2400.0, 2600.0])].copy()
    small["open_interest"] = [10, 20, 30, 40]
    ex = exposures.compute(small, vs, BD, S0)
    T = expiry_time(BD, EXPIRIES[3])
    F = float(vs.curve.forward(T))
    DF = float(vs.curve.df(T))
    manual = 0.0
    for _, r in small.iterrows():
        g = black.greeks(F, r["strike"], T, float(vs.vol_k(np.log(r["strike"] / F), T)), DF, r["cp"])["gamma"]
        manual += g * r["open_interest"] * 10 * S0 ** 2 * 0.01
    assert abs(ex["gamma_cash_1pct"].sum() - manual) / manual < 1e-9


# ----------------------------------------------------------------------------- curve
def _flat_ecb(r):
    from volsurf.data.rates import RateCurve
    # Svensson con BETA1..3 = 0 -> curva piatta al livello BETA0 (in %)
    return RateCurve("EUR", "BCE AAA (Svensson)", "BCE AAA", BD, "svensson",
                     {"BETA0": r * 100, "BETA1": 0.0, "BETA2": 0.0, "BETA3": 0.0, "TAU1": 1.0, "TAU2": 5.0},
                     r, "€STR", BD)


def test_svensson_ecb_reference():
    from volsurf.data.rates import svensson
    # parametri BCE AAA (Svensson) del 03/12/2026; tasso spot 1Y pubblicato dalla BCE (SR_1Y): ~2.978%
    p = dict(b0=1.6232233106, b1=0.8977768445, b2=2.2101101462, b3=6.4256716433, t1=0.9576092742, t2=15.0503168433)
    assert svensson(1.0, **p) == pytest.approx(2.978, abs=0.01)
    assert svensson(1e-6, **p) == pytest.approx(p["b0"] + p["b1"], abs=1e-3)  # limite T->0 = b0+b1


def test_forward_with_external_df():
    ch = synthetic_chain(lambda k, T: 0.2)
    ecb = _flat_ecb(R)
    fw = fit_forwards(ch, BD, 0.1, S0, df_curve=ecb.df)
    for _, r in fw.iterrows():
        assert r["F"] == pytest.approx(S0 * np.exp((R - Q) * r["T"]), rel=1e-6)
        assert r["method"] == "pcp-df-esterno"
        assert r["div_yield"] == pytest.approx(Q, abs=1e-6)


def test_curves_flat_dividend_yield():
    from volsurf import curves
    ch = synthetic_chain(lambda k, T: 0.2)
    fw = fit_forwards(ch, BD, 0.1, S0)
    ecb = _flat_ecb(R)
    pil = curves.pillar_curves(fw, S0, ecb, ["6M", "1Y", "2Y", "4Y"])
    assert np.allclose(pil["tasso opzioni"], R, atol=1e-6)
    assert np.allclose(pil["div. yield"], Q, atol=1e-6)
    rt = curves.rates_table(fw, ecb)
    assert np.allclose(rt["spread opzioni − curva esterna (bp)"], 0, atol=1e-3)


def test_period_dividends_and_repo():
    """Forward costruiti con dividendi discreti noti: rapporto impliciti/future = 1 e repo = 0;
    con dividendi netti al 70% il rapporto è 0.7 e la quota netta implicita (repo = curva esterna) è 0.7."""
    from volsurf import curves
    exps = [date(2026, 12, 18), date(2027, 12, 17), date(2028, 12, 15), date(2029, 12, 21)]
    annual = {2026: 0.0, 2027: 120.0, 2028: 125.0, 2029: 130.0}
    divfut = pd.DataFrame({"expiry": exps, "settle": [annual[e.year] for e in exps], "contract_type": "F"})
    ecb = _flat_ecb(R)
    sched = curves.dividend_schedule(divfut, BD)
    t_div = np.array([expiry_time(BD, d) for d in sched["date"]])

    for net in (1.0, 0.7):
        rows = []
        for e in exps:
            T = expiry_time(BD, e)
            m = t_div <= T
            pv = float(np.sum(net * sched["dividend"].to_numpy()[m] * np.exp(-R * t_div[m])))
            rows.append({"expiry": e, "T": T, "F": (S0 - pv) * np.exp(R * T), "DF": np.exp(-R * T), "rate": R})
        fw = pd.DataFrame(rows)
        pdv = curves.period_dividends(fw, divfut, S0, ecb, BD).dropna(subset=["rapporto"])
        assert len(pdv) and np.allclose(pdv["rapporto"], net, atol=0.02)
        rp = curves.implied_repo(fw, S0, ecb, sched, BD, ratio=1.0)
        assert np.allclose(rp["quota netta implicita (repo = curva esterna)"].dropna(), net, atol=0.02)
        if net == 1.0:
            assert np.allclose(rp["spread repo b (bp)"], 0, atol=1.0)


# ----------------------------------------------------------------------------- sentiment
def _chain_oi(oi_fn, vol_fn=lambda k, T: 0.2, shift=0.0):
    ch = synthetic_chain(lambda k, T: vol_fn(k, T) + shift)
    ch["open_interest"] = [oi_fn(r.cp, r.strike, r.expiry) for r in ch.itertuples()]
    return ch


def test_sentiment_day_metrics():
    from volsurf.analytics import sentiment as se
    ch = _chain_oi(lambda cp, K, e: 300.0 if cp == "P" else 100.0)
    p = se.enrich(ch, BD, 0.1, S0)
    m = se.day_metrics(p, S0)
    assert m["PCR OI"] == pytest.approx(3.0)
    assert 0 < m["quota put OTM <95%"] < 1
    assert m["skew 3M 90-100 (pti)"] == pytest.approx(0.0, abs=1e-3)  # superficie piatta: skew nullo


def test_sentiment_flows_classification():
    from volsurf.analytics import sentiment as se
    e0, K0 = EXPIRIES[3], 2000.0
    base = lambda cp, K, e: 100.0
    pA = se.enrich(_chain_oi(base), BD, 0.1, S0)
    # B: +500 put 2000 con vol in aumento (acquisti), +800 call e put 3000 (sintetico)
    def oiB(cp, K, e):
        if e == e0 and K == K0 and cp == "P":
            return 600.0
        if e == e0 and K == 3000.0:
            return 900.0
        return 100.0
    pB = se.enrich(_chain_oi(oiB, shift=0.01), BD, 0.1, S0)
    fl = se.flows(pA, pB, S0, S0)
    put = fl[(fl["strike"] == K0) & (fl["cp"] == "P")].iloc[0]
    assert put["ΔOI"] == 500 and put["flusso"].startswith("long build-up")
    assert put["lettura"].startswith("ribassista")
    syn = fl[fl["strike"] == 3000.0]
    assert len(syn) == 2 and (syn["flusso"] == se.SYNTH).all()
    mon = se.monitor_table(pd.DataFrame({"PCR OI": [1.0, 2.0, 3.0]}))
    assert mon.loc[0, "percentile"] == pytest.approx(100 * 2 / 3 + 100 / 6)


def test_version_and_credits_in_reports():
    import re

    import volsurf
    from volsurf.diagnostics import to_html, to_markdown

    assert re.fullmatch(r"\d+\.\d+\.\d+", volsurf.__version__)
    md = to_markdown([], "t")
    ht = to_html([], "t")
    for txt in (md, ht):
        assert volsurf.app_label() in txt and volsurf.AUTHOR_URL in txt and volsurf.AUTHOR_NOTE in txt
    assert "<footer class='credits'>" in ht


# ----------------------------------------------------------------------------- multi-prodotto / multi-valuta
def test_contract_type_filter_and_dedup():
    from dataclasses import replace
    from volsurf.data.eurex import EurexClient
    from volsurf.products import get_product
    rows = [{"date": "20261211", "contractType": "W"}, {"date": "20261218", "contractType": "M"},
            {"date": "20261218", "contractType": "W"}, {"date": "20261230", "contractType": "E"}]
    only_m = EurexClient(get_product("OESX"), offline=True)._selected_rows({"dataRows": rows})
    assert [(r["date"], r["contractType"]) for r in only_m] == [("20261218", "M")]
    prod_mw = replace(get_product("OESX"), contract_types=("M", "W"))
    mw = EurexClient(prod_mw, offline=True)._selected_rows({"dataRows": rows})
    # la data duplicata tiene il tipo con priorità più alta (M), le settimanali si aggiungono
    assert [(r["date"], r["contractType"]) for r in mw] == [("20261211", "W"), ("20261218", "M")]


def test_provisional_cache_refresh_and_history_futures(tmp_path):
    import json
    import os
    from datetime import datetime, timedelta
    from volsurf.data.eurex import EurexClient
    from volsurf.products import get_product
    bd = date.today() - timedelta(days=3)
    f = tmp_path / "OESX" / bd.strftime("%Y%m%d") / "overview.json"
    f.parent.mkdir(parents=True)
    f.write_text(json.dumps({"dataRows": [{"v": "provvisorio"}]}), encoding="utf-8")
    same_day = datetime.combine(bd, datetime.min.time()).timestamp() + 20 * 3600   # scaricato la sera della busdate
    os.utime(f, (same_day, same_day))
    assert EurexClient.is_provisional(f)
    assert not EurexClient.is_provisional(f, today=bd)          # nel giorno stesso si usa la cache

    cl = EurexClient(get_product("OESX"), cache_dir=tmp_path)
    calls = []
    cl._fetch = lambda params, product_id=None: calls.append(params) or {"dataRows": [{"v": "definitivo"}]}
    assert cl._get({}, f)["dataRows"][0]["v"] == "definitivo"   # riscaricato una volta
    assert not EurexClient.is_provisional(f)
    assert cl._get({}, f)["dataRows"][0]["v"] == "definitivo" and len(calls) == 1   # poi solo cache

    # Eurex non ha più la data: si tiene il file in cache
    os.utime(f, (same_day, same_day))
    cl._fetch = lambda params, product_id=None: {"dataRows": []}
    assert cl._get({}, f)["dataRows"][0]["v"] == "definitivo" and not EurexClient.is_provisional(f)
    # in modalità offline non si prova a riscaricare
    os.utime(f, (same_day, same_day))
    off = EurexClient(get_product("OESX"), cache_dir=tmp_path, offline=True)
    assert off._get({}, f)["dataRows"][0]["v"] == "definitivo" and EurexClient.is_provisional(f)

    # history scarica anche i future collegati (indice e dividendi) delle stesse date
    got = []
    cl.trading_dates = lambda refresh=True: [bd]
    cl.snapshot = lambda d: "snap"
    cl.futures_overview = lambda pid, code, d: got.append((code, d))
    assert cl.history() == {bd: "snap"}
    assert got == [("FESX", bd), ("FEXD", bd)]
    got.clear(); cl.history(with_futures=False)
    assert got == []


def test_rate_curve_nodes_and_cache_roundtrip():
    from volsurf.data.rates import RateCurve
    # nodi CHF: SARON a T=0, tassi spot annuali convertiti in continui con ln(1+r)
    r1, r5 = np.log1p(0.0026), np.log1p(0.0049)
    rc = RateCurve("CHF", "Confederazione CHF", "Confederazione", BD, "nodes",
                   {"T": [0.0, 1.0, 5.0], "r": [-0.0004, r1, r5]}, -0.0004, "SARON", BD)
    assert float(rc.zero(0.5)) == pytest.approx((-0.0004 + r1) / 2)
    assert float(rc.zero(30.0)) == pytest.approx(r5)                     # piatto oltre l'ultimo nodo
    assert float(rc.df(0.05)) > 1.0       # tasso interpolato ancora negativo (SARON < 0): DF > 1 è legittimo
    back = RateCurve.from_json(rc.to_json())
    assert back == rc and back.has_curve
    on_only = RateCurve("CHF", "x", "x", None, "none", {}, 0.001, "SARON", BD)
    assert not on_only.has_curve
    with pytest.raises(ValueError):
        on_only.zero(1.0)


def test_discount_options_and_american_guard():
    from dataclasses import replace
    from volsurf import pipeline
    from volsurf.data.eurex import Snapshot
    from volsurf.products import get_product
    assert pipeline.discount_options("EUR") == {"pcp": "Implicito (parità put-call)",
                                                "curve": "Curva BCE AAA (Svensson)", "overnight": "€STR piatto"}
    assert pipeline.discount_options("CHF")["overnight"] == "SARON piatto"
    assert list(pipeline.discount_options("USD")) == ["pcp"]               # valuta senza fonte: solo implicito
    assert pipeline.DISCOUNT_ALIASES["ecb"] == "curve"
    ch = synthetic_chain(lambda k, T: 0.2)
    eu = Snapshot(get_product("OESX"), BD, ch, pd.DataFrame(), {})
    assert pipeline.prepare_prices(eu) is ch
    am = Snapshot(replace(get_product("OESX"), exercise="American", asset_class="equity"), BD, ch, pd.DataFrame(), {})
    with pytest.raises(NotImplementedError):
        pipeline.prepare_prices(am)


def test_product_specific_labels_and_references():
    from volsurf import curves, references
    from volsurf.data.rates import RateCurve
    rc = RateCurve("CHF", "Confederazione CHF", "Confederazione", BD, "nodes", {"T": [0.0, 5.0], "r": [0.0, 0.005]},
                   -0.0004, "SARON", BD)
    ext = curves.ExternalData(rates=rc, currency="CHF", index_futures_code="FSMI")
    df = pd.DataFrame(columns=["tasso curva esterna", "spread opzioni − overnight (bp)", "F future"])
    assert list(curves.relabel(df, ext).columns) == ["tasso Confederazione", "spread opzioni − SARON (bp)",
                                                     "F future (FSMI)"]
    k = references.keys("curve", "OSMI")
    assert "snb_spot" in k and "eurex_fsmd" in k and "ecb_yc" not in k and not any(x.startswith("@") for x in k)
    assert references.keys("dati") == ["eurex_oedv", "stoxx_sd3e", "black76", "jaeckel"]   # default OEDV


def test_load_market_rejects_client_of_other_product(tmp_path):
    from volsurf import pipeline
    from volsurf.data.eurex import EurexClient
    with pytest.raises(ValueError, match="OEDV"):
        pipeline.load_market("OESX", BD, client=EurexClient("OEDV", cache_dir=tmp_path, offline=True))
