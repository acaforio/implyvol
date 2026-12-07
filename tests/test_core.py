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


def test_history_days_window_and_minimum(tmp_path):
    from dataclasses import replace
    from datetime import timedelta
    from volsurf.data import eurex
    from volsurf.data.eurex import (ALL_DATES, DEFAULT_HISTORY_DAYS, MIN_HISTORY_DAYS, EurexClient,
                                    last_sessions, resolve_history_days)
    from volsurf.products import get_product
    prod = get_product("OESX")
    assert DEFAULT_HISTORY_DAYS == 5 and MIN_HISTORY_DAYS == 3
    assert resolve_history_days(None, prod) == 5
    assert resolve_history_days(None, replace(prod, history_days=8)) == 8      # valore per prodotto
    assert resolve_history_days(4, prod) == 4 and resolve_history_days("6") == 6
    assert resolve_history_days(ALL_DATES) is None and resolve_history_days("ALL") is None
    for bad in (2, "1", 0):
        with pytest.raises(ValueError):
            resolve_history_days(bad, prod)

    days = [BD - timedelta(days=i) for i in range(12)]
    assert last_sessions(days, 3) == sorted(days)[-3:]
    assert last_sessions(days + days[:2], None) == sorted(days)               # tutte, senza duplicati

    cl = EurexClient(prod, cache_dir=tmp_path, offline=True)
    cl.trading_dates = lambda refresh=True: sorted(days, reverse=True)
    seen = []
    cl.snapshot = lambda d: seen.append(d) or "snap"
    assert list(cl.history(with_futures=False)) == sorted(days)[-5:]          # default: ultime 5 sedute
    seen.clear(); cl.history(days=3, with_futures=False)
    assert seen == sorted(days)[-3:]
    seen.clear(); cl.history(days=ALL_DATES, with_futures=False)
    assert seen == sorted(days)
    # intervallo esplicito senza days: tutte le date dell'intervallo; con days: le ultime dell'intervallo
    seen.clear(); cl.history(start=days[9], end=days[2], with_futures=False)
    assert seen == sorted(days[2:10])
    seen.clear(); cl.history(end=days[4], days=3, with_futures=False)
    assert seen == sorted(days[4:7])
    with pytest.raises(ValueError):
        cl.history(days=2)
    assert eurex.main.__doc__ and "--days" in eurex.main.__doc__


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


def test_exposures_without_open_interest():
    from volsurf.analytics import exposures
    cols = ["strike", "expiry", "cp", "open_interest", "gamma_cash_1pct", "vega_cash_1pt", "delta_cash"]
    empty = pd.DataFrame({c: pd.Series(dtype=object if c in ("expiry", "cp") else float) for c in cols})
    conv = next(iter(exposures.CONVENTIONS))
    ag = exposures.aggregate(empty, conv)
    assert ag["by_strike"].empty
    assert exposures.explain(ag, pd.DataFrame(), conv, 100.0) == exposures.NO_OPEN_INTEREST


# ---------------------------------------------------------------- sezione Investimento
def test_investment_flat_surface_closed_forms():
    from scipy.special import ndtr
    from volsurf.analytics import investment as inv
    vs, ch, *_ = build(flat, "svi")
    T, s = 1.0, 0.2
    sd = s * np.sqrt(T)
    # strike 25Δ in forma chiusa: d1 = −k/σ√T + σ√T/2 = ∓N⁻¹(0.75)
    kc = inv.strike_for_delta(vs, T, 0.25)
    assert kc == pytest.approx(0.6744898 * sd + sd * sd / 2, abs=2e-3)
    r = inv.rr_bf(vs, T)
    assert abs(r["RR 25Δ (pti)"]) < 0.05 and abs(r["BF 25Δ (pti)"]) < 0.05
    mv = inv.expected_moves(vs, ["1Y"]).iloc[0]
    F, DF = float(vs.curve.forward(T)), float(vs.curve.df(T))
    assert mv["straddle ATM (pti)"] == pytest.approx(2 * DF * F * (2 * ndtr(sd / 2) - 1), rel=2e-3)
    assert mv["movimento 1σ %"] == pytest.approx(20.0, abs=0.1)
    assert mv["P(dentro ±1σ) %"] == pytest.approx(68.27, abs=0.5)     # lognormale: banda ±1σ = 68.27%
    d = inv.density_vs_lognormal(vs, T)
    tl = inv.tail_table(d)
    np.testing.assert_allclose(tl["rapporto"], 1.0, atol=0.03)
    pr = inv.probabilities(vs, T, [F * 0.9, F * 1.1], S0)
    np.testing.assert_allclose(pr["P(S_T > L) %"], pr["P(S_T > L) lognormale %"], atol=0.3)
    # coperture: con vol piatta lo skew non costa nulla; collar a costo zero: call = put
    hc = inv.hedge_costs(vs, S0, ["1Y"]).iloc[0]
    assert abs(hc["costo skew put % S"]) < 0.02 and abs(hc["vol venduta − comprata spread (pti)"]) < 0.2
    kz = hc["call collar costo zero % S"] / 100 * S0
    put = float(black.price(F, 0.95 * S0, T, s, DF, "P"))
    assert float(black.price(F, kz, T, s, DF, "C")) == pytest.approx(put, rel=5e-3)
    # view: stessa probabilità del mercato → differenza nulla; movimento coerente con la vol ATM → nessuna differenza
    p_mkt = inv.view_check(vs, T, F * 1.1, 0.5)["P mercato (S_T > L)"]
    assert inv.view_check(vs, T, F * 1.1, p_mkt)["differenza (pp)"] == pytest.approx(0.0, abs=1e-9)
    vv = inv.vol_view(vs, T, sd * np.sqrt(2 / np.pi) * 100)
    assert vv["differenza vol (pti)"] == pytest.approx(0.0, abs=0.1)
    # RR grezzo dai settlement: nullo su superficie piatta
    from volsurf.analytics import sentiment as se
    assert abs(inv.raw_rr_bf(se.enrich(ch, BD, 0.1, S0), 0.25)["RR"]) < 0.05


def test_investment_forward_variance_hump_and_regime():
    from volsurf.analytics import investment as inv
    # varianza totale con un salto tra la scadenza a 6 mesi e quella a 1 anno: evento nell'intervallo
    T_ev = expiry_time(BD, EXPIRIES[3])

    def hump(k, T):
        return np.sqrt((0.04 * T + (0.01 if T >= T_ev - 1e-9 else 0.0)) / T)

    vs, *_ = build(hump, "svi")
    fv = inv.forward_variance(vs)
    flagged = fv[fv["evento?"]]
    assert list(flagged["a"]) == [str(EXPIRIES[3])]
    assert flagged["vol forward %"].iloc[0] == pytest.approx(np.sqrt(0.04 + 0.01 / (T_ev - expiry_time(BD, EXPIRIES[2]))) * 100, abs=0.3)
    vs0, *_ = build(flat, "svi")
    assert not inv.forward_variance(vs0)["evento?"].any()

    # regime: storia sintetica in cui oggi la vol è alta e la curva invertita → stress
    n = 30
    hist = pd.DataFrame({"vol ATM 1M grezza": np.r_[np.full(n - 1, 15.0) + np.arange(n - 1) * 0.01, 30.0],
                         "inclinazione 1M−1Y (pti)": np.r_[np.full(n - 1, -2.0), 6.0],
                         "skew 3M 90-100 (pti)": np.r_[np.linspace(4, 6, n - 1), 8.0],
                         "RR 25Δ 3M (pti)": np.r_[np.linspace(-4, -5, n - 1), -9.0],
                         "VRP 1M (pti)": np.r_[np.full(n - 1, 3.0), -5.0]},
                        index=[BD - timedelta(days=n - i) for i in range(n)])
    reg = inv.regime(hist).set_index("indicatore")
    assert reg.loc["livello vol ATM 1M (%)", "stato"] == "alto"
    assert reg.loc["term structure 1M−1Y (pti)", "stato"] == "backwardation"
    assert reg.loc["skew 3M 90−100 (pti)", "stato"] == "ripido"
    assert reg.loc["risk reversal 25Δ 3M (pti)", "stato"] == "put molto care"
    assert reg.loc["VRP 1M (pti)", "stato"] == "negativo"
    lab = inv.regime_label(reg.reset_index(), fv)
    assert lab.startswith("stress con domanda di protezione") and "dopo uno shock" in lab and "evento atteso" in lab
    assert "stress" in inv.explain_allocation(lab, reg.reset_index(), fv)


def test_file_feed_import_and_load_market(tmp_path):
    """Catena da file (formato 'all'italiana': ';', virgola decimale, Call/Put, date gg/mm/aaaa) → FileClient →
    load_market con la stessa pipeline dei prodotti Eurex."""
    from volsurf import pipeline
    from volsurf.data.clients import client_for
    from volsurf.data.eurex import EurexClient
    from volsurf.data.filefeed import FileClient, third_friday
    assert third_friday(2027, 12) == date(2027, 12, 17)
    ch = synthetic_chain(flat)
    raw = pd.DataFrame({
        "Data": [d.strftime("%d/%m/%Y") for d in ch["busdate"]],
        "Scadenza": [d.strftime("%d/%m/%Y") for d in ch["expiry"]],
        "Tipo": ch["cp"].map({"C": "Call", "P": "Put"}),
        "Strike": ch["strike"].map(lambda x: f"{x:.0f}"),
        "Prezzo settlement": ch["settle"].map(lambda x: f"{x:.4f}".replace(".", ",")),
        "OI": ch["open_interest"].map(lambda x: f"{x:.0f}"),
        "Sottostante": f"{S0:.2f}".replace(".", ","),
    })
    bad = raw.iloc[[0, 1]].copy()
    bad.loc[bad.index[0], "Strike"] = "abc"            # riga non valida
    raw = pd.concat([raw, bad], ignore_index=True)       # la seconda è un duplicato
    data = raw.to_csv(sep=";", index=False).encode("utf-8")
    client = client_for("PXA", cache_dir=tmp_path)
    assert isinstance(client, FileClient) and client.cached_dates() == []
    rep = client.import_chain(data)
    assert rep.dates == [BD] and rep.expiries[BD] == len(EXPIRIES)
    assert rep.dropped == {"strike non valido": 1, "duplicati": 1} and rep.rows_kept == len(ch)
    assert client.cached_dates() == [BD] and client.underlying_close(BD) == pytest.approx(S0)
    assert client.import_futures(pd.DataFrame({"expiry": ["2027-03"], "settle": [2490.5]}), busdate=BD) == 1
    fut, hdr = client.futures_overview(None, "FCE", BD)
    assert fut["expiry"].iloc[0] == date(2027, 3, 19) and hdr["underlyingClosingPrice"] == pytest.approx(S0)
    md = pipeline.load_market("PXA", BD, client=client)
    assert md.spot == pytest.approx(S0) and len(md.external.futures) == 1
    assert np.allclose(md.fwd["F"], S0 * np.exp((R - Q) * md.fwd["T"].to_numpy()), rtol=1e-4)
    vs = pipeline.build(md)
    assert float(vs.vol_k(np.array([0.0]), 1.0)[0]) == pytest.approx(0.2, abs=2e-3)
    assert client.history(days=3) and set(client.history(days=3)) == {BD}
    with pytest.raises(ValueError, match="client_for"):
        EurexClient("PXA", cache_dir=tmp_path)


def test_lite_synthetic_chain():
    """volsurf.lite su una catena sintetica: la superficie ritrova la vol in ingresso, nessun arbitraggio, le
    funzioni restituiscono DataFrame e figure."""
    import plotly.graph_objects as go
    from volsurf import lite as vl
    ch = vl.synthetic_chain(atm=0.20, skew=-0.12, curvature=0.08)
    vs = vl.surface_from_chain(ch, spot=2500)
    assert abs(vl.vol(vs, moneyness=1.0, tenor="1Y") - 20.0) < 0.05
    # skew 90–110 a 1Y atteso dalla forma sintetica: σ(k) = atm + skew·k/√(1+T) + curvature·k² su base forward
    sk = vl.skew(vs, ["1Y"]).loc["1Y", "skew (pti)"]
    k90, k110 = np.log(0.9), np.log(1.1)
    expected = ((-0.12 * k90 / np.sqrt(2) + 0.08 * k90 ** 2) - (-0.12 * k110 / np.sqrt(2) + 0.08 * k110 ** 2)) * 100
    assert abs(sk - expected) < 0.1
    a = vl.arbitrage(vs)
    assert a["butterfly_n"] == 0 and a["calendar_n"] == 0
    m = vl.matrix(vs)
    assert m.shape[0] >= 10 and np.isfinite(m.to_numpy(float)).all()
    q = vl.quote(vs, moneyness=1.0, tenor="1Y")
    assert list(q.index) == ["call", "put"]
    pr = vl.probabilities(vs, "1Y", moneyness=(0.9, 1.1))
    assert pr["P(S_T > L) %"].is_monotonic_decreasing
    for f in (vl.plot_surface, vl.plot_smile, vl.plot_matrix, vl.plot_term_structure, vl.plot_density):
        assert isinstance(f(vs), go.Figure)


def test_strategy_builder_synthetic():
    """Strategy builder su catena sintetica: prezzi di mercato = settlement, breakeven della call = K + premio/DF,
    forward sintetico a P&L nullo, valore atteso risk-neutral ≈ 0 a prezzi di modello, costo di esecuzione al centro
    della griglia di scenari, capitale protetto a scadenza."""
    from volsurf import lite as vl, strategy as sg
    ch = vl.synthetic_chain(tick=0.1)
    vs = vl.surface_from_chain(ch, spot=2500)
    e = vs.expiries[3]
    K = sg.nearest_strike(vs, e, 2500)
    # call: settlement e breakeven
    pr = sg.price_legs(vs, [sg.Leg("C", K, e, 1)], ch, 0.1, 0.0, 0.0, 0.0)
    assert pr["fonte"].iloc[0] == "mercato"
    settle = ch[(ch["expiry"] == e) & (ch["cp"] == "C") & (ch["strike"] == K)]["settle"].iloc[0]
    assert abs(pr["mark"].iloc[0] - settle) < 1e-9
    s = sg.summary(vs, pr)
    assert np.isinf(s["profitto massimo (cash)"])
    assert abs(s["breakeven"][0] - (K + pr["mark"].iloc[0] / pr["DF"].iloc[0])) < 0.5
    # a prezzi di modello (nessun settlement) il P&L atteso risk-neutral è circa zero
    pm = sg.price_legs(vs, [sg.Leg("C", K, e, 1)], ch.iloc[:0], 0.1, 0.0, 0.0, 0.0)
    sm = sg.summary(vs, pm)
    assert abs(sm["P&L atteso risk-neutral (cash)"]) < 0.005 * sm["premio netto mark (cash)"]
    # forward sintetico: call − put − future = 0 a scadenza (a meno dell'arrotondamento al tick)
    legs = [sg.Leg("C", K, e, 1), sg.Leg("P", K, e, -1), sg.Leg("F", 0.0, e, -1)]
    p = sg.pnl(vs, sg.price_legs(vs, legs, ch, 0.1, 0.0), np.linspace(1500, 3500, 9), executable=False)
    assert np.abs(p["P&L (pti)"]).max() < 0.2
    # al centro della griglia di scenari (oggi, indice e vol fermi) il P&L è meno il costo di esecuzione
    pr = sg.price_legs(vs, sg.template("Put spread", vs, e), ch, 0.1, 2.0, 0.0, 1.5)
    sc = sg.scenario_grid(vs, pr)
    cost = sg.summary(vs, pr)["costo di esecuzione totale (cash)"]
    # (a meno di mezzo tick per gamba: oggi le gambe si rivalutano sul modello, il premio è il settlement arrotondato)
    assert abs(sc.loc["+0%", "+0 pti"] + cost) < 0.05 * 2 * vs.multiplier
    # capitale protetto: a scadenza si perde al massimo il rendimento dello zero coupon più i costi
    pr = sg.price_legs(vs, sg.template("Capitale protetto", vs, e), ch, 0.1, 0.0)
    N, DF = pr.loc[pr["tipo"] == "Z", "strike"].iloc[0], pr["DF"].iloc[0]
    floor = -N * (1 / DF - 1) * vs.multiplier
    assert sg.summary(vs, pr)["perdita massima (cash)"] >= floor - 1.0


def test_strategy_fees_hedge_and_lots():
    """Tariffario (minimo per ordine, niente commissioni sullo zero coupon, esercizio solo ITM), controvalore,
    copertura delta con un future di moltiplicatore diverso e lotti interi nei modelli."""
    from volsurf import lite as vl, strategy as sg
    ch = vl.synthetic_chain(tick=0.1)
    vs = vl.surface_from_chain(ch, spot=2500, multiplier=5.0)
    e = vs.expiries[3]
    fees = sg.Fees(option=1.0, future=2.0, min_order=5.0, exercise=0.5, close_at_horizon=True)
    legs = sg.template("Reverse convertible", vs, e, qty=3)
    pr = sg.price_legs(vs, legs, ch, 0.1, 0.0, fees=fees)
    z, put = pr[pr["tipo"] == "Z"].iloc[0], pr[pr["tipo"] == "P"].iloc[0]
    assert z["commissioni (cash)"] == 0.0 and put["commissioni (cash)"] == 5.0      # max(5, 3 × 1)
    K = put["strike"]
    # a scadenza: esercizio (3 × 0.5) solo se la put finisce in the money
    p = sg.pnl(vs, pr, np.array([0.8 * K, 1.2 * K]), executable=True)
    p0 = sg.pnl(vs, pr, np.array([0.8 * K, 1.2 * K]), executable=False)
    diff = (p0["P&L (cash)"] - p["P&L (cash)"]).to_numpy()
    spread_open = 0.0                                  # mezzo spread nullo: restano solo le commissioni
    assert abs(diff[0] - (5.0 + 1.5 + spread_open)) < 1e-6 and abs(diff[1] - 5.0) < 1e-6
    # controvalore: lotti × moltiplicatore × spot
    assert abs(put["controvalore (cash)"] - 3 * 5.0 * 2500) < 1e-6
    # copertura con un future da 25 per punto (5 opzioni): dopo l'aggiunta il delta residuo è quello previsto
    legs = sg.template("Call", vs, e, qty=40)
    pr = sg.price_legs(vs, legs, ch, 0.1, 0.0)
    h = sg.delta_hedge(vs, pr, 25.0, "FUT")
    assert h["future arrotondati"] < 0 and h["scadenza future"] >= e
    pr2 = sg.price_legs(vs, legs + [h["leg"]], ch, 0.1, 0.0)
    s2 = sg.summary(vs, pr2)
    assert abs(s2["delta (cash per 1% indice)"] - h["delta residuo (cash per 1% indice)"]) < 1e-6 * 2500
    assert abs(h["delta residuo (cash per 1% indice)"]) <= 0.5 * 25.0 * h["F future"] * 0.01 + 1e-9
    # lotti interi in tutti i modelli (anche "Capitale protetto")
    for name in sg.TEMPLATES:
        for leg in sg.template(name, vs, vs.expiries[2], qty=2):
            if leg.kind != "Z":
                assert float(leg.qty).is_integer(), (name, leg)


def test_strategy_simple_explanation():
    """Spiegazione semplice per ogni modello: passi con i prezzi, tabella a scadenza coerente con il P&L, cedola del
    reverse convertible e partecipazione del capitale protetto."""
    import re
    from volsurf import lite as vl, strategy as sg
    ch = vl.synthetic_chain(tick=0.1)
    vs = vl.surface_from_chain(ch, spot=2500, multiplier=10.0)
    e = vs.expiries[int(np.argmin(np.abs(vs.Ts - 0.5)))]
    assert set(sg.GUIDE) == set(sg.TEMPLATES)
    for name in sg.TEMPLATES:
        pr = sg.price_legs(vs, sg.template(name, vs, e, 0.05, 2, chain=ch), ch, 0.1, multiplier=10.0)
        s = sg.summary(vs, pr)
        t = sg.simple_explanation(name, vs, pr, s, "EUR")
        assert t.startswith(f"#### {name} in parole semplici")
        assert "Passo per passo" in t and "Quando si usa" in t and "Attenzione" in t
        steps = re.findall(r"^\d+\. \*\*", t, flags=re.M)
        assert len(steps) == len(pr)                       # un passo per gamba
        rows = [r for r in t.splitlines() if r.startswith("| ") and "EUR" in r]
        assert 5 <= len(rows) <= 12
        assert not re.search(r"\bnan\b", t) and "-" not in "".join(r.split("|")[3] for r in rows)   # segni tipografici
        if name == "Reverse convertible":
            assert "**Cedola.**" in t
        if name == "Capitale protetto":
            assert "**Capitale e partecipazione.**" in t
    t = sg.simple_explanation(None, vs, pr, s, "EUR", modified=True)
    assert "Strategia personalizzata" in t and "modificate" in t

