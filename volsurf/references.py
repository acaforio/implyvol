"""Bibliografia e link esterni per ogni misura calcolata e rappresentata.

Ogni voce: (citazione, url). Gli URL sono DOI, arXiv/SSRN o pagine ufficiali (Eurex, STOXX, SIX, BCE, BNS, Cboe,
BIS); `verify()` li controlla (richiede rete). I riferimenti sono raggruppati per misura con la chiave usata
nell'app, nel notebook e nel report.

Le fonti che dipendono dal prodotto sono segnaposto in BY_MEASURE, espansi da `keys(measure, product)`:
`@product` (pagina Eurex delle opzioni), `@index` (pagina dell'indice), `@futures` (future sull'indice e sui
dividendi), `@rates` (fonti della curva di sconto della valuta). Senza prodotto si usa OEDV.
"""
from __future__ import annotations

R = {
    # ------------------------------------------------------------------ prezzi e dati
    "black76": ("Black, F. (1976). The pricing of commodity contracts. *Journal of Financial Economics*, 3(1–2), 167–179.",
                "https://doi.org/10.1016/0304-405X(76)90024-6"),
    "bs73": ("Black, F., Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political "
             "Economy*, 81(3), 637–654.", "https://doi.org/10.1086/260062"),
    "jaeckel": ("Jäckel, P. (2015). Let's be rational. *Wilmott*, 2015(75), 40–53 (calcolo robusto della vol implicita).",
                "https://doi.org/10.1002/wilm.10395"),
    "hentschel": ("Hentschel, L. (2003). Errors in implied volatility estimation. *Journal of Financial and "
                  "Quantitative Analysis*, 38(4), 779–810.", "https://doi.org/10.2307/4126743"),
    "stoll": ("Stoll, H. R. (1969). The relationship between put and call option prices. *Journal of Finance*, 24(5), "
              "801–824.", "https://doi.org/10.1111/j.1540-6261.1969.tb01694.x"),
    "eurex_oedv": ("Eurex – EURO STOXX® Select Dividend 30 Index Options (OEDV): specifiche del contratto e statistiche.",
                   "https://www.eurex.com/ex-en/markets/idx/stx/select/EURO-STOXX-Select-Dividend-30-Index-Options-253730"),
    "stoxx_sd3e": ("STOXX – EURO STOXX® Select Dividend 30: pagina indice, metodologia e dati storici.",
                   "https://www.stoxx.com/index/sd3e/"),
    "eurex_oesx": ("Eurex – EURO STOXX 50® Index Options (OESX): specifiche del contratto e statistiche.",
                   "https://www.eurex.com/ex-en/markets/idx/stx/euro-stoxx-50-derivatives/products/"
                   "EURO-STOXX-50-Index-Options-46548"),
    "stoxx_sx5e": ("STOXX – EURO STOXX 50®: pagina indice, metodologia e dati storici.", "https://www.stoxx.com/index/sx5e/"),
    "eurex_fesx": ("Eurex – EURO STOXX 50® Index Futures (FESX).",
                   "https://www.eurex.com/ex-en/markets/idx/stx/euro-stoxx-50-derivatives/products/"
                   "EURO-STOXX-50-Index-Futures-160088"),
    "eurex_fexd": ("Eurex – EURO STOXX 50® Index Dividend Futures (FEXD): dividendi lordi per anno solare.",
                   "https://www.eurex.com/ex-en/markets/did/eqt-idx-div-fut/EURO-STOXX-50-Index-Dividend-Futures-946316"),
    "eurex_osmi": ("Eurex – SMI® Options (OSMI): specifiche del contratto e statistiche.",
                   "https://www.eurex.com/ex-en/markets/idx/country/six/SMI-Options-69710"),
    "six_smi": ("SIX – SMI® (Swiss Market Index): pagina indice e metodologia.",
                "https://www.six-group.com/en/market-data/indices/switzerland/equity/smi.html"),
    # Euronext (dati importati da file, vedi data/filefeed.py)
    "euronext_pxa": ("Euronext – CAC 40® Index Options (PXA), Euronext Paris: specifiche del contratto.",
                     "https://live.euronext.com/en/resources/contracts-specifications/index-options-cac-40"),
    "euronext_fce": ("Euronext – CAC 40® Index Futures (FCE): specifiche del contratto.",
                     "https://live.euronext.com/en/resources/contracts-specifications/index-futures-cac-40"),
    "euronext_index_rules": ("Euronext – regole e documenti generali degli indici (CAC 40®).",
                             "https://www.euronext.com/en/indices/index-rules"),
    "borsa_mibo": ("Borsa Italiana – Opzioni su FTSE MIB index (MIBO), Euronext Derivatives Milan: specifiche "
                   "contrattuali.", "https://www.borsaitaliana.it/derivati/specifichecontrattuali/mibo.htm"),
    "borsa_fib": ("Borsa Italiana – Futures su FTSE MIB index (FIB): specifiche contrattuali.",
                  "https://www.borsaitaliana.it/derivati/specifichecontrattuali/fib.htm"),
    "borsa_fdiv": ("Borsa Italiana – Futures su FTSE MIB Dividend index (FDIV): specifiche contrattuali.",
                   "https://www.borsaitaliana.it/derivati/specifichecontrattuali/fdiv.htm"),
    "borsa_ftsemib": ("Borsa Italiana – Indice FTSE MIB: pagina dell'indice.",
                      "https://www.borsaitaliana.it/borsa/indici/indici-in-continua/dettaglio.html?indexCode=FTSEMIB&lang=it"),
    "eurex_fsmi": ("Eurex – SMI® Futures (FSMI).", "https://www.eurex.com/ex-en/markets/idx/country/six/SMI-Futures-34674"),
    "eurex_fsmd": ("Eurex – SMI® Dividend Futures (FSMD): dividendi lordi per anno solare.",
                   "https://www.eurex.com/ex-en/markets/did/eqt-idx-div-fut/SMI-Dividend-Futures-946298"),
    "eurex_odax": ("Eurex – DAX® Options (ODAX): specifiche del contratto e statistiche.",
                   "https://www.eurex.com/ex-en/markets/idx/dax/DAX-Options-139884"),
    "stoxx_dax": ("STOXX – DAX®: pagina indice (indice total return) e metodologia.", "https://www.stoxx.com/index/dax/"),
    "eurex_fdax": ("Eurex – DAX® Futures (FDAX).", "https://www.eurex.com/ex-en/markets/idx/dax/DAX-Futures-139902"),
    # ------------------------------------------------------------------ curve
    "svensson": ("Svensson, L. E. O. (1994). Estimating and interpreting forward interest rates: Sweden 1992–1994. "
                 "*NBER Working Paper* 4871.", "https://www.nber.org/papers/w4871"),
    "nelson_siegel": ("Nelson, C. R., Siegel, A. F. (1987). Parsimonious modeling of yield curves. *Journal of "
                      "Business*, 60(4), 473–489.", "https://doi.org/10.1086/296409"),
    "ecb_yc": ("BCE – Curve dei rendimenti dell'area euro (AAA, modello Svensson): metodologia e dati.",
               "https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/euro_area_yield_curves/html/index.en.html"),
    "ecb_estr": ("BCE – Euro short-term rate (€STR): metodologia e pubblicazione.",
                 "https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/euro_short-term_rate/html/index.en.html"),
    "ecb_portal": ("BCE – ECB Data Portal (API dati usata dal tool: dataflow YC ed EST).", "https://data.ecb.europa.eu/"),
    "snb_spot": ("BNS – Tassi spot delle obbligazioni della Confederazione (data portal, cubo rendeiduebd, usato dal tool).",
                 "https://data.snb.ch/en/topics/ziredev/cube/rendeiduebd"),
    "snb_saron": ("BNS – Tassi ufficiali e SARON giornaliero (data portal, cubo snbgwdzid, usato dal tool).",
                  "https://data.snb.ch/en/topics/snb/cube/snbgwdzid"),
    "six_saron": ("SIX – SARON (Swiss Average Rate Overnight): definizione e metodologia.",
                  "https://www.six-group.com/en/market-data/indices/switzerland/saron.html"),
    "vbk": ("van Binsbergen, J., Brandt, M., Koijen, R. (2012). On the timing and pricing of dividends. *American "
            "Economic Review*, 102(4), 1596–1618.", "https://doi.org/10.1257/aer.102.4.1596"),
    "eurex_divfut": ("Eurex – Derivati su indici STOXX (future sull'indice FEDV e future sui dividendi FD3D).",
                     "https://www.eurex.com/ex-en/markets/idx/stx"),
    # ------------------------------------------------------------------ smile e superficie
    "fritsch": ("Fritsch, F. N., Carlson, R. E. (1980). Monotone piecewise cubic interpolation. *SIAM Journal on "
                "Numerical Analysis*, 17(2), 238–246 (PCHIP).", "https://doi.org/10.1137/0717021"),
    "reinsch": ("Reinsch, C. H. (1967). Smoothing by spline functions. *Numerische Mathematik*, 10, 177–183.",
                "https://doi.org/10.1007/BF02162161"),
    "dumas": ("Dumas, B., Fleming, J., Whaley, R. (1998). Implied volatility functions: empirical tests. *Journal of "
              "Finance*, 53(6), 2059–2106 (modelli polinomiali dello smile).",
              "https://doi.org/10.1111/0022-1082.00083"),
    "hagan": ("Hagan, P., Kumar, D., Lesniewski, A., Woodward, D. (2002). Managing smile risk. *Wilmott Magazine*, "
              "September, 84–108 (SABR).", None),
    "gatheral_book": ("Gatheral, J. (2006). *The Volatility Surface: A Practitioner's Guide*. Wiley.",
                      "https://doi.org/10.1002/9781119202073"),
    "gj14": ("Gatheral, J., Jacquier, A. (2014). Arbitrage-free SVI volatility surfaces. *Quantitative Finance*, "
             "14(1), 59–71 (SVI, SSVI, condizioni di non-arbitraggio).", "https://arxiv.org/abs/1204.0646"),
    "zeliade": ("De Marco, S., Martini, C. (2009). Quasi-explicit calibration of Gatheral's SVI model. *Zeliade "
                "Systems White Paper*.",
                None),
    "essvi": ("Hendriks, S., Martini, C. (2019). The extended SSVI volatility surface. *Journal of Computational "
              "Finance*, 22(5), 25–39.", "https://ssrn.com/abstract=2971502"),
    "corbetta": ("Corbetta, J., Cohort, P., Laachir, I., Martini, C. (2019). Robust calibration and arbitrage-free "
                 "interpolation of SSVI slices. *Decisions in Economics and Finance*, 42, 665–677.",
                 "https://arxiv.org/abs/1804.04924"),
    "martini_mingone": ("Martini, C., Mingone, A. (2022). No arbitrage SVI. *SIAM Journal on Financial Mathematics*, "
                        "13(1), 227–261 (caratterizzazione completa dei parametri SVI senza arbitraggio butterfly).",
                        "https://doi.org/10.1137/20M1351060"),
    "mingone": ("Mingone, A. (2022). No arbitrage global parametrization for the eSSVI volatility surface. "
                "*Quantitative Finance*, 22(12), 2205–2217 (calibrazione globale di eSSVI, alternativa a quella "
                "sequenziale).", "https://doi.org/10.1080/14697688.2022.2117076"),
    "gjmn16": ("Guo, G., Jacquier, A., Martini, C., Neufcourt, L. (2016). Generalized arbitrage-free SVI volatility "
               "surfaces. *SIAM Journal on Financial Mathematics*, 7(1), 619–641.",
               "https://doi.org/10.1137/120900320"),
    # ------------------------------------------------------------------ arbitraggio ed estrapolazione
    "crw20": ("Cohen, S. N., Reisinger, C., Wang, S. (2020). Detecting and repairing arbitrage in traded option "
              "prices. *Applied Mathematical Finance*, 27(5), 345–373 (riparazione dei prezzi con minima modifica, "
              "programmazione lineare).", "https://doi.org/10.1080/1350486X.2020.1846573"),
    "carr_madan05": ("Carr, P., Madan, D. (2005). A note on sufficient conditions for no arbitrage. *Finance Research "
                     "Letters*, 2(3), 125–130.", "https://doi.org/10.1016/j.frl.2005.04.005"),
    "durrleman": ("Durrleman, V. (2010). From implied to spot volatilities. *Finance and Stochastics*, 14, 157–177.",
                  "https://doi.org/10.1007/s00780-009-0112-1"),
    "fengler": ("Fengler, M. R. (2009). Arbitrage-free smoothing of the implied volatility surface. *Quantitative "
                "Finance*, 9(4), 417–428.", "https://doi.org/10.1080/14697680802595585"),
    "lee": ("Lee, R. W. (2004). The moment formula for implied volatility at extreme strikes. *Mathematical Finance*, "
            "14(3), 469–480.", "https://doi.org/10.1111/j.0960-1627.2004.00200.x"),
    # ------------------------------------------------------------------ analisi
    "bl78": ("Breeden, D., Litzenberger, R. (1978). Prices of state-contingent claims implicit in option prices. "
             "*Journal of Business*, 51(4), 621–651.", "https://doi.org/10.1086/296025"),
    "jackwerth": ("Jackwerth, J. C., Rubinstein, M. (1996). Recovering probability distributions from option prices. "
                  "*Journal of Finance*, 51(5), 1611–1631.", "https://doi.org/10.1111/j.1540-6261.1996.tb05219.x"),
    # verificati il 07/12/2026 (doi.org + titolo su Crossref) per la sezione Investimento
    "jackwerth00": ("Jackwerth, J. C. (2000). Recovering risk aversion from option prices and realized returns. "
                    "*Review of Financial Studies*, 13(2), 433–451.", "https://doi.org/10.1093/rfs/13.2.433"),
    "ait_sahalia_lo": ("Aït-Sahalia, Y., Lo, A. W. (1998). Nonparametric estimation of state-price densities implicit "
                       "in financial asset prices. *Journal of Finance*, 53(2), 499–547.",
                       "https://doi.org/10.1111/0022-1082.215228"),
    "bkm03": ("Bakshi, G., Kapadia, N., Madan, D. (2003). Stock return characteristics, skew laws, and the differential "
              "pricing of individual equity options. *Review of Financial Studies*, 16(1), 101–143.",
              "https://doi.org/10.1093/rfs/16.1.0101"),
    "figlewski10": ("Figlewski, S. (2010). Estimating the implied risk-neutral density for the US market portfolio. In "
                    "*Volatility and Time Series Econometrics* (Oxford University Press), 323–353.",
                    "https://doi.org/10.1093/acprof:oso/9780199549498.003.0015"),
    "bates91": ("Bates, D. S. (1991). The crash of '87: was it expected? The evidence from options markets. *Journal "
                "of Finance*, 46(3), 1009–1044.", "https://doi.org/10.1111/j.1540-6261.1991.tb03775.x"),
    "reiswich_wystup": ("Reiswich, D., Wystup, U. (2010). A guide to FX options quoting conventions. *Journal of "
                        "Derivatives*, 18(2), 58–68 (convenzioni di delta, risk reversal e butterfly).",
                        "https://doi.org/10.3905/jod.2010.18.2.058"),
    "ddkz": ("Demeterfi, K., Derman, E., Kamal, M., Zou, J. (1999). A guide to volatility and variance swaps. "
             "*Journal of Derivatives*, 6(4), 9–32.", "https://doi.org/10.3905/jod.1999.319129"),
    "carr_wu": ("Carr, P., Wu, L. (2009). Variance risk premiums. *Review of Financial Studies*, 22(3), 1311–1341.",
                "https://doi.org/10.1093/rfs/hhn038"),
    "cboe_vix": ("Cboe – VIX® Index Mathematics Methodology (metodo di calcolo dell'indice di volatilità).",
                 "https://cdn.cboe.com/api/global/us_indices/governance/Volatility_Index_Methodology_Cboe_Volatility_Index.pdf"),
    "dupire": ("Dupire, B. (1994). Pricing with a smile. *Risk*, 7(1), 18–20.", None),
    "derman_kani": ("Derman, E., Kani, I. (1994). Riding on a smile. *Risk*, 7(2), 32–39.", None),
    "burghardt": ("Burghardt, G., Lane, M. (1990). How to tell if options are cheap. *Journal of Portfolio "
                  "Management*, 16(2), 72–78 (cono di volatilità).", "https://doi.org/10.3905/jpm.1990.409259"),
    "bollerslev": ("Bollerslev, T., Tauchen, G., Zhou, H. (2009). Expected stock returns and variance risk premia. "
                   "*Review of Financial Studies*, 22(11), 4463–4492.", "https://doi.org/10.1093/rfs/hhp008"),
    "derman_regimes": ("Derman, E. (1999). Regimes of volatility. *Risk*, 12(4), 55–59 (sticky strike / sticky "
                       "moneyness).", None),
    "cont_fonseca": ("Cont, R., da Fonseca, J. (2002). Dynamics of implied volatility surfaces. *Quantitative "
                     "Finance*, 2(1), 45–60 (PCA della superficie).", "https://doi.org/10.1088/1469-7688/2/1/304"),
    "skiadopoulos": ("Skiadopoulos, G., Hodges, S., Clewlow, L. (2000). The dynamics of the S&P 500 implied "
                     "volatility surface. *Review of Derivatives Research*, 3, 263–282.",
                     "https://doi.org/10.1023/A:1009642705121"),
    # ------------------------------------------------------------------ mercato e rischio
    "npp05": ("Ni, S. X., Pearson, N. D., Poteshman, A. M. (2005). Stock price clustering on option expiration dates. "
              "*Journal of Financial Economics*, 78(1), 49–87 (pinning, max pain).",
              "https://doi.org/10.1016/j.jfineco.2004.08.005"),
    "pan_poteshman": ("Pan, J., Poteshman, A. M. (2006). The information in option volume for future stock prices. "
                      "*Review of Financial Studies*, 19(3), 871–908 (put/call ratio).",
                      "https://doi.org/10.1093/rfs/hhj024"),
    "nppw21": ("Ni, S. X., Pearson, N. D., Poteshman, A. M., White, J. (2021). Does option trading have a pervasive "
               "impact on underlying stock prices? *Review of Financial Studies*, 34(4), 1952–1986 (gamma dei dealer).",
               "https://doi.org/10.1093/rfs/hhaa082"),
    "barbon": ("Barbon, A., Buraschi, A. (2021). Gamma fragility. *Working paper*, SSRN 3725454.",
               "https://ssrn.com/abstract=3725454"),
    "bollen_whaley": ("Bollen, N. P. B., Whaley, R. E. (2004). Does net buying pressure affect the shape of implied "
                      "volatility functions? *Journal of Finance*, 59(2), 711–753.",
                      "https://doi.org/10.1111/j.1540-6261.2004.00647.x"),
    "gpp": ("Gârleanu, N., Pedersen, L. H., Poteshman, A. M. (2009). Demand-based option pricing. *Review of "
            "Financial Studies*, 22(10), 4259–4299.", "https://doi.org/10.1093/rfs/hhp005"),
    "han": ("Han, B. (2008). Investor sentiment and option prices. *Review of Financial Studies*, 21(1), 387–414.",
            "https://doi.org/10.1093/rfs/hhm071"),
    "eos": ("Easley, D., O'Hara, M., Srinivas, P. S. (1998). Option volume and stock prices: evidence on where "
            "informed traders trade. *Journal of Finance*, 53(2), 431–465.",
            "https://doi.org/10.1111/0022-1082.194060"),
    "frtb": ("BCBS (2019). Minimum capital requirements for market risk (FRTB), d457 – fattori di rischio vega e "
             "scenari di stress.", "https://www.bis.org/bcbs/publ/d457.htm"),
    "bcbs_stress": ("BCBS (2018). Stress testing principles, d450.", "https://www.bis.org/bcbs/publ/d450.htm"),
    # verificati il 07/12/2026 (doi.org + titolo su Crossref) per lo strategy builder
    "muravyev_pearson": ("Muravyev, D., Pearson, N. D. (2020). Options trading costs are lower than you think. "
                         "*Review of Financial Studies*, 33(11), 4973–5014.", "https://doi.org/10.1093/rfs/hhaa010"),
    "wilkens03": ("Wilkens, S., Erner, C., Röder, K. (2003). The pricing of structured products in Germany. "
                  "*Journal of Derivatives*, 11(1), 55–69.", "https://doi.org/10.3905/jod.2003.319211"),
    "natenberg": ("Natenberg, S. (2015). *Option Volatility and Pricing: Advanced Trading Strategies and "
                  "Techniques*, 2ª ed. McGraw-Hill (strategie di opzioni, spread, payoff e greche).", None),
}

# misura -> chiavi
BY_MEASURE: dict[str, list[str]] = {
    "dati": ["@product", "@index", "black76", "jaeckel"],
    "forward": ["stoll", "black76", "gatheral_book"],
    "curve": ["svensson", "nelson_siegel", "@rates", "vbk", "@futures", "stoll"],
    "smile": ["fritsch", "reinsch", "dumas", "hagan", "gatheral_book", "gj14", "zeliade", "martini_mingone", "essvi",
              "corbetta"],
    "superficie": ["gatheral_book", "gj14", "martini_mingone", "essvi", "corbetta", "mingone", "lee", "fengler"],
    "interroga": ["black76", "bs73", "gatheral_book"],
    "arbitraggio": ["carr_madan05", "durrleman", "gj14", "martini_mingone", "gjmn16", "fengler", "crw20", "lee"],
    "metodi": ["fritsch", "dumas", "hagan", "zeliade", "gj14", "martini_mingone", "essvi", "corbetta", "mingone",
               "gjmn16"],
    "export": ["gatheral_book", "gj14"],
    "densita": ["bl78", "jackwerth", "durrleman"],
    "varswap": ["ddkz", "carr_wu", "cboe_vix"],
    "localvol": ["dupire", "derman_kani", "gatheral_book"],
    "realizzata": ["burghardt", "carr_wu", "bollerslev"],
    "qualita": ["hentschel", "@product", "stoll"],
    "oi": ["npp05", "pan_poteshman"],
    "sentiment": ["pan_poteshman", "bollen_whaley", "gpp", "han", "eos", "npp05"],
    "variazioni": ["derman_regimes", "cont_fonseca", "skiadopoulos"],
    "esposizioni": ["nppw21", "barbon"],
    "stress": ["frtb", "bcbs_stress", "derman_regimes"],
    "inv_regime": ["bollerslev", "carr_wu", "bates91", "bkm03", "derman_regimes"],
    "inv_movimento": ["burghardt", "ddkz", "black76"],
    "inv_asimmetria": ["bl78", "ait_sahalia_lo", "jackwerth", "jackwerth00", "figlewski10", "bkm03", "bates91",
                       "reiswich_wystup"],
    "inv_tempo": ["ddkz", "gatheral_book"],
    "inv_prezzo": ["carr_wu", "bollerslev", "black76"],
    "inv_applicazioni": ["jackwerth00", "bates91", "bl78", "black76"],
    "strategie": ["natenberg", "black76", "bl78", "derman_regimes", "muravyev_pearson", "wilkens03", "@product"],
}

TITLES = {
    "dati": "Dati e prezzi", "forward": "Forward e parità put-call", "curve": "Curve di tasso e dividendi",
    "smile": "Modelli di smile", "superficie": "Superficie e confini", "interroga": "Prezzi e greche",
    "arbitraggio": "Consistenza (non-arbitraggio)", "metodi": "Confronto dei metodi", "export": "Export",
    "densita": "Densità risk-neutral", "varswap": "Variance swap e indice di volatilità",
    "localvol": "Volatilità locale", "realizzata": "Volatilità realizzata", "qualita": "Qualità dei dati",
    "oi": "Open interest e volumi", "sentiment": "Sentiment e flussi dall'open interest", "variazioni": "Variazioni tra date e PCA", "esposizioni": "Esposizioni gamma/vega",
    "stress": "Scenari di stress",
    "inv_regime": "Investimento – sintesi del regime", "inv_movimento": "Investimento – movimento atteso",
    "inv_asimmetria": "Investimento – asimmetria e probabilità", "inv_tempo": "Investimento – term structure ed eventi",
    "inv_prezzo": "Investimento – VRP e costo delle coperture", "inv_applicazioni": "Investimento – applicazioni",
    "strategie": "Strategy builder: prezzi, costi e payoff",
}


# fonti che dipendono dal prodotto e dalla valuta (segnaposto di BY_MEASURE)
PRODUCT_REFS: dict[str, dict[str, list[str]]] = {
    "OEDV": {"@product": ["eurex_oedv"], "@index": ["stoxx_sd3e"], "@futures": ["eurex_divfut"]},
    "OESX": {"@product": ["eurex_oesx"], "@index": ["stoxx_sx5e"], "@futures": ["eurex_fesx", "eurex_fexd"]},
    "OSMI": {"@product": ["eurex_osmi"], "@index": ["six_smi"], "@futures": ["eurex_fsmi", "eurex_fsmd"]},
    "ODAX": {"@product": ["eurex_odax"], "@index": ["stoxx_dax"], "@futures": ["eurex_fdax"]},
    "PXA": {"@product": ["euronext_pxa"], "@index": ["euronext_index_rules"], "@futures": ["euronext_fce"]},
    "MIBO": {"@product": ["borsa_mibo"], "@index": ["borsa_ftsemib"], "@futures": ["borsa_fib", "borsa_fdiv"]},
}

# Indici settoriali EURO STOXX® (link verificati il 07/12/2026): codice → (settore, pagina opzioni, codice indice,
# future sull'indice (codice, pagina), future sui dividendi (codice, pagina) o None)
_EUREX = "https://www.eurex.com/ex-en/markets/"
_SECTORS = {
    "OESB": ("Banks", "Banks-Options-253752", "SX7E", ("FESB", "Banks-Futures-947318"),
             ("FEBD", "Banks-Dividend-Futures-946294")),
    "OEST": ("Telecommunications", "Telecommunications-Options-253946", "SXKE",
             ("FEST", "Telecommunications-Futures-947328"), ("FETD", "Telecommunications-Dividend-Futures-946326")),
    "OESF": ("Financial Services", "Financial-Services-Options-253832", "SXFE",
             ("FESF", "Financial-Services-Futures-947456"), None),
    "OESH": ("Health Care", "Health-Care-Options-253854", "SXDE", ("FESH", "Health-Care-Futures-947438"), None),
    "OESI": ("Insurance", "Insurance-Options-253874", "SXIE", ("FESI", "Insurance-Futures-947304"),
             ("FEID", "Insurance-Dividend-Futures-946286")),
    "OESY": ("Technology", "Technology-Options-253944", "SX8E", ("FESY", "Technology-Futures-947452"), None),
    "OESJ": ("Energy", "Energy-Options-2238682", "SXENP", ("FESJ", "Energy-Futures-2238550"), None),
    "OESU": ("Utilities", "Utilities-Options-253992", "SX6E", ("FESU", "Utilities-Futures-947268"),
             ("FEUD", "Utilities-Dividend-Futures-946278")),
}
for _code, (_sec, _opt, _idx, _fut, _div) in _SECTORS.items():
    R[f"eurex_{_code.lower()}"] = (f"Eurex – EURO STOXX® {_sec} Options ({_code}): specifiche del contratto e "
                                   "statistiche.", f"{_EUREX}idx/stx/sectors/eso/EURO-STOXX-{_opt}")
    R[f"stoxx_{_idx.lower()}"] = (f"STOXX – EURO STOXX® {_sec} ({_idx}): pagina indice, metodologia e dati storici.",
                                  f"https://www.stoxx.com/index/{_idx.lower()}/")
    R[f"eurex_{_fut[0].lower()}"] = (f"Eurex – EURO STOXX® {_sec} Futures ({_fut[0]}).",
                                     f"{_EUREX}idx/stx/sectors/esf/EURO-STOXX-{_fut[1]}")
    futs = [f"eurex_{_fut[0].lower()}"]
    if _div:
        R[f"eurex_{_div[0].lower()}"] = (f"Eurex – EURO STOXX® {_sec} Dividend Futures ({_div[0]}): dividendi lordi "
                                         "per anno solare.", f"{_EUREX}did/eqt-idx-div-fut/EURO-STOXX-{_div[1]}")
        futs.append(f"eurex_{_div[0].lower()}")
    PRODUCT_REFS[_code] = {"@product": [f"eurex_{_code.lower()}"], "@index": [f"stoxx_{_idx.lower()}"],
                           "@futures": futs}
del _code, _sec, _opt, _idx, _fut, _div, futs

RATE_REFS: dict[str, list[str]] = {
    "EUR": ["ecb_yc", "ecb_estr", "ecb_portal"],
    "CHF": ["snb_spot", "snb_saron", "six_saron"],
}
_CURRENCY = {"OEDV": "EUR", "OESX": "EUR", "OSMI": "CHF", "ODAX": "EUR"}


def keys(measure: str, product: str | None = None) -> list[str]:
    """Chiavi della bibliografia di una misura, con i segnaposto espansi per il prodotto (default OEDV)."""
    code = (product or "OEDV").upper()
    prod_refs = PRODUCT_REFS.get(code, {})
    try:
        from .products import get_product
        ccy = get_product(code).currency
    except KeyError:
        ccy = _CURRENCY.get(code, "EUR")
    out: list[str] = []
    for k in BY_MEASURE.get(measure, []):
        exp = RATE_REFS.get(ccy, []) if k == "@rates" else prod_refs.get(k, []) if k.startswith("@") else [k]
        out += [x for x in exp if x not in out]
    return out


def items(measure: str, product: str | None = None) -> list[tuple[str, str | None]]:
    return [R[k] for k in keys(measure, product)]


def markdown(measure: str, product: str | None = None) -> str:
    out = []
    for cit, url in items(measure, product):
        out.append(f"- {cit}" + (f" [link]({url})" if url else " *(senza link stabile)*"))
    return "\n".join(out)


def full_markdown(product: str | None = None) -> str:
    """Bibliografia completa raggruppata per misura (notebook e report)."""
    return "\n\n".join(f"**{TITLES[m]}**\n\n{markdown(m, product)}" for m in BY_MEASURE)


def verify(timeout=20) -> list[tuple[str, str, int | str]]:
    """Controlla gli URL (stato HTTP). Restituisce le voci con esito diverso da 2xx/3xx."""
    import requests
    bad = []
    for k, (_, url) in R.items():
        if not url:
            continue
        try:
            r = requests.get(url, timeout=timeout, allow_redirects=True, stream=True,
                             headers={"User-Agent": "Mozilla/5.0 (volsurf link check)"})
            code = r.status_code
            r.close()
        except Exception as exc:  # pragma: no cover - rete
            code = type(exc).__name__
        if not (isinstance(code, int) and code < 400):
            bad.append((k, url, code))
    return bad
