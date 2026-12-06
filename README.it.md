# ImplyVol – superfici di volatilità implicita da opzioni quotate Eurex

[English](README.md) · **Italiano**

App Streamlit e notebook Jupyter costruiti sul package Python `volsurf`. Testato con Python 3.14 su Windows.

Sottostanti disponibili (opzioni su indice Eurex, europee, settlement EOD):

| codice | indice | valuta | valore del punto | future collegati |
|---|---|---|---|---|
| OEDV | EURO STOXX® Select Dividend 30 | EUR | 10 | FEDV, FD3D (dividendi) |
| OESX | EURO STOXX 50® | EUR | 10 | FESX, FEXD (dividendi) |
| OSMI | SMI® | CHF | 10 | FSMI, FSMD (dividendi) |
| ODAX | DAX® (total return) | EUR | 5 | FDAX |

Il codice è predisposto per altre valute e per le azioni (vedi *Aggiungere un sottostante*).

## Avvio rapido
```bash
git clone https://github.com/acaforio/implyvol.git && cd implyvol
pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py   # app interattiva (Windows: oppure doppio clic su avvia_app.bat)
# notebook: un file per prodotto, notebooks/NN_<CODE>_vol_surface.ipynb (01 OEDV, 02 OESX, 03 OSMI, 04 ODAX),
# da aprire in VS Code (kernel Python 3.14); si rigenerano con: python notebooks/build_notebook.py all
python -m pytest                            # test
```

## L'app
- **Cruscotto** (pagina iniziale): indicatori chiave con variazione rispetto alla data precedente, superficie 3D
  interattiva (vol implicita o Δ vs data precedente, punti di mercato sovrapposti, viste predefinite, asse √T),
  struttura per scadenza, skew, smile e matrice.
- **Superficie · Analisi · Mercato · Rischio**: i pannelli di dettaglio, ognuno con definizione, spiegazione
  dell'output e **📚 Bibliografia e link**.
- **Mercato → Sentiment e flussi OI**: put/call ratio (contratti, valore, delta), quota di put OTM, put/call wall,
  delta netto dell'OI, skew e inclinazione grezzi con percentile storico; flussi tra due date classificati con la vol
  implicita della serie (Bollen–Whaley), riconoscimento dei sintetici call+put, registro dei blocchi
  (`volsurf/analytics/sentiment.py`).
- **Bibliografia**: tutte le fonti per misura (DOI verificati su doi.org/Crossref; `volsurf/references.py`,
  `references.verify()` ricontrolla i link).
- Tema scuro in `.streamlit/config.toml`; i grafici del notebook usano `charts.set_theme("light")`.

## Uso da Python
```python
from datetime import date
from volsurf import pipeline, curves
from volsurf.surface import SurfaceSettings

md = pipeline.load_market("OESX", date(2026, 12, 4), discount="pcp")   # "pcp" | "curve" | "overnight"
vs = pipeline.build(md, SurfaceSettings(method="svi_af"))
vs.query(strike=5500, expiry=date(2027, 12, 17))       # vol, prezzi Black-76, greche, stato del punto
vs.query(moneyness=0.9, tenor="2Y")
md.fwd                                                  # forward, DF, tasso, dividend yield per scadenza
curves.pillar_curves(md.fwd, md.spot, md.external.rates)  # curve su tenor standard (+ curva della valuta)
```

## Fonte dati
- **Opzioni**: API pubblica statistiche Eurex (prezzi di settlement EOD, OI, volumi) –
  `https://www.eurex.com/api/v1/overallstatistics/<productId>`. Circa 2 mesi di date disponibili;
  ogni risposta è salvata in `data/cache/<CODE>/<data>/`, quindi lo storico cresce nel tempo.
  Di default si usano solo le scadenze mensili (`Product.contract_types`).
- **Spot**: file STOXX con gli ultimi 3 mesi (`h_3m<indice>.txt`: SD3E, SX5E, DAX), unito a
  `data/cache/spot/<INDICE>.csv`; per lo SMI la chiusura dell'indice pubblicata da Eurex. Storici più lunghi
  importabili da CSV (barra laterale dell'app).
- **Tassi**: EUR dalla BCE (curva AAA Svensson ed €STR), CHF dalla BNS (tassi spot della Confederazione e SARON).
  Servono per il confronto e per lo sconto alternativo: il default (`pcp`) ricava il fattore di sconto dalla parità
  put-call.

## Struttura
| modulo | contenuto |
|---|---|
| `volsurf/products.py` | registro sottostanti (aggiungere qui i prossimi) |
| `volsurf/data/` | client Eurex con cache, spot (STOXX/Eurex/CSV), curve dei tassi per valuta, controlli qualità |
| `volsurf/black.py` | Black-76: prezzi, greche, vol implicita |
| `volsurf/forwards.py` | forward/DF/dividendi impliciti dalla parità put-call |
| `volsurf/quotes.py` | punti IV OTM, filtri, pesi |
| `volsurf/models/` | interp (lineare/PCHIP/cubica/smoothing), polinomi, SABR, SVI, SVI senza arbitraggio (`svi_af`, default), SSVI, eSSVI |
| `volsurf/surface.py` | superficie interrogabile, estrapolazione (ali, breve, lungo), griglie |
| `volsurf/arbitrage.py` | butterfly, calendar, vertical, Lee – su modello e su dati grezzi |
| `volsurf/diagnostics.py` | schede descrittive (definizione/esito/interpretazione/gravità/azione), report HTML/MD |
| `volsurf/history.py` | variazioni tra date, stickiness, serie storiche, PCA |
| `volsurf/analytics/` | densità e probabilità, var swap, vol locale, realizzata, OI, esposizioni, stress |
| `volsurf/export.py` | pacchetto ZIP (CSV + JSON) per i pricer |

## Aggiungere un sottostante
1. Aprire la pagina prodotto Eurex, scheda *Statistics*: il JSON `data-product` contiene `productId`.
2. Aggiungere un `Product` in coda a `volsurf/products.py`: moltiplicatore, tick, valuta, esercizio, tipo di indice
   (prezzo / total return), fonte dello spot, tipi di scadenza, future collegati.
3. Valuta nuova: un loader della curva in `volsurf/data/rates.py` (`SOURCES`); senza, si usa lo sconto implicito.
4. Riferimenti bibliografici del prodotto in `volsurf/references.py` (`PRODUCT_REFS`).
5. Opzioni americane (azioni): la pipeline si ferma con un messaggio esplicito finché non è implementata la
   de-americanizzazione dei prezzi.

Al primo avvio la cartella `data/cache/` è vuota: l'app scarica la data più recente e, dal pannello
*Mercato → Variazioni tra date*, lo storico disponibile su Eurex (circa 2 mesi). Le date già scaricate non vengono
richieste di nuovo.

## Versione e crediti
**ImplyVol 1.0.0** · Python 3.14 · Streamlit · Plotly · Sviluppato da
[Alessandro Caforio](https://www.linkedin.com/in/alessandrocaforio/) (con supporto AI).
La versione è definita solo in `volsurf/__init__.py` (`__version__`, versionamento semantico).
Per citare il progetto: [`CITATION.cff`](CITATION.cff).

## Licenza
[Apache License 2.0](LICENSE). Chi ridistribuisce il codice o ne crea opere derivate deve conservare il file
[`NOTICE`](NOTICE) con i crediti.

## Avvertenze
- ImplyVol è uno strumento di analisi e di ricerca. **Non è consulenza finanziaria** né una raccomandazione di
  investimento, e non è garantita l'esattezza dei risultati. Prima di usare superfici e prezzi in produzione vanno
  validati in modo indipendente.
- Il repository contiene solo codice e **non distribuisce dati di mercato**. I dati sono scaricati al momento dalle
  fonti pubbliche (Eurex, STOXX, BCE, BNS), restano di proprietà dei rispettivi titolari e sono soggetti alle loro
  condizioni d'uso, che l'utente è tenuto a rispettare.
- I nomi degli indici e dei prodotti sono marchi dei rispettivi titolari (vedi [`NOTICE`](NOTICE)). ImplyVol non è
  affiliato né approvato da nessuna di queste società.
