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

![Cruscotto di ImplyVol: superficie di volatilità implicita di OESX al 04/12/2026](docs/img/cruscotto.png)
*Il cruscotto su OESX (EURO STOXX 50), business date 04/12/2026: indicatori con la variazione sul giorno
precedente, superficie 3D calibrata con SVI senza arbitraggio e punti di mercato, struttura per scadenza e skew.*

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
Sei sezioni, scelte dalla barra di navigazione in alto. Ogni pannello ha una **definizione** (cosa misura, formula,
ipotesi), una **spiegazione dei numeri del giorno** e la **bibliografia** con i link.

| sezione | analisi disponibili |
|---|---|
| **Cruscotto** | sette indicatori (spot, vol ATM 1M / 1Y / 5Y, skew 1Y 90–110, forward e dividend yield 1Y) con la variazione rispetto alla data precedente; superficie 3D interattiva (vol implicita o Δ sulla data precedente, punti di mercato, viste predefinite, asse √T); struttura per scadenza a 90 / 100 / 110%; skew per tenor; smile; matrice |
| **Superficie** | *Dati e forward*: catena delle opzioni, forward e fattori di sconto dalla parità put-call, confronto con i future · *Curve*: tassi, forward, dividend yield e valore attuale dei dividendi impliciti, confronto con future sui dividendi e curva ufficiale della valuta, repo implicito, dividendi per periodo · *Smile* per scadenza con i punti di mercato · *Matrice / superficie 3D*: griglia standard o matrice di mercato 1M–10Y × 80–120%, celle quotate, interpolate o estrapolate · *Interroga*: vol, prezzi Black-76 e greche per strike (in punti o in % di moneyness) e per data o tenor · *Consistenza*: butterfly, calendar, vertical spread e ali di Lee, sul modello e sui prezzi grezzi · *Confronto metodi*: errore e arbitraggi di tutti i modelli · *Export e report*: ZIP per i pricer, report HTML e Markdown |
| **Analisi** | *Densità e probabilità* risk-neutral (Breeden–Litzenberger) · *Var swap / indice vol* (replica model-free Carr–Madan, metodologia CBOE) · *Vol locale / forward* (Dupire) · *Realizzata vs implicita*: cono di volatilità, premio per il rischio di volatilità, beta spot-vol |
| **Mercato** | *Qualità dati*: completezza, prezzi stantii, vincoli di prezzo, outlier di parità · *OI e volumi* per strike e scadenza, put/call ratio, max pain · *Sentiment e flussi OI*: put/call ratio su OI, valore, delta e volume, quota di put OTM, put/call wall, semaforo con percentili storici, flussi tra date classificati con la vol implicita della serie (Bollen–Whaley), sintetici call+put, registro dei blocchi · *Variazioni tra date*: Δ della superficie, sticky strike e sticky moneyness, serie storiche, PCA, download dello storico |
| **Rischio** | *Esposizioni* gamma e vega dei dealer (due convenzioni) · *Stress*: shock paralleli, di skew e di term structure, con l'impatto sui prezzi |
| **Bibliografia** | tutte le fonti per misura, con DOI verificati su doi.org e Crossref (`references.verify()` ricontrolla i link) |

Nella barra laterale: sottostante e data, metodo di costruzione, trattamento delle ali e del lato lungo, moneyness
K/F (forward) o K/S (spot), sconto (implicito dalla parità, curva ufficiale o tasso overnight), filtri sui punti, spot
forzato e import CSV. Tema scuro in `.streamlit/config.toml`.

## Notebook
Un notebook per prodotto: `notebooks/NN_<CODE>_vol_surface.ipynb` (01 OEDV, 02 OESX, 03 OSMI, 04 ODAX), generati da
`notebooks/build_notebook.py` e da aprire in VS Code o Jupyter. Nel repository sono **senza output**: alla prima
esecuzione scaricano i dati dell'ultima data disponibile. Ripercorrono la costruzione della superficie passo per
passo, con definizione, commento dei numeri e bibliografia in ogni sezione:

1. Dati: catena delle opzioni e spot
2. Forward, fattori di sconto e dividendi impliciti; curve implicite e confronto con future e curva ufficiale
3. Volatilità implicite grezze
4. Qualità dei dati
5. Metodi di costruzione dello smile, dal più semplice al più strutturato, con il confronto
6. Matrice di volatilità e confini non quotati (estrapolazione)
7. Consistenza finanziaria (assenza di arbitraggio) e lettura della superficie
8. Interrogazione per strike e scadenza
9. Analisi: densità risk-neutral, variance swap e indice di volatilità, vol locale e forward, realizzata vs implicita
10. Mercato e rischio: open interest e volumi, esposizioni gamma/vega, stress, sentiment e flussi OI
11. Variazioni tra date
12. Export per i pricer (ZIP in `data/export/`)
13. Bibliografia completa

```bash
python notebooks/build_notebook.py all      # rigenera i quattro notebook (oppure: ... OESX)
python -m nbconvert --to notebook --execute --inplace notebooks/02_OESX_vol_surface.ipynb
```
I notebook usano il tema chiaro dei grafici (`charts.set_theme("light")`).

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
