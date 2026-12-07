# ImplyVol – superfici di volatilità implicita da opzioni quotate su indici (Eurex, Euronext)

[English](README.md) · **Italiano**

ImplyVol costruisce **superfici di volatilità implicita** dai prezzi ufficiali di settlement di fine giornata delle
opzioni quotate su indici, ne verifica l'**assenza di arbitraggio statico** e le prepara per il **pricing di prodotti
strutturati**. Sulla superficie offre analisi di mercato, una lettura del mercato delle opzioni orientata alle
decisioni di investimento e uno **strategy builder** con payoff, costi realistici e copertura delta.

È composto da un package Python (`volsurf`), da un'**app Streamlit** e da un **notebook Jupyter** per sottostante.
Python 3.11 o successivo; sviluppato e testato con Python 3.14 su Windows.

![Cruscotto di ImplyVol: superficie di volatilità implicita di OESX al 04/12/2026](docs/img/cruscotto.png)
*Il cruscotto su OESX (EURO STOXX 50), business date 04/12/2026: indicatori con la variazione sul giorno
precedente, superficie 3D calibrata con SVI senza arbitraggio e punti di mercato, struttura per scadenza e skew.*

## In breve
- **Forward e fattori di sconto** impliciti nella parità put-call, confrontati con i future sull'indice, i future
  sui dividendi e la curva ufficiale della valuta.
- **Modelli di superficie** dal più semplice al più strutturato: interpolazione (lineare, PCHIP, cubica, smoothing),
  polinomi, SABR, SVI, SSVI, eSSVI. Il default, `svi_af`, è SVI calibrato scadenza per scadenza senza arbitraggio
  statico, a circa 0,2 punti di vol dai prezzi di settlement.
- **Confini non quotati** (ali, lato breve e lato lungo) estrapolati in modo coerente, con ogni cella della griglia
  marcata come quotata, interpolata o estrapolata.
- **Controlli di arbitraggio**: butterfly (Durrleman), calendar, vertical spread, ali di Lee.
- **Interrogazione** della vol per strike (in punti o in % di moneyness, K/F o K/S) e per scadenza o tenor, con
  prezzi Black-76 e greche.
- **Analisi**: densità risk-neutral, variance swap, vol locale di Dupire, realizzata contro implicita, open interest,
  esposizioni dei dealer, stress, sentiment e flussi dall'OI, variazioni tra date.
- **Investimento**: cosa si aspetta il mercato delle opzioni (movimento atteso, asimmetria, eventi, costo delle
  coperture) e come usarlo per allocazione, view direzionali e coperture.
- **Strategy builder**: strutture con più gambe prezzate ai settlement, con commissioni, controvalore, copertura
  delta con il future sull'indice, payoff, probabilità di profitto e una spiegazione in parole semplici di ogni modello.
- **Export** per i pricer (griglie CSV, parametri, curve, JSON, report HTML).
- Ogni output ha una **definizione**, una **spiegazione dei numeri del giorno** e la **bibliografia** con link verificati.

## Sottostanti
Opzioni su indice Eurex, europee, settlement EOD scaricati dall'API pubblica delle statistiche Eurex:

| codice | indice | valuta | valore del punto | future collegati |
|---|---|---|---|---|
| OEDV | EURO STOXX® Select Dividend 30 | EUR | 10 | FEDV, FD3D (dividendi) |
| OESX | EURO STOXX 50® | EUR | 10 | FESX, FEXD (dividendi) |
| OSMI | SMI® | CHF | 10 | FSMI, FSMD (dividendi) |
| ODAX | DAX® (total return) | EUR | 5 | FDAX |
| OESB | EURO STOXX® Banks | EUR | 50 | FESB, FEBD (dividendi) |
| OEST | EURO STOXX® Telecommunications | EUR | 50 | FEST, FETD (dividendi) |
| OESF | EURO STOXX® Financial Services | EUR | 50 | FESF |
| OESH | EURO STOXX® Health Care | EUR | 50 | FESH |
| OESI | EURO STOXX® Insurance | EUR | 50 | FESI, FEID (dividendi) |
| OESY | EURO STOXX® Technology | EUR | 50 | FESY |
| OESJ | EURO STOXX® Energy | EUR | 50 | FESJ |
| OESU | EURO STOXX® Utilities | EUR | 50 | FESU, FEUD (dividendi) |

Le opzioni settoriali diverse da OESB sono quasi senza scambi (open interest vicino a zero): i loro settlement sono
in gran parte il modello di Eurex, quindi le superfici riproducono quel modello più che un mercato.

Opzioni su indice Euronext, europee, con **dati importati da file**:

| codice | indice | valuta | valore del punto | future collegati |
|---|---|---|---|---|
| PXA | CAC 40® (Euronext Paris) | EUR | 10 | FCE |
| MIBO | FTSE MIB (Euronext Derivatives Milan) | EUR | 2,5 | FIB, FDIV (dividendi) |

Euronext non ha un'API pubblica delle statistiche come Eurex e le sue pagine prezzi non vanno interrogate da
programmi (robots.txt e condizioni d'uso). I settlement di fine giornata si importano quindi da una fonte che si ha
il diritto di usare (file EOD con licenza, provider, broker): dalla barra laterale dell'app (*📥 Importa dati*) o in
Python con `client_for("PXA").import_chain("file.csv")`. File accettati: CSV, TXT o Excel con scadenza, call/put,
strike e prezzo di settlement e, facoltativi, data di business, open interest, volume e chiusura del sottostante
(nomi di colonna in italiano o in inglese; dettagli in `volsurf/data/filefeed.py`). Le date importate vanno in
`data/cache/` come quelle Eurex: app e notebook funzionano allo stesso modo.

## Avvio rapido
```bash
git clone https://github.com/acaforio/implyvol.git && cd implyvol
pip install -r requirements.txt               # oppure: pip install -e ".[app,notebook,dev]"
python -m streamlit run app/streamlit_app.py   # l'app (su Windows anche doppio clic su avvia_app.bat)
python -m pytest                               # test (dati sintetici, senza rete)
```

Al primo avvio la cartella `data/cache/` è vuota e l'app scarica la data più recente. Lo storico si scarica da
*Mercato → Variazioni tra date*: di default le **ultime 5 sedute** (modificabili, minimo 3, che servono al pannello
del sentiment) oppure tutte le date esposte da Eurex (circa 2 mesi). Lo stesso da riga di comando:

```bash
python -m volsurf.data.eurex OESX             # ultime 5 sedute (default)
python -m volsurf.data.eurex all --days 10    # ultime 10 sedute, tutti i prodotti
python -m volsurf.data.eurex ODAX --days all  # tutte le date disponibili
```

In Python: `client_for("OESX").history(days=5)` (oppure `days="all"`). Il default è `DEFAULT_HISTORY_DAYS` in
`volsurf/data/eurex.py` e si può cambiare per prodotto con `Product.history_days`. Le date già scaricate non vengono
richieste di nuovo, quindi lo storico locale cresce nel tempo.

## L'app
Otto sezioni, scelte dalla barra di navigazione in alto. Ogni pannello ha una **definizione** (cosa misura, formula,
ipotesi), una **spiegazione dei numeri del giorno** e la **bibliografia**.

**Barra laterale**: sottostante e data; metodo di costruzione; trattamento delle ali e del lato lungo; moneyness K/F
(forward) o K/S (spot, la convenzione delle matrici di mercato); sconto (implicito dalla parità, curva ufficiale o
tasso overnight); filtri sui punti; spot forzato; import CSV dello spot e, per Euronext, dei dati delle opzioni.

### Cruscotto
- Sette indicatori (spot, vol ATM 1M / 1Y / 5Y, skew 1Y 90–110, forward e dividend yield 1Y) con la variazione
  rispetto alla data precedente.
- Superficie 3D interattiva: vol implicita o Δ sulla data precedente, punti di mercato, viste predefinite, asse √T.
- Struttura per scadenza a 90 / 100 / 110%, skew per tenor, smile, matrice di volatilità.

### Investimento
Un percorso dall'alto in basso: *cosa si aspetta il mercato, con quale asimmetria, quando e a quale prezzo*.
- **Regime**: term structure, skew, premio per il rischio di volatilità e livello di vol con percentili storici,
  letti come descrizione dello stato e non come segnale.
- **Movimento atteso**: banda ±1σ e pareggio dello straddle ATM per scadenza, cono implicito contro cono della
  realizzata.
- **Asimmetria**: densità risk-neutral contro la lognormale alla stessa vol ATM, probabilità implicite di livelli
  scelti, risk reversal e butterfly 25Δ.
- **Quando**: varianza forward tra scadenze, con le gobbe da evento.
- **Prezzo**: premio per il rischio di volatilità e costo delle coperture.
- **Applicazioni** con input dell'utente: asset allocation, view direzionale, copertura (put, put spread, collar per
  tenor).
- Una **guida alla lettura** sempre visibile a margine, con le avvertenze (la probabilità risk-neutral non è quella
  reale, il cono misura l'ampiezza e non la direzione, storia corta).

### Strategie
- Strutture con più gambe (call, put, future, zero coupon) sulle scadenze quotate, da **14 modelli** (spread, collar,
  risk reversal, straddle/strangle, butterfly, iron condor, calendar, ratio 1×2, reverse convertible, capitale
  protetto) o modificate gamba per gamba, in lotti interi.
- Una **spiegazione in parole semplici** del modello scelto con i numeri di oggi: l'idea in una frase, i passi con il
  prezzo di ogni gamba, cosa si ottiene a scadenza per diversi livelli dell'indice, cedola o partecipazione per le
  strutture con zero coupon, quando si usa, a cosa fare attenzione.
- Ogni gamba prezzata al **settlement** della serie quotata, o sulla superficie se lo strike non è quotato
  (segnalato). **Condizioni del contratto**: valore del punto per lotto, tick, esercizio, ultimo giorno di
  negoziazione, prezzo di regolamento finale.
- **Costo eseguibile stimato**: mezzo spread in tick o in punti vol × vega e tariffario del broker (per lotto su
  opzioni e future, minimo per ordine, commissioni di chiusura e di esercizio). Sono stime: il settlement non è un
  prezzo eseguibile.
- **Controvalore** del sottostante negoziato, esposizione pesata per il delta e **copertura delta** con il future
  sull'indice (lotti, delta residuo, ribilanciamento per un movimento dell'1%, aggiunta alla strategia con un clic).
- P&L alla prima scadenza e a un orizzonte scelto (gambe più lunghe rivalutate sulla superficie, sticky moneyness o
  sticky strike), breakeven, profitto e perdita massimi, **probabilità di profitto risk-neutral**, greche in valuta,
  griglia di scenari indice × vol.

### Superficie
- *Dati e forward*: catena delle opzioni, forward e fattori di sconto dalla parità put-call, confronto con i future.
- *Curve*: tassi, forward, dividend yield e valore attuale dei dividendi impliciti, confrontati con i future sui
  dividendi e la curva ufficiale; repo implicito; dividendi per periodo.
- *Smile* per scadenza con i punti di mercato; *matrice / superficie 3D* su griglia standard o matrice di mercato
  1M–10Y × 80–120%, celle quotate, interpolate o estrapolate.
- *Interroga*: vol, prezzi Black-76 e greche per strike e per data o tenor.
- *Consistenza*: butterfly, calendar, vertical spread e ali di Lee, sul modello e sui prezzi grezzi.
- *Confronto metodi*: errore di fit e arbitraggi di tutti i modelli.
- *Export e report*: ZIP per i pricer, report HTML e Markdown.

### Analisi
- *Densità e probabilità* risk-neutral (Breeden–Litzenberger).
- *Var swap e indice di volatilità* (replica model-free Carr–Madan, metodologia CBOE).
- *Vol locale e forward* (Dupire).
- *Realizzata contro implicita*: cono di volatilità, premio per il rischio di volatilità, beta spot-vol.

### Mercato
- *Qualità dati*: completezza, prezzi stantii, vincoli di prezzo, outlier di parità.
- *OI e volumi* per strike e scadenza, put/call ratio, max pain.
- *Sentiment e flussi OI*: put/call ratio su OI, valore, delta e volume, quota di put OTM, put/call wall, semaforo con
  percentili storici, flussi tra date classificati con la vol implicita della serie (Bollen–Whaley), sintetici
  call+put, registro dei blocchi.
- *Variazioni tra date*: Δ della superficie, sticky strike e sticky moneyness, serie storiche, PCA, download dello
  storico.

### Rischio
- *Esposizioni* gamma e vega dei dealer (due convenzioni).
- *Stress*: shock paralleli, di skew e di term structure, con l'impatto sui prezzi.

### Bibliografia
Tutte le fonti per misura, con DOI verificati su doi.org e Crossref (`references.verify()` ricontrolla i link).

## Notebook
Un notebook per prodotto, `notebooks/NN_<CODE>_vol_surface.ipynb`: 01 OEDV, 02 OESX, 03 OSMI, 04 ODAX, 05–12
settoriali OESB … OESU, 13 PXA e 14 MIBO (questi due dopo l'import dei dati). Si aprono in VS Code o in Jupyter. Nel
repository sono **senza output** e alla prima esecuzione scaricano l'ultima data disponibile. Ripercorrono la
superficie passo per passo, con definizione, commento dei numeri e bibliografia in ogni sezione:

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
13. Investimento: regime, movimento atteso, asimmetria, tempi, prezzo e applicazioni
14. Strategy builder: spiegazione in parole semplici, condizioni del contratto, costi e commissioni, controvalore,
    copertura delta, payoff, probabilità di profitto, scenari
15. Bibliografia completa

I notebook si generano con `notebooks/build_notebook.py` (i file `.ipynb` non vanno modificati a mano):

```bash
python notebooks/build_notebook.py all      # rigenera tutti i notebook (oppure: ... OESX)
python -m nbconvert --to notebook --execute --inplace notebooks/02_OESX_vol_surface.ipynb
```

## Uso come libreria Python
Il package `volsurf` si installa e si usa da solo, senza app né notebook:

```bash
pip install -e .                       # solo il package (numpy, scipy, pandas, requests, plotly, …)
pip install -e ".[app]"                # + Streamlit, per l'app
pip install -e ".[notebook]"           # + nbformat/nbconvert/ipykernel, per generare ed eseguire i notebook
pip install -e ".[app,notebook,dev]"   # tutto, test compresi
```

Con l'installazione modificabile (`-e`) la cache resta in `data/cache/` del repository; con un'installazione normale
va in `~/.implyvol/cache`. La variabile d'ambiente `VOLSURF_CACHE` la sposta dove si vuole.

### Interfaccia leggera: `volsurf.lite`
Per lo studio e gli script, `volsurf.lite` richiama gli stessi moduli dell'app (stessi numeri) con funzioni semplici
che restituiscono solo **DataFrame, numeri o figure Plotly**: niente definizioni, spiegazioni, bibliografia o HTML.
Vol in **%**, maturity in anni, moneyness come frazione (0.9 = 90%) su base forward (K/F) o spot (K/S); una maturity
si indica con un tenor (`"1Y"`), una data o un numero di anni.

```python
from volsurf import lite as vl

md = vl.load("OESX")                     # ultima data disponibile (rete al primo uso, poi cache)
vs = vl.surface(md)                      # SVI senza arbitraggio (default); vl.methods() elenca gli altri
vl.matrix(vs)                            # vol % per maturity × moneyness;  vl.matrix(vs, base="spot") per K/S
vl.vol(vs, moneyness=0.9, tenor="1Y")    # una vol, in %
vl.quote(vs, strike=5500, tenor="2Y")    # prezzi Black-76 di call e put e greche
vl.forwards(md)                          # forward, DF, tasso, dividend yield per scadenza
vl.arbitrage(vs)                         # conteggio delle violazioni + RMSE del fit
vl.plot_surface(vs).show()               # superficie 3D con i punti di mercato

legs = vl.strategy_legs(vs, "Put spread", when="6M", qty=10)   # una strategia da un modello
pr = vl.strategy(vs, legs, chain=md.snapshot.chain)            # gambe ai settlement, costi, greche
vl.strategy_summary(vs, pr)                                    # premio, profitto/perdita max, breakeven, P(profitto)
```

Senza rete, su una catena sintetica (prezzi Black-76 con uno smile noto), utile per studiare i metodi:

```python
ch = vl.synthetic_chain(atm=0.20, skew=-0.12)
vs = vl.surface_from_chain(ch, spot=2500)       # qualsiasi catena: colonne expiry, cp, strike, settle
vl.compare_methods(vs, ["svi_af", "essvi", "pchip"])
```

| gruppo | funzioni |
|---|---|
| dati e superficie | `products`, `methods`, `dates`, `load`, `surface`, `synthetic_chain`, `surface_from_chain`, `chain`, `forwards`, `iv_points` |
| lettura della superficie | `vol`, `quote`, `matrix`, `status_matrix`, `smile`, `term_structure`, `skew`, `params`, `residuals` |
| controlli | `arbitrage`, `compare_methods` |
| analisi | `density`, `probabilities`, `var_swap`, `vol_index`, `local_vol`, `forward_variance`, `rr_bf`, `expected_move`, `hedge_costs`, `realized_cone` |
| strategie | `contract_terms`, `strategy_templates`, `strategy_legs`, `strategy_fees`, `strategy`, `strategy_summary`, `strategy_hedge`, `payoff`, `strategy_scenarios` |
| grafici (Plotly) | `theme`, `plot_surface`, `plot_smile`, `plot_matrix`, `plot_term_structure`, `plot_skew`, `plot_density`, `plot_forward_variance`, `plot_payoff` |

### Moduli completi
I moduli sottostanti danno accesso a tutto il resto (curve contro future e curve ufficiali, diagnostica con le
spiegazioni, storico, export):

```python
from datetime import date
from volsurf import pipeline, curves
from volsurf.surface import SurfaceSettings

md = pipeline.load_market("OESX", date(2026, 12, 4), discount="pcp")   # "pcp" | "curve" | "overnight"
vs = pipeline.build(md, SurfaceSettings(method="svi_af"))
vs.query(strike=5500, expiry=date(2027, 12, 17))         # vol, prezzi Black-76, greche, stato del punto
vs.query(moneyness=0.9, tenor="2Y")
md.fwd                                                    # forward, DF, tasso, dividend yield per scadenza
curves.pillar_curves(md.fwd, md.spot, md.external.rates)  # curve su tenor standard (+ curva della valuta)
```

## Fonti dei dati
- **Opzioni e future Eurex**: API pubblica delle statistiche, senza chiave (settlement EOD, open interest, volumi),
  `https://www.eurex.com/api/v1/overallstatistics/<productId>`. Sono disponibili circa 2 mesi di date; ogni risposta
  è salvata in `data/cache/`. Di default solo le scadenze mensili (`Product.contract_types`).
- **Opzioni Euronext (PXA, MIBO)**: settlement di fine giornata importati da file dall'utente (nessun download, vedi
  *Sottostanti*). I future collegati (FCE, FIB, FDIV) si importano allo stesso modo.
- **Spot**: file STOXX con gli ultimi 3 mesi (`h_3m<indice>.txt`) per gli indici EURO STOXX e il DAX; per lo SMI la
  chiusura dell'indice pubblicata da Eurex; per PXA e MIBO la chiusura importata con la catena. Storici più lunghi
  importabili da CSV nell'app.
- **Tassi**: EUR dalla BCE (curva AAA dell'area euro, Svensson, ed €STR); CHF dalla Banca nazionale svizzera (tassi
  spot delle obbligazioni della Confederazione e SARON). Il default (`pcp`) ricava il fattore di sconto dalla parità
  put-call; le curve esterne servono per il confronto e come sconto alternativo.

## Struttura del codice
| modulo | contenuto |
|---|---|
| `volsurf/products.py` | registro dei sottostanti (valuta, esercizio, tipo di indice, fonte dello spot, future, condizioni del contratto) |
| `volsurf/data/` | client Eurex con cache su disco, import da file (`FileClient`, `client_for`), spot, curve dei tassi per valuta, qualità dei dati |
| `volsurf/black.py` | Black-76: prezzi, greche, vol implicita |
| `volsurf/forwards.py` | forward, fattori di sconto e dividendi impliciti dalla parità put-call |
| `volsurf/quotes.py` | punti di vol implicita OTM, filtri, pesi |
| `volsurf/models/` | interpolazione, polinomi, SABR, SVI, SVI senza arbitraggio (`svi_af`, default), SSVI, eSSVI |
| `volsurf/surface.py` | superficie interrogabile, politiche di estrapolazione, griglie |
| `volsurf/arbitrage.py` | butterfly, calendar, vertical, Lee – sul modello e sui dati grezzi |
| `volsurf/curves.py` | curve implicite di tassi, forward e dividendi contro future e curve ufficiali, repo implicito |
| `volsurf/diagnostics.py` | schede descrittive (definizione, esito, interpretazione, gravità, azione), report HTML/MD |
| `volsurf/history.py` | variazioni tra date, sticky strike/moneyness, serie storiche, PCA |
| `volsurf/analytics/` | densità, var swap, vol locale, realizzata, posizionamento, esposizioni, stress, sentiment, investimento |
| `volsurf/strategy.py` | strategy builder: prezzi delle gambe, tariffario, controvalore, copertura delta, P&L, scenari, spiegazioni |
| `volsurf/export.py` | pacchetto ZIP (CSV + JSON) per i pricer |
| `volsurf/plots.py` | grafici Plotly (tema scuro per l'app, chiaro per i notebook) |
| `volsurf/lite.py` | interfaccia leggera: solo DataFrame, numeri e figure |
| `volsurf/references.py` | bibliografia per misura, con link verificati |
| `app/` | app Streamlit |
| `notebooks/build_notebook.py` | genera un notebook per prodotto |

## Aggiungere un sottostante
1. Nella pagina prodotto Eurex, scheda *Statistics*, l'attributo JSON `data-product` contiene il `productId` (anche
   per i future sull'indice e sui dividendi).
2. Aggiungere un `Product` in coda a `volsurf/products.py`: moltiplicatore, tick, valuta, esercizio, tipo di indice
   (prezzo / total return), fonte dello spot, tipi di scadenza, future collegati e le condizioni del contratto usate
   dallo strategy builder (ultimo giorno di negoziazione, regolamento finale, taglia del future di copertura).
3. Valuta nuova: un loader della curva in `volsurf/data/rates.py` (`SOURCES`); senza, si usa lo sconto implicito
   nella parità put-call.
4. Riferimenti bibliografici del prodotto in `volsurf/references.py` (`PRODUCT_REFS`).
5. Mercati senza API pubblica (es. Euronext): `exchange` e `feed="file"` nel `Product`; i dati si importano con
   `FileClient` (`volsurf/data/filefeed.py`) e `client_for(prodotto)` sceglie il client giusto ovunque.
6. Opzioni americane (azioni): la pipeline si ferma con un messaggio esplicito finché non è implementata la
   de-americanizzazione dei prezzi.

## Versione e crediti
**ImplyVol 1.1.0** · Python · Streamlit · Plotly · Sviluppato da
[Alessandro Caforio](https://www.linkedin.com/in/alessandrocaforio/) (con supporto AI).
La versione è definita solo in `volsurf/__init__.py` (`__version__`, versionamento semantico).
Per citare il progetto: [`CITATION.cff`](CITATION.cff).

## Licenza
[Apache License 2.0](LICENSE). Chi ridistribuisce il codice o ne crea opere derivate deve conservare il file
[`NOTICE`](NOTICE) con i crediti.

## Avvertenze
- ImplyVol è uno strumento di analisi e di ricerca. **Non è consulenza finanziaria** né una raccomandazione di
  investimento, e non è garantita l'esattezza dei risultati. Prima di usare superfici, prezzi e costi delle strategie
  in produzione o per operare vanno validati in modo indipendente.
- Le probabilità mostrate dall'app sono **risk-neutral** (implicite nei prezzi delle opzioni), non previsioni reali;
  i costi delle strategie sono stime, non prezzi eseguibili.
- Il repository contiene solo codice e **non distribuisce dati di mercato**. I dati sono scaricati al momento dalle
  fonti pubbliche (Eurex, STOXX, BCE, BNS) o importati dall'utente da fonti che ha il diritto di usare; restano di
  proprietà dei rispettivi titolari e sono soggetti alle loro condizioni d'uso, che l'utente è tenuto a rispettare.
- I nomi degli indici e dei prodotti sono marchi dei rispettivi titolari (vedi [`NOTICE`](NOTICE)). ImplyVol non è
  affiliato né approvato da nessuna di queste società.
