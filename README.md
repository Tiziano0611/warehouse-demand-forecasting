# Previsione dei volumi di magazzino e pianificazione del personale

![Python](https://img.shields.io/badge/Python-pandas%20%7C%20scikit--learn-blue) ![Tecniche](https://img.shields.io/badge/serie%20storiche-forecasting-orange) ![Dati](https://img.shields.io/badge/dati-reali%20(UCI)-green)

Previsione giornaliera delle **righe d'ordine da preparare** in un magazzino e-commerce e traduzione della
previsione in **numero di operatori di picking** per turno. Dati reali di un e-commerce britannico
(Online Retail II, 2009-2011), con un forte picco autunnale in cui i volumi raddoppiano.

Il progetto nasce dalla mia esperienza in logistica: la domanda vera non è "quanto è precisa la previsione?"
ma **"quante persone metto in turno la prossima settimana?"**.

➡️ **[Apri il notebook con tutti i risultati](notebooks/previsione_volumi_magazzino.ipynb)**

---

## Scenario

Ogni sabato il responsabile di magazzino pianifica i turni della settimana successiva (domenica-venerdì).
Sottostimare significa ordini in ritardo e straordinari; sovrastimare significa ore pagate e non lavorate.

![Volumi settimanali](images/01_volumi_settimanali.png)

## Approccio

- **Serie storica** di righe d'ordine giornaliere sui giorni operativi (chiusure e festività gestite esplicitamente).
- **Backtest a origine mobile:** ogni sabato del 2011 il modello viene riaddestrato con i soli dati disponibili
  e prevede la settimana successiva, esattamente come accadrebbe in produzione.
- **5 metodi a confronto**: tre metodi "da planner" (stesso giorno della settimana scorsa, media delle ultime
  4 settimane, anno scorso × crescita), un modello di **gradient boosting** con variabili di calendario,
  ritardi, livello recente e chiusure, e la **combinazione** di modello e metodo "anno scorso × crescita".
- **Metriche:** MAE, WAPE e bias, sul periodo di test giugno-dicembre 2011 e in particolare nel picco.
- **Dalla previsione ai turni:** curva straordinari vs ore inattive al variare del margine di sicurezza.

## Risultati

| Metodo | WAPE test (giu-dic) | WAPE picco (set-nov) | Bias picco |
|---|---|---|---|
| Stesso giorno settimana scorsa | 26,3% | 24,3% | -5,8% |
| Media ultime 4 settimane | 24,7% | 24,6% | **-15,4%** |
| Anno scorso × crescita | 25,3% | 23,3% | +0,1% |
| Gradient boosting | 22,7% | 20,4% | -6,3% |
| **Combinazione** | **22,0%** | **19,9%** | -3,1% |

La media delle ultime settimane, il metodo più diffuso, **sottostima il picco del 15%** perché insegue la crescita
in ritardo. La combinazione riduce l'errore soprattutto quando conta di più. A livello settimanale l'errore
scende all'11%.

![Previsione vs reale](images/03_previsione_vs_reale.png)

**Tradotto in ore di lavoro:** a parità di ore di straordinario, pianificare con il modello richiede il
**17-19% di ore inattive in meno** rispetto alla media a 4 settimane. Nel picco di ottobre-novembre, con un margine
scelto sui mesi precedenti, i giorni sotto organico scendono dal 27% al 10%.

![Trade-off turni](images/04_tradeoff_turni.png)

## Limiti e prossimi passi

- Solo due anni di storico: il modello ha visto un solo picco precedente.
- Mancano informazioni che in azienda ci sono: calendario promozionale, ordini dei grandi clienti in arrivo.
- La produttività (500 righe per operatore per turno) è un'ipotesi da sostituire con il dato reale.
- Prossimi passi: previsioni separate B2B/B2C, modelli SARIMAX con regressori, previsione oraria per le ondate di picking.

## Struttura del progetto

```
├── notebooks/previsione_volumi_magazzino.ipynb  # analisi completa
├── src/forecasting.py                           # serie storica, metodi, variabili, backtest, metriche
├── src/plot_style.py                            # stile comune dei grafici
├── scripts/download_data.py                     # scarica il dataset pubblico
└── images/                                      # grafici usati in questo README
```

## Come riprodurre

```bash
git clone https://github.com/Tiziano0611/warehouse-demand-forecasting.git
cd warehouse-demand-forecasting
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook notebooks/previsione_volumi_magazzino.ipynb
```

## Dati

[Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), UCI Machine Learning Repository
(Chen, 2019, licenza CC BY 4.0). Transazioni dal 01/12/2009 al 09/12/2011; 603 giorni operativi.

---

<details>
<summary>🇬🇧 English summary</summary>

Daily forecasting of warehouse picking workload (order lines) for a UK online retailer, with a rolling-origin
weekly backtest that mimics real shift planning. Compares planner-style baselines with a gradient boosting model
and a forecast combination: in the autumn peak WAPE drops from 24.6% to 19.9% and bias from -15% to -3%.
Forecasts are translated into picker headcount; at equal overtime, the model needs 17-19% fewer idle hours
than the common "last 4 weeks average" approach.
</details>
