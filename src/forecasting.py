"""Serie storica dei volumi di magazzino e modelli di previsione.

Unità di misura: RIGHE D'ORDINE al giorno (= righe da prelevare a scaffale),
il driver principale del carico di lavoro di picking in un magazzino e-commerce.

Scenario operativo simulato: ogni sabato il responsabile di magazzino prepara
i turni della settimana successiva (domenica-venerdì). Quindi ogni previsione
può usare solo dati fino al sabato precedente: tutte le variabili sono
costruite con ritardi (lag) di almeno 7 giorni.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "online_retail_ii.parquet"


# ---------------------------------------------------------------------------
# Dati
# ---------------------------------------------------------------------------
def load_daily_lines(path=DATA):
    """Righe d'ordine spedibili per giorno, su calendario completo.

    Tengo TUTTI i clienti (anche quelli senza codice: il magazzino li spedisce
    comunque), tolgo duplicati, storni e codici non-prodotto. I giorni di
    chiusura (sabati, festività, pausa natalizia) restano NaN.
    """
    df = pd.read_parquet(path).drop_duplicates()
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df = df[~df["Invoice"].str.startswith("C") & (df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df[df["StockCode"].str.match(r"^\d{5}") | df["StockCode"].str.startswith("DCGS")]
    daily = df.groupby(df["InvoiceDate"].dt.normalize()).size()
    calendar = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    s = daily.reindex(calendar).astype(float)
    s.name = "lines"
    # il primo sabato (05/12/2009) è l'unico sabato lavorato: lo tratto come anomalia
    s[s.index.dayofweek == 5] = np.nan
    return s


# ---------------------------------------------------------------------------
# Modelli "da planner" (nessun addestramento)
# ---------------------------------------------------------------------------
def same_day_last_week(s):
    """Previsione = stesso giorno della settimana precedente (se chiuso, di 2 settimane fa)."""
    return s.shift(7).fillna(s.shift(14))


def mean_last_4_weeks(s):
    """Media dello stesso giorno della settimana nelle ultime 4 settimane."""
    return pd.concat([s.shift(k) for k in (7, 14, 21, 28)], axis=1).mean(axis=1)


def last_year_with_growth(s):
    """Stesso giorno dell'anno scorso (364 gg = 52 settimane, stesso giorno della settimana)
    moltiplicato per la crescita recente: ultime 4 settimane vs stesse 4 settimane dell'anno scorso.
    È il metodo che molti responsabili logistici usano in Excel. Se manca l'anno scorso
    uso la media delle ultime 4 settimane."""
    recent = s.rolling(28, min_periods=10).mean().shift(7)
    growth = recent / recent.shift(364)
    ly = s.shift(364)
    ly = ly.fillna(pd.concat([s.shift(k) for k in (357, 371)], axis=1).mean(axis=1))
    return (ly * growth).fillna(mean_last_4_weeks(s))


# ---------------------------------------------------------------------------
# Modello di machine learning
# ---------------------------------------------------------------------------
def make_features(s):
    """Variabili per ogni giorno di calendario, tutte con ritardo >= 7 giorni."""
    idx = s.index
    open_day = s.notna()
    f = pd.DataFrame(index=idx)
    f["dow"] = idx.dayofweek
    f["week_of_year"] = idx.isocalendar().week.astype(int).to_numpy()
    f["month"] = idx.month
    f["day_of_month"] = idx.day
    f["lag_7"] = s.shift(7)
    f["lag_14"] = s.shift(14)
    f["mean_4w_same_dow"] = mean_last_4_weeks(s)
    f["level_28d"] = s.rolling(28, min_periods=10).mean().shift(7)
    f["lag_364"] = s.shift(364)
    f["ly_week_level"] = s.rolling(7, min_periods=3, center=True).mean().shift(364)
    f["ly_growth"] = f["level_28d"] / f["level_28d"].shift(364)
    f["planner_forecast"] = last_year_with_growth(s)
    # effetto "recupero" dopo una chiusura e rallentamento prima di una chiusura
    # (il calendario delle chiusure è noto in anticipo)
    f["after_closure"] = (~open_day.shift(1, fill_value=True) & (f["dow"] != 6)).astype(int)
    f["before_closure"] = (~open_day.shift(-1, fill_value=True) & (f["dow"] != 4)).astype(int)
    f["days_to_christmas"] = (pd.to_datetime(idx.year.astype(str) + "-12-25") - idx).days
    return f


def rolling_origin_backtest(s, start, end, model_factory, min_train_days=150):
    """Backtest realistico: ogni sabato riaddestro il modello con i dati disponibili
    fino a quel giorno e prevedo la settimana successiva (domenica-venerdì)."""
    X_all = make_features(s)
    preds = []
    for origin in pd.date_range(start, end, freq="W-SAT"):
        week = pd.date_range(origin + pd.Timedelta(days=1), origin + pd.Timedelta(days=6))
        week = week[s.reindex(week).notna()]
        if len(week) == 0:
            continue
        train_idx = s.index[(s.index <= origin) & s.notna()]
        if len(train_idx) < min_train_days:
            continue
        model = model_factory()
        model.fit(X_all.loc[train_idx], np.log(s.loc[train_idx]))
        preds.append(pd.Series(np.exp(model.predict(X_all.loc[week])), index=week))
    return pd.concat(preds)


def gbm_factory(seed=42):
    return lambda: HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=15,
        l2_regularization=1.0, random_state=seed)


# ---------------------------------------------------------------------------
# Metriche
# ---------------------------------------------------------------------------
def metrics(actual, forecast):
    a, f = actual.align(forecast, join="inner")
    mask = a.notna() & f.notna()
    a, f = a[mask], f[mask]
    err = f - a
    return {
        "MAE (righe/giorno)": err.abs().mean(),
        "WAPE": err.abs().sum() / a.sum(),
        "Bias": err.sum() / a.sum(),
        "giorni": len(a),
    }
