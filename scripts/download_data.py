"""Scarica il dataset pubblico "Online Retail II" in data/raw/online_retail_ii.parquet.

Fonte originale: UCI Machine Learning Repository, Online Retail II (Daqing Chen, 2019)
https://archive.ics.uci.edu/dataset/502/online+retail+ii  (licenza CC BY 4.0)
Transazioni 2009-2011 di un e-commerce britannico di articoli da regalo.

Lo script scarica una copia pubblicata su GitHub (pacchetto R "onlineretail2",
formato .rda) e la converte in parquet. In alternativa: scarica il file Excel
da UCI e salvalo come data/raw/online_retail_II.xlsx, lo script lo convertirà.

Uso:  python scripts/download_data.py
"""
import shutil
import ssl
from pathlib import Path
from urllib.request import urlopen

import pandas as pd


def urlretrieve(url, target):
    """Scarica un file in `target`.

    Usa i certificati del pacchetto certifi, se installato: evita l'errore
    CERTIFICATE_VERIFY_FAILED che capita con il Python di python.org su Mac.
    Scrive prima su un file .part, così un download interrotto non lascia
    un file a metà che lo script considererebbe "già presente".
    """
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = None
    target = Path(target)
    partial = target.with_name(target.name + ".part")
    with urlopen(url, context=context) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.rename(target)


URL = "https://raw.githubusercontent.com/allanvc/onlineretail2/master/data/onlineretail2.rda"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
OUT = RAW / "online_retail_ii.parquet"
COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "CustomerID", "Country"]


def from_excel(path):
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    return df.rename(columns={"Customer ID": "CustomerID"})[COLUMNS]


def from_github():
    import pyreadr  # pip install pyreadr
    rda = RAW / "onlineretail2.rda"
    if not rda.exists():
        print("scarico il dataset (~11 MB) ...")
        urlretrieve(URL, rda)
    return list(pyreadr.read_r(rda).values())[0][COLUMNS]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"già presente: {OUT}")
        return
    excel = RAW / "online_retail_II.xlsx"
    df = from_excel(excel) if excel.exists() else from_github()
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df.to_parquet(OUT, index=False)
    print(f"Salvato {OUT} ({len(df):,} righe)")


if __name__ == "__main__":
    main()
