# load_discharge_data.py
import pandas as pd

def cargar():
    q = pd.read_csv("glofas_punto.csv", index_col=0, parse_dates=True)["Q"]
    d = q.to_frame()
    d["year"]  = d.index.year
    d["month"] = d.index.month
    d["doy"]   = d.index.dayofyear
    return d