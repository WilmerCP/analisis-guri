import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt

# ---------- 1. Cargar datos y sacar un valor por año para un mes ----------
df = pd.read_csv("glofas_punto.csv", parse_dates=["date"])   # ajusta nombre de archivo y columna de fecha
col = "Q"                                          # tu columna de caudal

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

mm = df.groupby(["year", "month"])[col].mean().reset_index()
x = mm.loc[mm["month"] == 3, col].values               # marzo
print("n =", len(x), "| mínimo =", x.min())            # el mínimo debe ser > 0

# ---------- Funciones de ajuste (cada una devuelve parámetros, ll, convergió) ----------
def fit_lognorm(x):
    y = np.log(x)
    mu, sigma = y.mean(), y.std(ddof=0)
    ll = np.sum(stats.lognorm.logpdf(x, s=sigma, scale=np.exp(mu)))
    return (mu, sigma), ll, True

def fit_gamma(x):
    def nll(theta):
        return -np.sum(stats.gamma.logpdf(x, a=np.exp(theta[0]), scale=np.exp(theta[1])))
    k0 = x.mean()**2 / x.var()
    s0 = x.var() / x.mean()
    res = optimize.minimize(nll, x0=[np.log(k0), np.log(s0)], method="Nelder-Mead")
    return tuple(np.exp(res.x)), -res.fun, res.success

def fit_weibull(x):
    def nll(theta):
        return -np.sum(stats.weibull_min.logpdf(x, c=np.exp(theta[0]), scale=np.exp(theta[1])))
    res = optimize.minimize(nll, x0=[np.log(2.0), np.log(x.mean())], method="Nelder-Mead")
    return tuple(np.exp(res.x)), -res.fun, res.success

# ---------- Bucle sobre los 12 meses ----------
rows = []
params = {}   # guardamos los parámetros de cada mes para usarlos después en el Monte Carlo

for m in range(1, 13):
    x = mm.loc[mm["month"] == m, col].values
    assert x.min() > 0, f"Mes {m}: hay caudales <= 0"

    p_l, ll_l, ok_l = fit_lognorm(x)
    p_g, ll_g, ok_g = fit_gamma(x)
    p_w, ll_w, ok_w = fit_weibull(x)

    lls = {"Lognormal": ll_l, "Gamma": ll_g, "Weibull": ll_w}
    orden = sorted(lls, key=lls.get, reverse=True)       # de mayor a menor ll
    ganadora = orden[0]
    ventaja = lls[orden[0]] - lls[orden[1]]               # ventaja sobre la segunda

    params[m] = {"Lognormal": p_l, "Gamma": p_g, "Weibull": p_w}
    rows.append({
        "mes": m, "n": len(x),
        "media": x.mean(), "cv": x.std(ddof=1) / x.mean(),
        "ll_logn": ll_l, "ll_gamma": ll_g, "ll_weib": ll_w,
        "ganadora": ganadora, "ventaja": ventaja,
        "convergio": ok_g and ok_w,
    })

tabla = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(tabla.round(2).to_string(index=False))
print("\nVictorias por distribución:")
print(tabla["ganadora"].value_counts())
print("\nMeses con ventaja < 2 (empate práctico):", tabla.loc[tabla["ventaja"] < 2, "mes"].tolist())

tabla.to_csv("ajuste_12_meses.csv", index=False)

# ---------- Parámetros de los 12 meses (para pegar en monte_carlo.py) ----------
print("\nPARAMS = {")
for m in range(1, 13):
    items = ", ".join(f'"{f}": ({float(a)!r}, {float(b)!r})' for f, (a, b) in params[m].items())
    print(f"    {m}: {{{items}}},")
print("}")
print("\nWINNER =", dict(zip(tabla["mes"], tabla["ganadora"])))