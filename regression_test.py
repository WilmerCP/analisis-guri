import numpy as np
import pandas as pd
from scipy import stats

# ---------- 1. Datos mensuales ----------
q = pd.read_csv("glofas_punto.csv", parse_dates=["date"])

z = pd.read_csv("guri_dahiti.csv", sep=";", parse_dates=["datetime"])
z = z.rename(columns={"datetime": "date", "wse": "level"})

q["ym"] = q["date"].dt.to_period("M")
z["ym"] = z["date"].dt.to_period("M")

Qm = q.groupby("ym")["Q"].mean().rename("I")

g = z.groupby("ym")["level"]
Zm = g.mean().rename("z")
nobs = g.size().rename("n_obs")
print(nobs.describe())
print("Meses con 1 sola observación:", (nobs == 1).sum(), "de", len(nobs))


# al menos 1 observación por mes
Zm = Zm[nobs >= 1]

# ---------- 1b. Tabla d con predictores ----------
# Serie completa de caudal con índice mensual continuo (necesario para rolling/shift)
full = Qm.reindex(pd.period_range(Qm.index.min(), Qm.index.max(), freq="M"))

pred = pd.DataFrame({
    "I":     full,
    "Iprev": full.shift(1),
    "I3":    full.rolling(3).mean(),
    "I6":    full.rolling(6).mean(),
})

d = pred.join(Zm, how="inner").dropna().reset_index()
d = d.rename(columns={"index": "ym"})
d["year"] = d["ym"].dt.year
d["month"] = d["ym"].dt.month
print("Meses solapados GloFAS-DAHITI:", len(d))

# ---------- 2. R² y R² de validación cruzada (LOO) ----------
def r2_loo(x, y):
    n = len(x); pr = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        b, a = np.polyfit(x[m], y[m], 1)
        pr[i] = a + b * x[i]
    return 1 - np.sum((y - pr) ** 2) / np.sum((y - y.mean()) ** 2)

rows = []
for m in range(1, 13):
    s = d[d["month"] == m]
    if len(s) < 5:
        print(f"Mes {m}: n={len(s)}, insuficiente, se omite")
        continue
    y = s["z"].values
    r = {"mes": m, "n": len(s), "z_medio": y.mean(), "z_sd": y.std(ddof=1)}
    for name in ("I", "Iprev", "I3", "I6"):
        x = s[name].values
        lr = stats.linregress(x, y)
        r[f"R2_{name}"] = lr.rvalue ** 2
        r[f"p_{name}"] = lr.pvalue
        r[f"Q2_{name}"] = r2_loo(x, y)
    rows.append(r)

res = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(res.round(2).to_string(index=False))

# ---------- 3. Regla de decisión ----------
res["usar_reg"] = (res["Q2_I"] > 0.3) & (res["p_I"] < 0.05)
print("\nMeses donde la regresión mensual simple es defendible:",
      res.loc[res["usar_reg"], "mes"].tolist())
print("\nMejor predictor por mes (mayor Q2):")
mejor = res[["Q2_I", "Q2_Iprev", "Q2_I3", "Q2_I6"]].idxmax(axis=1).str.replace("Q2_", "")
mejor.index = res["mes"]
print(mejor.to_string())
res.to_csv("prueba_regresion_I_z.csv", index=False)