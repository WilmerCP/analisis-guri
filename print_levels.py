import numpy as np
import pandas as pd

# Inflow (GloFAS): monthly mean per (year, month)
q = pd.read_csv("glofas_punto.csv", parse_dates=["date"])
inflow = (q.groupby([q["date"].dt.year.rename("year"), q["date"].dt.month.rename("month")])["Q"]
            .mean().rename("I"))

# Level (DAHITI): monthly mean per (year, month)
z = pd.read_csv("guri_dahiti.csv", sep=";", parse_dates=["datetime"])
level = (z.groupby([z["datetime"].dt.year.rename("year"), z["datetime"].dt.month.rename("month")])["wse"]
           .mean().rename("z"))

# Keep only year-months present in both, then sort each month's levels by increasing inflow
pairs = pd.concat([inflow, level], axis=1).dropna()

print("Pairs per month:", [len(pairs.xs(m, level="month")) for m in range(1, 13)])
print("\nLEVELS = [")
for m in range(1, 13):
    zs = pairs.xs(m, level="month").sort_values("I")["z"].to_numpy()
    print("    np.array(", [round(float(v), 3) for v in zs], "),")
print("]")