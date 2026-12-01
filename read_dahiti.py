import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "guri_dahiti.csv",         
    sep=";",
    parse_dates=["datetime"],
    index_col="datetime",
) #dataframe con index de tipo datetime

print(df.head(5)) #ver primeras 5 filas
print(df.describe()) #resumen estadístico de cada columna numérica
print(df.isna().sum()) #is Not Available, para ver cuántos valores faltantes hay en cada columna

print("Inicio:", df.index.min())
print("Fin:   ", df.index.max())
#print("Duración:", df.index.max() - df.index.min())

anios = (df.index.max() - df.index.min()).days / 365.25
print(f"Duración: {anios:.1f} años")

print("N.º de mediciones:", len(df))

dt = df.index.to_series().diff().dt.days #diferencia en dias entre cada medicion
print(dt.describe())
print(dt.nlargest(10)) #mayores huecos entre mediciones
#En general pasan 9 dias entre cada medicion. El maximo fue de 69 y la media son 11 dias

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df.index, df["wse"], lw=0.8)
ax.plot(df.index, df["wse"], lw=0.8, label="DAHITI")
ax.axhline(240, color="r", ls="--", label="Mínimo operativo (240 m)")
ax.axhline(271, color="g", ls="--", label="Normal (271 m)")
ax.set_ylabel("Cota (m s.n.m.)")
ax.legend()
ax.set_title("Nivel del embalse de Guri (DAHITI, 1992-2026)")
ax.set_xlabel("Año")
ax.grid(alpha=0.3)
#fig.savefig("guri_nivel.png", dpi=200, bbox_inches="tight")
plt.show()