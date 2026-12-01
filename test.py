import numpy as np
import pandas as pd

df = pd.read_csv(
    "guri_dahiti.csv",         
    sep=";",
    parse_dates=["datetime"],
    index_col="datetime",
) #dataframe con index de tipo datetime

#Agrupar mediciones por mes, promediar cada uno, interpolar valores faltantes
wse_m = df["wse"].resample("MS").mean().interpolate()

RHO, G = 1000.0, 9.81 # densidad, gravedad
ETA = 0.90            # eficiencia global turbina-generador
Q = 4800.0            # m3/s (constante, de EDELCA)
Z_DESC = 125.0        # cota de descarga (m): parámetro a calibrar
P_MAX = 10_000.0      # MW instalados

H = wse_m - Z_DESC                       # altura neta (m)
P = ETA * RHO * G * Q * H / 1e6          # MW
P = P.clip(upper=P_MAX) # no sobrepasar la capacidad instalada

P_MEAN = P.mean()

print(f"Potencia media: {P_MEAN:.0f} MW")
print(f"Energía anual media: {P_MEAN*8760/1000:.0f} GWh/año")
FC = P_MEAN / P_MAX
print(f"Factor de capacidad: {FC:.1%}")