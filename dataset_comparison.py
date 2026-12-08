import pandas as pd

# 1. Cargar datos exactamente como en tu proyecto
q = pd.read_csv("glofas_punto.csv", parse_dates=["date"])
z = pd.read_csv("guri_dahiti.csv", sep=";", parse_dates=["datetime"])
z = z.rename(columns={"datetime": "date", "wse": "level"})

q["ym"] = q["date"].dt.to_period("M")
z["ym"] = z["date"].dt.to_period("M")

# 2. Promedio mensual de GloFAS y conteo/promedio de DAHITI
Qm = q.groupby("ym")["Q"].mean().rename("I")
g = z.groupby("ym")["level"]
Zm_raw = g.mean().rename("z")
nobs = g.size().rename("n_obs")

# 3. Construir tabla comparativa por año y mes
df = pd.DataFrame({"I": Qm, "z_raw": Zm_raw, "n_obs": nobs}).reset_index()
df["year"] = df["ym"].dt.year
df["month"] = df["ym"].dt.month

# Filtrar al periodo solapado con GloFAS (1992-2025)
df = df[df["I"].notna()].copy()

# 4. Resumen por mes calendario (1 a 12)
resumen = []
for m in range(1, 13):
    sub = df[df["month"] == m]
    anios_glofas = sub["I"].notna().sum()
    anios_dahiti_total = sub["z_raw"].notna().sum()
    meses_1_obs = (sub["n_obs"] == 1).sum()
    sin_datos_dahiti = sub["z_raw"].isna().sum()
    n_m_final = (sub["n_obs"] >= 1).sum()

    resumen.append({
        "mes": m,
        "anios_GloFAS": anios_glofas,
        "DAHITI_sin_filtro": anios_dahiti_total,
        "sin_dato_DAHITI": sin_datos_dahiti,
        "meses_nobs_1": meses_1_obs,
        "n_m_final": n_m_final,
    })

tabla_nm = pd.DataFrame(resumen)
print(tabla_nm.to_string(index=False))
print(f"\nRango de n_m final: min = {tabla_nm['n_m_final'].min()}, max = {tabla_nm['n_m_final'].max()}")