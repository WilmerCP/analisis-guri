import os
import cdsapi

client = cdsapi.Client(url="https://ewds.climate.copernicus.eu/api")

dataset = "cems-glofas-historical"
os.makedirs("data", exist_ok=True)

ANIO_INICIO = 1994
ANIO_FIN = 2023          # inclusive
BLOQUE = 6               # años por solicitud (prueba 5-8)

for inicio in range(ANIO_INICIO, ANIO_FIN + 1, BLOQUE):
    fin = min(inicio + BLOQUE - 1, ANIO_FIN)
    anios = [str(y) for y in range(inicio, fin + 1)]

    output = f"data/glofas_{inicio}_{fin}.grib"
    if os.path.exists(output):
        print(f"Ya existe, saltando: {inicio}-{fin}")
        continue

    request = {
        "system_version": ["version_4_0"],
        "hydrological_model": ["lisflood"],
        "product_type": ["consolidated"],
        "timespan": ["time_mean"],
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "year": anios,
        "month": [f"{m:02d}" for m in range(1, 13)],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "data_format": "grib2",
        "download_format": "unarchived",
        "area": [7.7, -63, 7.55, -62.85],
    }

    print(f"Descargando {inicio}-{fin}...")
    try:
        client.retrieve(dataset, request).download(output)
        print(f"Listo: {inicio}-{fin}")
    except Exception as e:
        print(f"Falló {inicio}-{fin}: {e}")

print("Descargas finalizadas.")