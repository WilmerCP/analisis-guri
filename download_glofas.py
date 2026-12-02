
import cdsapi
import os

client = cdsapi.Client(
    url="https://ewds.climate.copernicus.eu/api"
)
dataset = "cems-glofas-historical"

year= "2019"

os.makedirs("data", exist_ok=True)

request = {
    "system_version": ["version_4_0"],
    "hydrological_model": ["lisflood"],
    "product_type": ["consolidated"],
    "timespan": ["time_mean"],
    "variable": ["average_river_discharge_in_the_last_24_hours"],
    "year": [year],
    "month": [f"{m:02d}" for m in range(1, 13)],
    "day": [f"{d:02d}" for d in range(1, 32)],
    "data_format": "grib2",
    "download_format": "unarchived",
    "area": [7.7, -63, 7.55, -62.85],
}

client.retrieve(dataset, request).download(f"data/glofas_{year}.grib")

print(f"Listo: {year}")
