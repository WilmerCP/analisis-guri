import xarray as xr
import pandas as pd
from pathlib import Path

carpeta = Path("data")
LAT, LON = 7.625, -62.925

series = []
for f in sorted(carpeta.glob("glofas_*.grib")):
    ds = xr.open_dataset(f, engine="cfgrib", backend_kwargs={"indexpath": ""})
    ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))

    q = ds["avg_dis"].sel(latitude=LAT, longitude=LON, method="nearest")
    s = q.to_series().rename("Q")
    s.index.name = "date"
    series.append(s)

    print(f.name, len(s), "días | media:", round(s.mean()))
    ds.close()

q = pd.concat(series).sort_index()
q = q[~q.index.duplicated(keep="first")]
q.to_frame().to_csv("glofas_punto.csv")
print(q.describe())