import xarray as xr
import matplotlib.pyplot as plt
import pandas as pd

ds = xr.open_dataset("data/glofas_1993.grib", engine="cfgrib")
#print(ds)
ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180))  # pasa a -180/180

#q_mean = ds["avg_dis"].mean(dim="time")
#print(q_mean.round(0).to_pandas())      # tabla 10x12 con el caudal medio por celda
#q_mean.plot()
#plt.show()

q = ds["avg_dis"].sel(latitude=7.625, longitude=-62.925, method="nearest")
q_df = q.to_series().rename("q_m3s")
q_df.index.name = "date"

print(q_df.describe())
#q_df.to_csv("guri_inflow_glofas_2025.csv")
print(q_df.groupby(q_df.index.month).mean().round(0))