#visualize discharge data

import matplotlib.pyplot as plt, seaborn as sns

from load_discharge_data import cargar

d = cargar()

fig, ax = plt.subplots(2, 2, figsize=(16, 9))

from matplotlib.ticker import FuncFormatter

fmt = FuncFormatter(lambda x, _: f"{x:,.0f}")

for a in [ax[0,0], ax[0,1], ax[1,0]]:
    a.yaxis.set_major_formatter(fmt)

# a) Serie completa
d["Q"].plot(ax=ax[0,0], lw=0.5)
d["Q"].rolling(365, center=True).mean().plot(ax=ax[0,0], color="r", lw=1.5, label="media móvil 365 d")
ax[0,0].set_title("Serie completa"); ax[0,0].set_ylabel("Q (m³/s)"); ax[0,0].legend()

# b) Ciclo anual: cada año sobrepuesto por día del año
for y, g in d.groupby("year"):
    ax[0,1].plot(g["doy"], g["Q"], lw=0.6, alpha=0.6)
med = d.groupby("doy")["Q"].median()
ax[0,1].plot(med.index, med.values, "k", lw=2.5, label="mediana")
ax[0,1].set_title("Ciclo anual (un trazo por año)"); ax[0,1].set_xlabel("día del año"); ax[0,1].legend()

# c) Boxplot mensual
sns.boxplot(data=d, x="month", y="Q", ax=ax[1,0], showfliers=False)
ax[1,0].set_title("Distribución por mes")

# d) Heatmap año × mes
heat = d.pivot_table(index="year", columns="month", values="Q", aggfunc="mean")
sns.heatmap(heat, cmap="viridis", ax=ax[1,1], cbar_kws={"label": "Q medio (m³/s)"})
ax[1,1].set_title("Caudal medio año × mes")

plt.tight_layout(); plt.show()