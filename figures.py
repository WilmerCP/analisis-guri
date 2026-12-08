import pandas as pd, matplotlib.pyplot as plt
fit = pd.read_csv("ajuste_12_meses.csv")
reg = pd.read_csv("prueba_regresion_I_z.csv")
mon = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

# Şekil 2: ΔAIC entre la mejor y la segunda distribución

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.bar(fit["mes"], 2 * fit["ventaja"], color="tab:blue")
ax.axhline(4, color="red", ls="--", label="ΔAIC = 4 (tie threshold)")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(mon)
ax.set_ylabel("ΔAIC (best vs. second)"); ax.legend(); fig.tight_layout()
fig.savefig("fig_delta_aic.png", dpi=300)

# Şekil 3: Q² por predictor y mes
fig, ax = plt.subplots(figsize=(7, 3.5))
for name, lab in [("I", "I"), ("Iprev", "I_prev"), ("I6", "I6")]:
    ax.plot(reg["mes"], reg[f"Q2_{name}"], marker="o", label=lab)
ax.axhline(0, color="k", lw=0.8)
ax.axhline(0.3, color="red", ls="--", lw=0.8, label="Q² = 0.3")
ax.set_xticks(range(1, 13)); ax.set_xticklabels(mon)
ax.set_ylabel("Q² (leave-one-out)"); ax.legend(ncol=5, fontsize=8)
fig.tight_layout(); fig.savefig("fig_q2.png", dpi=300)