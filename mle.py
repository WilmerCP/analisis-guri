import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt

# ---------- 1. Cargar datos y sacar un valor por año para un mes ----------
df = pd.read_csv("glofas_punto.csv", parse_dates=["date"])   # ajusta nombre de archivo y columna de fecha
col = "Q"                                          # tu columna de caudal

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

mm = df.groupby(["year", "month"])[col].mean().reset_index()
x = mm.loc[mm["month"] == 3, col].values               # marzo
print("n =", len(x), "| mínimo =", x.min())            # el mínimo debe ser > 0

# ---------- 2. LOGNORMAL: fórmulas directas ----------
y = np.log(x)
mu_hat = y.mean()
sigma_hat = y.std(ddof=0)                              # ddof=0 -> divide entre n

ll_logn = np.sum(stats.lognorm.logpdf(x, s=sigma_hat, scale=np.exp(mu_hat)))
print("\nLognormal: mu =", mu_hat, "sigma =", sigma_hat, "ll =", ll_logn)

# ---------- 3. GAMMA: numérico ----------
def nll_gamma(theta, x):
    k = np.exp(theta[0])                               # exp para que k > 0
    scale = np.exp(theta[1])                           # exp para que scale > 0
    return -np.sum(stats.gamma.logpdf(x, a=k, scale=scale))

# punto inicial razonable (método de momentos)
k0 = x.mean()**2 / x.var()
s0 = x.var() / x.mean()
res_g = optimize.minimize(nll_gamma, x0=[np.log(k0), np.log(s0)],
                          args=(x,), method="Nelder-Mead")
k_hat, scale_g = np.exp(res_g.x)
ll_gamma = -res_g.fun
print("\nGamma: k =", k_hat, "scale =", scale_g, "ll =", ll_gamma, "| convergió:", res_g.success)

# ---------- 4. WEIBULL: numérico ----------
def nll_weibull(theta, x):
    k = np.exp(theta[0])
    lam = np.exp(theta[1])
    return -np.sum(stats.weibull_min.logpdf(x, c=k, scale=lam))

res_w = optimize.minimize(nll_weibull, x0=[np.log(2.0), np.log(x.mean())],
                          args=(x,), method="Nelder-Mead")
kw_hat, lam_hat = np.exp(res_w.x)
ll_weib = -res_w.fun
print("\nWeibull: k =", kw_hat, "lambda =", lam_hat, "ll =", ll_weib, "| convergió:", res_w.success)

# ---------- 5. Verificación contra SciPy ----------
a, loc, sc = stats.gamma.fit(x, floc=0)
print("\nSciPy gamma:", a, sc)
c, loc, sc = stats.weibull_min.fit(x, floc=0)
print("SciPy weibull:", c, sc)

# ---------- 6. Comparación ----------
print("\nLog-verosimilitud máxima (mayor = mejor):")
print("Lognormal:", ll_logn)
print("Gamma    :", ll_gamma)
print("Weibull  :", ll_weib)

# ---------- 7. Distribuciones ajustadas (objetos de SciPy) ----------
d_logn = stats.lognorm(s=sigma_hat, scale=np.exp(mu_hat))
d_gam  = stats.gamma(a=k_hat, scale=scale_g)
d_weib = stats.weibull_min(c=kw_hat, scale=lam_hat)

dists = {"Lognormal": d_logn, "Gamma": d_gam, "Weibull": d_weib}
colors = {"Lognormal": "tab:blue", "Gamma": "tab:green", "Weibull": "tab:red"}

# ---------- 8. Histograma + curvas ----------
xs = np.linspace(x.min() * 0.7, x.max() * 1.2, 400)

fig, ax = plt.subplots(figsize=(8, 5))
ax.hist(x, bins=10, density=True, alpha=0.4, color="gray", edgecolor="black",
        label="Datos (marzo)")
for name, d in dists.items():
    ax.plot(xs, d.pdf(xs), lw=2, color=colors[name], label=name)
ax.set_xlabel("Caudal medio mensual (m³/s)")
ax.set_ylabel("Densidad")
ax.set_title("Marzo: datos vs distribuciones ajustadas")
ax.legend()
plt.tight_layout()
plt.savefig("hist_marzo.png", dpi=150)
plt.show()

# ---------- 9. Q-Q plots ----------
n = len(x)
x_sorted = np.sort(x)
p = (np.arange(1, n + 1) - 0.5) / n          # probabilidades empíricas (posiciones de graficación)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, d) in zip(axes, dists.items()):
    q_teo = d.ppf(p)                          # cuantiles teóricos
    ax.scatter(q_teo, x_sorted, color=colors[name], s=25)
    lim = [min(q_teo.min(), x_sorted.min()), max(q_teo.max(), x_sorted.max())]
    ax.plot(lim, lim, "k--", lw=1)            # línea y = x (ajuste perfecto)
    ax.set_xlabel("Cuantil teórico (m³/s)")
    ax.set_ylabel("Cuantil observado (m³/s)")
    ax.set_title(name)
plt.tight_layout()
plt.savefig("qq_marzo.png", dpi=150)
plt.show()