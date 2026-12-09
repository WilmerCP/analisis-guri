"""Runs every experiment of the report and writes the tables (results/) and figures (figures/).

Reproducibility: all randomness comes from one master SeedSequence(42); each experiment and each
independent run gets its own spawned child seed. Results are given as mean +/- standard deviation
over independent runs.
"""
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import monte_carlo as mc

ALPHA = 0.95
RUNS = 200                                   # independent runs per configuration
N_LIST = [250, 500, 1000, 2000, 4000, 8000]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
COLORS = {"crude": "tab:gray", "antithetic": "tab:blue", "stratified": "tab:orange"}

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)
master = np.random.SeedSequence(42)
seed_main, seed_conv, seed_w0, seed_sens, seed_curve = master.spawn(5)

# Fitted MLE parameters and rank-matching levels are hardcoded in monte_carlo.py
dists, levels = mc.make_dists(), mc.LEVELS
print(f"Q_max = {mc.Q_MAX:.0f} m3/s | demand = {mc.DEMAND_MW:.0f} MW ({mc.DEMAND_GWH:.0f} GWh/yr)")


def summarise(power, c_ref):
    """Quantities recorded for one run."""
    dm, da = mc.deficit(power, constraint="monthly"), mc.deficit(power, constraint="annual")
    return {"C_monthly": mc.capacity_quantile(dm, ALPHA), "C_annual": mc.capacity_quantile(da, ALPHA),
            "R_monthly": mc.reliability(dm, c_ref), "E_mean": mc.annual_energy(power).mean()}


# ---------- 1. Headline result: MILP on one large sample, checked against the exact quantile ----------
rng = np.random.default_rng(seed_main)
power = mc.run("stratified", 2000, dists, levels, rng)
headline = []
for c in ("monthly", "annual"):
    d = mc.deficit(power, constraint=c)
    t0 = time.perf_counter()
    c_milp = mc.capacity_milp(d, ALPHA)
    t_milp = time.perf_counter() - t0
    c_bis, widths = mc.capacity_bisection(d, ALPHA, tol=1.0)
    headline.append({"constraint": c, "C_milp": c_milp, "C_quantile": mc.capacity_quantile(d, ALPHA),
                     "C_bisection": c_bis, "bisection_iter": len(widths), "milp_seconds": t_milp,
                     "R_without_extra": mc.reliability(d, 0.0)})
    if c == "monthly":
        bis_widths = widths
headline = pd.DataFrame(headline)
headline.to_csv("results/headline_N2000.csv", index=False)
print(headline.round(3).to_string(index=False))
C_REF = headline.loc[headline["constraint"] == "monthly", "C_quantile"].item()

# ---------- 2. Estimator comparison and convergence over N ----------
# seconds_per_run times only the sampling + simulation (mc.run), on every run
rows = []
children = seed_conv.spawn(len(N_LIST))
for n, ss in zip(N_LIST, children):
    for sampler, ss_s in zip(mc.SAMPLERS, ss.spawn(3)):
        for ss_r in ss_s.spawn(RUNS):
            r = np.random.default_rng(ss_r)
            t0 = time.perf_counter()
            p = mc.run(sampler, n, dists, levels, r)
            dt = time.perf_counter() - t0
            rows.append({"N": n, "sampler": sampler, "seconds_per_run": dt, **summarise(p, C_REF)})
conv = pd.DataFrame(rows)
conv.to_csv("results/estimator_runs.csv", index=False)

QTY = ["C_monthly", "C_annual", "R_monthly", "E_mean"]
stats_tab = conv.groupby(["N", "sampler"])[QTY].agg(["mean", "std"])
stats_tab.to_csv("results/estimator_mean_std.csv")

# variance reduction factor Var(crude) / Var(method) at N = 1000, with w = 3 and with w = 0
def vrf_table(df, label):
    sd = df.groupby("sampler")[QTY].std()
    out = (sd.loc["crude"] ** 2 / sd ** 2).T
    out.columns = [f"{c} ({label})" for c in out.columns]
    return out

w0_rows = []
for sampler, ss_s in zip(mc.SAMPLERS, seed_w0.spawn(3)):
    for ss_r in ss_s.spawn(RUNS):
        r = np.random.default_rng(ss_r)
        w0_rows.append({"sampler": sampler, **summarise(mc.run(sampler, 1000, dists, levels, r, w=0), C_REF)})
vrf = pd.concat([vrf_table(conv[conv["N"] == 1000], "w=3"), vrf_table(pd.DataFrame(w0_rows), "w=0")], axis=1)
vrf.to_csv("results/variance_reduction_N1000.csv")
print("\nVariance reduction factor Var(crude)/Var(method), N = 1000:")
print(vrf.round(2).to_string())

tab1000 = conv[conv["N"] == 1000].groupby("sampler")[QTY + ["seconds_per_run"]].agg(["mean", "std"])
print("\nN = 1000, mean and std over", RUNS, "runs:")
print(tab1000.round(4).to_string())

# ---------- 3. Sensitivity analysis (stratified, N = 4000, 50 runs each) ----------
def sens_case(name, value, dists_=dists, w=3, demand=mc.DEMAND_MW, alpha=ALPHA, ss=None):
    res = {"monthly": [], "annual": []}
    for ss_r in ss.spawn(50):
        r = np.random.default_rng(ss_r)
        p = mc.run("stratified", 4000, dists_, levels, r, w)
        for c in res:
            res[c].append(mc.capacity_quantile(mc.deficit(p, demand, c), alpha))
    return {"parameter": name, "value": value,
            "C_monthly_mean": np.mean(res["monthly"]), "C_monthly_std": np.std(res["monthly"], ddof=1),
            "C_annual_mean": np.mean(res["annual"]), "C_annual_std": np.std(res["annual"], ddof=1)}

cases = [("baseline", "selected families", {})]
cases += [("family", f, {"dists_": mc.make_dists(f)}) for f in mc.FAMILIES]
cases += [("w", w, {"w": w}) for w in (0, 6)]
cases += [("demand_GWh", g, {"demand": g * 1e3 / mc.HOURS_YEAR}) for g in (50_000, 55_000, 60_000)]
cases += [("alpha", a, {"alpha": a}) for a in (0.90, 0.99)]
sens = pd.DataFrame([sens_case(n, v, ss=s, **kw) for (n, v, kw), s in zip(cases, seed_sens.spawn(len(cases)))])
sens.to_csv("results/sensitivity.csv", index=False)
print("\nSensitivity (stratified, N = 4000, 50 runs):")
print(sens.round(1).to_string(index=False))

# ---------- 4. Figures ----------
big = mc.run("stratified", 100_000, dists, levels, np.random.default_rng(seed_curve))

# 4a. seasonal generation vs demand
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.boxplot([big[:, m] for m in range(12)], tick_labels=MONTHS, showfliers=False)
ax.axhline(mc.DEMAND_MW, color="red", ls="--", label=f"Demand D = {mc.DEMAND_MW:,.0f} MW")
ax.axhline(mc.P_INST, color="k", ls=":", lw=0.8, label="Installed capacity 10,000 MW")
ax.set_ylabel("Simulated mean power (MW)"); ax.legend(fontsize=8); fig.tight_layout()
fig.savefig("figures/fig_seasonal_power.png", dpi=300); plt.close(fig)

# 4b. reliability curve R(C)
cgrid = np.linspace(0, 9000, 451)
fig, ax = plt.subplots(figsize=(7, 3.5))
for c, ls in (("monthly", "-"), ("annual", "--")):
    d = np.sort(mc.deficit(big, constraint=c))
    ax.plot(cgrid, np.searchsorted(d, cgrid, side="right") / len(d), ls=ls, label=f"{c} constraint")
ax.axhline(ALPHA, color="red", lw=0.8, ls=":", label=f"α = {ALPHA}")
ax.set_xlabel("Complementary capacity C (MW)"); ax.set_ylabel("Reliability R(C)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("figures/fig_reliability_curve.png", dpi=300); plt.close(fig)

# 4c. standard deviation vs N (error curves), with the 1/sqrt(N) reference
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, q, lab in zip(axes, ["E_mean", "C_monthly", "C_annual"],
                      ["Mean annual energy (GWh)", "C* monthly (MW)", "C* annual (MW)"]):
    for s in mc.SAMPLERS:
        sd = stats_tab.xs(s, level="sampler")[(q, "std")]
        ax.loglog(sd.index, sd.values, "o-", color=COLORS[s], label=s)
    ref = stats_tab.xs("crude", level="sampler")[(q, "std")]
    ax.loglog(ref.index, ref.iloc[0] * np.sqrt(ref.index[0] / ref.index), "k:", lw=0.8, label="∝ 1/√N")
    ax.set_xticks(N_LIST, [str(n) for n in N_LIST], fontsize=7); ax.minorticks_off()
    ax.set_xlabel("N (scenarios per run)"); ax.set_title(f"Std of {lab}", fontsize=9)
axes[0].set_ylabel(f"Standard deviation over {RUNS} runs"); axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("figures/fig_convergence.png", dpi=300); plt.close(fig)

# 4d. distribution of C* over runs at N = 1000
fig, ax = plt.subplots(figsize=(7, 3.2))
sub = conv[conv["N"] == 1000]
ax.boxplot([sub.loc[sub["sampler"] == s, "C_monthly"] for s in mc.SAMPLERS], tick_labels=list(mc.SAMPLERS))
ax.set_ylabel("C* monthly (MW)"); ax.set_title(f"N = 1000, {RUNS} independent runs", fontsize=9)
fig.tight_layout(); fig.savefig("figures/fig_estimator_boxplot.png", dpi=300); plt.close(fig)

# 4e. bisection convergence
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.semilogy(range(1, len(bis_widths) + 1), bis_widths, "o-")
ax.axhline(1.0, color="red", ls="--", lw=0.8, label="tolerance 1 MW")
ax.set_xlabel("Iteration"); ax.set_ylabel("Bracket width (MW)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig("figures/fig_bisection.png", dpi=300); plt.close(fig)

print("\nFigures written to figures/, tables to results/")