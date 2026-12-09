"""Monte Carlo simulation and capacity optimisation for the Guri hydropower plant.

Implements the model of the report:
  * monthly inflow I ~ F_m (lognormal / gamma / Weibull, fitted by MLE), Eqs. (8)-(14)
  * reservoir level z by rank (quantile) matching with a window w, Eqs. (16)-(18)
  * head H = z - z_off, turbined flow min(I, Q_max), power P = eta*rho*g*Q*H, Eqs. (1)-(7)
  * three samplers for the uniforms: crude, antithetic, stratified (Latin hypercube), Eqs. (21)-(22)
  * reliability R(C) under a monthly or an annual demand constraint, Eq. (20)
  * minimum complementary capacity: chance-constrained problem
        min C  s.t.  R_N(C) >= alpha,
    solved as a mixed-integer linear programme (sample average approximation) and by bisection.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

# ---------------- Physical constants and plant data ----------------
ETA, RHO, G = 0.90, 1000.0, 9.81
P_INST = 10_000.0                       # installed capacity [MW] [3]
Z_NOM, Z_MIN = 271.00, 240.00           # normal and minimum operating level [m a.s.l.] [3]
H_D = 135.0                             # design head [m], Eq. (4)
Z_OFF = Z_NOM - H_D                     # 136 m, Eq. (3)
Q_MAX = P_INST * 1e6 / (ETA * RHO * G * H_D)   # ~8390 m3/s, Eq. (6)
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
HOURS_YEAR = DAYS.sum() * 24            # 8760 h

# Demand, option A: 70 % [2] of the 2024 national generation of 81,785 GWh [4]
DEMAND_GWH = 0.70 * 81_785              # 57,249.5 GWh/year
DEMAND_MW = DEMAND_GWH * 1e3 / HOURS_YEAR   # ~6,535 MW, assumed flat over the year

FAMILIES = ("Lognormal", "Gamma", "Weibull")


# ---------------- Data ----------------
def load_monthly(q_path="glofas_punto.csv", z_path="guri_dahiti.csv"):
    """Monthly mean inflow I_{y,m} [m3/s] (GloFAS) and monthly mean level z_{y,m} [m] (DAHITI).
    Paths may also be URLs (e.g. raw GitHub files when running in Colab)."""
    q = pd.read_csv(q_path, parse_dates=["date"])
    z = pd.read_csv(z_path, sep=";", parse_dates=["datetime"])
    inflow = q.groupby([q["date"].dt.year.rename("year"), q["date"].dt.month.rename("month")])["Q"].mean()
    level = z.groupby([z["datetime"].dt.year.rename("year"), z["datetime"].dt.month.rename("month")])["wse"].mean()
    return inflow.rename("I"), level.rename("z")


# ---------------- Maximum likelihood fits, Eqs. (8)-(12) ----------------
def fit_lognorm(x):
    y = np.log(x)
    mu, sigma = y.mean(), y.std(ddof=0)            # closed-form MLE (1/n normalisation)
    ll = stats.lognorm.logpdf(x, s=sigma, scale=np.exp(mu)).sum()
    return stats.lognorm(s=sigma, scale=np.exp(mu)), ll, True


def _fit_numeric(dist, x, theta0):
    """Minimise the negative log-likelihood over theta = (ln shape, ln scale) with Nelder-Mead,
    so that both parameters stay positive without constraints."""
    nll = lambda t: -dist.logpdf(x, np.exp(t[0]), scale=np.exp(t[1])).sum()
    res = optimize.minimize(nll, x0=np.log(theta0), method="Nelder-Mead")
    k, s = np.exp(res.x)
    return dist(k, scale=s), -res.fun, res.success


def fit_gamma(x):
    m, v = x.mean(), x.var()
    return _fit_numeric(stats.gamma, x, (m**2 / v, v / m))      # method-of-moments start


def fit_weibull(x):
    return _fit_numeric(stats.weibull_min, x, (2.0, x.mean()))


FITTERS = {"Lognormal": fit_lognorm, "Gamma": fit_gamma, "Weibull": fit_weibull}


def fit_all(inflow):
    """Fit the three families for every calendar month: {m: {family: (frozen dist, loglik, converged)}}."""
    return {m: {f: FITTERS[f](inflow.xs(m, level="month").to_numpy()) for f in FAMILIES}
            for m in range(1, 13)}


def select(fits, family=None):
    """Distribution of each month: highest log-likelihood, or one fixed family (sensitivity analysis)."""
    return [fits[m][family or max(FAMILIES, key=lambda f: fits[m][f][1])][0] for m in range(1, 13)]


# ---------------- Rank-matching table for the level, Eqs. (16)-(18) ----------------
def level_table(inflow, level):
    """For each month, the levels of the years with both I and z, ordered by increasing inflow."""
    pairs = pd.concat([inflow, level], axis=1).dropna()
    return [pairs.xs(m, level="month").sort_values("I")["z"].to_numpy() for m in range(1, 13)]


# ---------------- Uniform samplers: the only part that differs between estimators ----------------
def uniforms_crude(rng, n):
    return rng.random((n, 12))


def uniforms_antithetic(rng, n):
    u = rng.random((n // 2, 12))
    return np.vstack([u, 1.0 - u])                  # pairs (u, 1-u), Eq. (21)


def uniforms_stratified(rng, n):
    """One draw in each stratum [(i-1)/n, i/n) per month, with an independent random permutation of
    the strata in each month (Latin hypercube sampling), Eq. (22)."""
    strata = np.column_stack([rng.permutation(n) for _ in range(12)])
    return (strata + rng.random((n, 12))) / n


SAMPLERS = {"crude": uniforms_crude, "antithetic": uniforms_antithetic, "stratified": uniforms_stratified}


# ---------------- Generation model ----------------
def simulate_power(u, dists, levels, rng, w=3):
    """Mean power [MW] of each month (columns) for each scenario (rows of u), Eqs. (2), (5)-(7), (14), (17)-(18)."""
    n = u.shape[0]
    power = np.empty((n, 12))
    for m in range(12):
        inflow = dists[m].ppf(u[:, m])                                   # inverse transform, Eq. (14)
        zs = levels[m]
        k = np.clip(np.ceil(u[:, m] * len(zs)).astype(int), 1, len(zs))   # rank of the inflow, Eq. (17)
        lo, hi = np.maximum(k - w, 1), np.minimum(k + w, len(zs))
        k2 = lo + np.floor(rng.random(n) * (hi - lo + 1)).astype(int)      # window, Eq. (18); crude in all estimators
        z = zs[k2 - 1]
        p = ETA * RHO * G * np.minimum(inflow, Q_MAX) * (z - Z_OFF) / 1e6  # Eqs. (2), (5), (7)
        p = np.minimum(p, P_INST)              # generator limit: levels above 271 m (max 272.07 m) give H > H_d
        p[z < Z_MIN] = 0.0                                                 # no generation below the minimum level
        power[:, m] = p
    return power


def annual_energy(power):
    """Annual energy [GWh] of each scenario, Eq. (19)."""
    return power @ (DAYS * 24) / 1e3


def deficit(power, demand_mw=DEMAND_MW, constraint="monthly"):
    """Smallest extra capacity d_k [MW] that makes scenario k meet the demand.
    monthly: every month must be covered  -> d_k = max_m (D - P_km)
    annual:  only the yearly energy        -> d_k = (D*8760 - E_k) / 8760"""
    if constraint == "monthly":
        return (demand_mw - power).max(axis=1)
    return demand_mw - annual_energy(power) * 1e3 / HOURS_YEAR


def reliability(d, capacity_mw=0.0):
    """R_N(C): fraction of scenarios whose deficit is covered by C, Eq. (20)."""
    return np.mean(d <= capacity_mw)


# ---------------- Optimisation: min C s.t. R_N(C) >= alpha ----------------
def capacity_quantile(d, alpha):
    """Exact solution of the sample problem: the ceil(alpha*N)-th smallest deficit (>= 0)."""
    k = int(np.ceil(alpha * len(d)))
    return max(0.0, np.sort(d)[k - 1])


def capacity_milp(d, alpha):
    """Sample-average chance-constrained programme as a MILP (big-M):
        min C  s.t.  C + M*y_k >= d_k,  sum_k y_k <= floor((1-alpha) N),  y_k in {0,1},  C >= 0.
    y_k = 1 means scenario k is allowed to fail."""
    n = len(d)
    big_m = max(d.max(), 0.0) - min(d.min(), 0.0) + 1.0
    c = np.r_[1.0, np.zeros(n)]
    a_cover = np.hstack([np.ones((n, 1)), big_m * np.eye(n)])
    a_budget = np.r_[0.0, np.ones(n)][None, :]
    cons = [optimize.LinearConstraint(a_cover, lb=d, ub=np.inf),
            optimize.LinearConstraint(a_budget, lb=-np.inf, ub=np.floor((1 - alpha) * n + 1e-9))]
    res = optimize.milp(c, constraints=cons, integrality=np.r_[0, np.ones(n)],
                        bounds=optimize.Bounds(np.r_[0.0, np.zeros(n)], np.r_[np.inf, np.ones(n)]))
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[0]


def capacity_bisection(d, alpha, tol=1.0):
    """Bisection on the monotone step function R_N(C) - alpha. Returns C and the bracket width per iteration."""
    lo, hi = 0.0, max(d.max(), 0.0)
    if reliability(d, lo) >= alpha:
        return 0.0, []
    widths = []
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if reliability(d, mid) >= alpha:
            hi = mid
        else:
            lo = mid
        widths.append(hi - lo)
    return hi, widths


# ---------------- Convenience ----------------
def setup(q_path="glofas_punto.csv", z_path="guri_dahiti.csv", family=None):
    inflow, level = load_monthly(q_path, z_path)
    fits = fit_all(inflow)
    return fits, select(fits, family), level_table(inflow, level)


def run(sampler, n, dists, levels, rng, w=3):
    """One Monte Carlo run: monthly power matrix of n scenarios."""
    return simulate_power(SAMPLERS[sampler](rng, n), dists, levels, rng, w)
