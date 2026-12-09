"""Monte Carlo simulation and capacity optimisation for the Guri hydropower plant.

Implements the model of the report:
  * monthly inflow I ~ F_m (lognormal / gamma / Weibull), parameters fitted beforehand by MLE
    (hardcoded below, see the fitting script), Eqs. (8)-(14)
  * reservoir level z by rank (quantile) matching with a window w, Eqs. (16)-(18)
  * head H = z - z_off, turbined flow min(I, Q_max), power P = eta*rho*g*Q*H, Eqs. (1)-(7)
  * three samplers for the uniforms: crude, antithetic, stratified (Latin hypercube), Eqs. (21)-(22)
  * reliability R(C) under a monthly or an annual demand constraint, Eq. (20)
  * minimum complementary capacity: chance-constrained problem
        min C  s.t.  R_N(C) >= alpha,
    solved as a mixed-integer linear programme (sample average approximation) and by bisection.
"""
import numpy as np
from scipy import optimize, stats

# ---------------- Physical constants and plant data ----------------
ETA, RHO, G = 0.90, 1000.0, 9.7804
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

# ---------------- Fitted MLE parameters (GloFAS monthly means, 1992-2025, n = 34 per month) ----------------
# Lognormal: (mu, sigma) of ln I | Gamma: (shape k, scale theta) | Weibull: (shape c, scale lambda)
PARAMS = {
    1: {"Lognormal": (7.335297514793444, 0.5610506575421792), "Gamma": (3.235499473856578, 557.5228508518), "Weibull": (1.8022835830062736, 2045.384772585313)},
    2: {"Lognormal": (7.007386291483853, 0.6175735628454778), "Gamma": (2.8149744809087456, 473.6452922974437), "Weibull": (1.7375387309887913, 1507.28407515544)},
    3: {"Lognormal": (7.3251958908249595, 0.556618145029322), "Gamma": (3.415425262477924, 518.1993153710082), "Weibull": (1.8349480418978774, 2004.408198968386)},
    4: {"Lognormal": (7.919728895626724, 0.3969352438331572), "Gamma": (6.942805808577285, 426.5712597492184), "Weibull": (2.8918477262939786, 3324.845541111082)},
    5: {"Lognormal": (8.696674391716362, 0.37808324154720874), "Gamma": (7.961028237837048, 801.3010010101001), "Weibull": (3.4611924431654604, 7110.577246594407)},
    6: {"Lognormal": (9.0737055739788, 0.217138119029386), "Gamma": (22.60069052429015, 394.65744086398234), "Weibull": (5.876431360906797, 9643.20194163746)},
    7: {"Lognormal": (9.109706694485155, 0.1900937752364287), "Gamma": (27.905577598619303, 329.93667939618734), "Weibull": (5.588061695105213, 9942.474013282032)},
    8: {"Lognormal": (8.978140137287095, 0.2280488081593025), "Gamma": (18.8613971396803, 431.7122706326232), "Weibull": (4.242292854220052, 8921.608639311034)},
    9: {"Lognormal": (8.507823745833019, 0.2831832533275594), "Gamma": (14.264304182192092, 359.7944152622876), "Weibull": (4.853588500966009, 5603.616712575432)},
    10: {"Lognormal": (8.182289384708792, 0.2994210439294353), "Gamma": (11.817481907989178, 315.96332059223454), "Weibull": (3.7392237026138955, 4129.255492348286)},
    11: {"Lognormal": (8.205990120258752, 0.32950646333253564), "Gamma": (9.889983448952863, 389.89733463942423), "Weibull": (3.3779957664750166, 4286.862844558483)},
    12: {"Lognormal": (7.9301596321982215, 0.40825323353151943), "Gamma": (6.572500329066821, 457.2674152624665), "Weibull": (2.939772363897225, 3378.52218655778)},
}

# Family with the highest log-likelihood in each month
WINNER = {1: "Lognormal", 2: "Lognormal", 3: "Lognormal", 4: "Gamma", 5: "Weibull", 6: "Weibull",
          7: "Lognormal", 8: "Lognormal", 9: "Weibull", 10: "Gamma", 11: "Gamma", 12: "Weibull"}

# DAHITI monthly levels z [m a.s.l.] of the years with data, sorted by increasing GloFAS inflow, per month
# (index 0 = January). Paste the printed LEVELS block here.
LEVELS = [
    np.array( [260.399, 255.01, 269.086, 259.389, 266.838, 269.176, 267.171, 269.805, 267.022, 268.699, 268.967, 264.718, 270.037, 270.73, 264.637, 269.292, 261.642, 270.609, 258.259, 262.663, 270.026, 270.695, 269.99, 270.577, 270.253, 266.912, 269.463, 264.249, 271.11, 270.835, 271.017, 271.005, 270.809] ),
    np.array( [265.133, 263.869, 257.097, 260.322, 256.016, 267.145, 251.362, 268.373, 267.308, 267.337, 263.323, 267.688, 268.593, 259.791, 269.363, 267.944, 270.388, 256.056, 268.515, 270.282, 262.741, 262.435, 268.795, 268.23, 270.67, 265.214, 266.347, 263.374, 270.945, 270.115, 267.11, 270.826, 270.055] ),
    np.array( [260.135, 260.034, 265.378, 263.616, 253.201, 263.602, 266.324, 247.124, 263.892, 257.144, 264.51, 265.548, 264.841, 252.188, 269.212, 263.119, 251.892, 260.216, 269.058, 266.369, 269.183, 270.017, 268.078, 256.149, 267.019, 269.186, 261.888, 260.3, 269.47, 268.95, 262.441, 268.005, 269.246] ),
    np.array( [259.65, 262.571, 259.094, 262.694, 264.04, 257.012, 262.332, 264.889, 267.299, 261.096, 263.414, 252.836, 248.334, 268.313, 259.572, 268.179, 267.341, 267.519, 253.75, 269.436, 257.063, 263.351, 242.434, 261.364, 265.5, 268.892, 249.637, 262.014, 269.31, 249.44, 268.351] ),
    np.array( [266.41, 261.163, 255.637, 250.644, 262.417, 267.273, 249.315, 259.087, 261.979, 263.043, 264.846, 254.769, 267.113, 261.854, 258.142, 261.938, 266.735, 245.503, 260.246, 267.248, 258.818, 266.775, 268.608, 263.846, 259.348, 256.921, 266.693, 254.091, 248.368] ),
    np.array( [264.241, 263.518, 268.06, 263.441, 260.282, 262.158, 269.322, 263.429, 263.51, 246.858, 266.893, 247.675, 251.939, 267.402, 267.996, 258.584, 263.513, 269.022, 262.495, 262.533, 266.393, 262.147, 263.645, 267.285, 264.694, 253.365, 258.609, 266.443, 252.109, 267.045, 257.576, 264.231] ),
    np.array( [264.755, 258.949, 266.502, 261.306, 268.838, 268.716, 266.592, 268.236, 255.312, 262.441, 266.136, 259.267, 265.789, 268.675, 269.242, 268.521, 262.547, 266.984, 268.272, 265.877, 252.505, 251.37, 268.345, 269.761, 267.133, 265.601, 267.554, 269.34, 268.034, 269.751, 262.357, 269.706] ),
    np.array( [270.574, 269.653, 268.93, 269.577, 269.311, 269.684, 267.636, 269.789, 266.102, 261.352, 268.775, 265.444, 270.581, 269.64, 269.318, 262.231, 258.458, 258.869, 270.225, 270.529, 269.664, 259.46, 268.655, 262.633, 261.244, 267.904, 270.043, 269.192, 269.768, 269.922, 270.23, 270.512, 267.612] ),
    np.array( [270.159, 270.575, 270.781, 268.211, 270.424, 269.141, 270.432, 269.968, 263.177, 261.311, 270.524, 270.863, 270.682, 270.244, 261.876, 271.975, 270.645, 270.67, 264.404, 271.11, 271.067, 270.545, 271.596, 267.562, 270.344, 261.841, 270.822, 262.451, 271.056, 270.38, 271.096, 270.89] ),
    np.array( [260.0, 269.483, 266.841, 263.623, 262.235, 269.132, 270.312, 267.324, 270.782, 270.404, 270.983, 269.601, 270.964, 270.88, 270.373, 268.669, 262.998, 271.137, 270.949, 268.64, 270.847, 263.089, 270.993, 270.939, 271.928, 270.186, 271.112, 270.966, 271.066, 262.603, 271.077, 271.142, 270.68, 271.851] ),
    np.array( [269.487, 267.804, 269.891, 269.032, 265.887, 262.404, 264.936, 271.026, 268.433, 270.642, 270.789, 258.772, 271.105, 270.829, 272.07, 270.654, 271.091, 270.712, 270.906, 270.969, 270.952, 270.122, 263.596, 271.111, 270.078, 270.825, 263.376, 271.626, 262.814, 263.674, 270.87, 271.063, 270.98, 270.949] ),
    np.array( [263.642, 268.256, 267.923, 270.077, 257.364, 269.703, 266.305, 262.37, 263.11, 271.202, 270.557, 270.508, 267.714, 263.075, 270.19, 270.485, 264.776, 270.709, 263.96, 271.026, 270.623, 270.45, 260.043, 270.569, 269.048, 271.041, 270.485, 270.072, 270.952, 270.975, 271.082, 271.012, 271.116, 270.761] ),
]


def _frozen(family, p):
    if family == "Lognormal":
        return stats.lognorm(s=p[1], scale=np.exp(p[0]))
    if family == "Gamma":
        return stats.gamma(p[0], scale=p[1])
    return stats.weibull_min(p[0], scale=p[1])


def make_dists(family=None):
    """Monthly inflow distributions: best family per month (WINNER) or one fixed family (sensitivity)."""
    return [_frozen(family or WINNER[m], PARAMS[m][family or WINNER[m]]) for m in range(1, 13)]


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
def run(sampler, n, dists, levels, rng, w=3):
    """One Monte Carlo run: monthly power matrix of n scenarios."""
    return simulate_power(SAMPLERS[sampler](rng, n), dists, levels, rng, w)