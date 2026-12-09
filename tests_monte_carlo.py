"""Unit tests of the numerical components (plain asserts, no pytest needed; also runs in Colab).

Each test prints the expected and the obtained value, for the "Test Süreçleri" section of the report.
"""
import numpy as np
from scipy import stats

import monte_carlo as mc

RESULTS = []


def check(name, ok, expected, got):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n        expected: {expected}\n        got:      {got}")


def test_constants():
    check("Q_max from Eq. (6)", abs(mc.Q_MAX - 8390) < 1, "≈ 8390 m3/s", f"{mc.Q_MAX:.1f} m3/s")
    p = mc.ETA * mc.RHO * mc.G * mc.Q_MAX * mc.H_D / 1e6
    check("Power at Q_max and design head = installed capacity", abs(p - 10_000) < 1e-6, "10000 MW", f"{p:.6f} MW")
    check("Demand option A", abs(mc.DEMAND_MW - 6535.3) < 0.1, "≈ 6535.3 MW", f"{mc.DEMAND_MW:.1f} MW")


def test_mle_recovers_parameters():
    rng = np.random.default_rng(1)
    true = {"Lognormal": stats.lognorm(s=0.5, scale=2000), "Gamma": stats.gamma(3.0, scale=600),
            "Weibull": stats.weibull_min(2.5, scale=4000)}
    for fam, dist in true.items():
        x = dist.rvs(size=20_000, random_state=rng)
        fitted, _, ok = mc.FITTERS[fam](x)
        exp = np.array([dist.args[0] if dist.args else dist.kwds["s"], dist.kwds["scale"]])
        got = np.array([fitted.args[0] if fitted.args else fitted.kwds["s"], fitted.kwds["scale"]])
        rel = np.abs(got / exp - 1).max()
        check(f"MLE {fam} recovers (shape, scale), n = 20000", ok and rel < 0.03,
              f"{exp.round(3)} (rel. error < 3 %)", f"{got.round(3)} (rel. error {rel:.2%})")


def test_closed_form_vs_numeric_lognormal():
    # the closed-form lognormal MLE must be a maximum: the numeric optimiser cannot improve it
    rng = np.random.default_rng(2)
    x = rng.lognormal(7.3, 0.55, 34)
    _, ll_closed, _ = mc.fit_lognorm(x)
    _, ll_num, _ = mc._fit_numeric(stats.lognorm, x, (0.5, np.exp(7.0)))
    check("Lognormal closed form >= numeric optimum", ll_closed >= ll_num - 1e-6,
          f"ll_closed >= {ll_num:.6f}", f"{ll_closed:.6f}")


def test_inverse_transform():
    rng = np.random.default_rng(3)
    dist = stats.gamma(3.4, scale=518)
    x = dist.ppf(rng.random(50_000))
    p = stats.kstest(x, dist.cdf).pvalue
    check("Inverse transform follows F (KS test)", p > 0.01, "p-value > 0.01", f"p = {p:.3f}")


def test_samplers():
    rng = np.random.default_rng(4)
    u = mc.uniforms_antithetic(rng, 1000)
    s = u[:500] + u[500:]
    check("Antithetic pairs: u + (1-u) = 1", np.allclose(s, 1.0), "all sums = 1", f"max |sum-1| = {np.abs(s-1).max():.1e}")
    n = 1000
    u = mc.uniforms_stratified(rng, n)
    counts = np.array([np.bincount(np.floor(u[:, m] * n).astype(int), minlength=n) for m in range(12)])
    check("Stratified: exactly one draw per stratum and month", (counts == 1).all(),
          "12 x 1000 strata with count 1", f"min {counts.min()}, max {counts.max()}")
    for name in mc.SAMPLERS:
        v = mc.SAMPLERS[name](rng, 2000)
        check(f"{name}: shape and range", v.shape == (2000, 12) and (v >= 0).all() and (v < 1).all(),
              "(2000, 12) in [0, 1)", f"{v.shape}, [{v.min():.4f}, {v.max():.4f}]")


def test_generation_model():
    fits, dists, levels = mc.setup()
    rng = np.random.default_rng(5)
    p = mc.run("crude", 5000, dists, levels, rng)
    check("Power never exceeds installed capacity", p.max() <= mc.P_INST + 1e-6, "<= 10000 MW", f"max {p.max():.1f} MW")
    check("Power is non-negative", p.min() >= 0, ">= 0", f"min {p.min():.1f} MW")
    # monotone in inflow when the level is fixed (w = 0 and identical level table rows)
    flat = [np.full_like(z, 265.0) for z in levels]
    u = np.tile(np.linspace(0.01, 0.99, 50)[:, None], (1, 12))
    q = mc.simulate_power(u, dists, flat, rng, w=0)
    check("Power increases with the uniform u (fixed level)", (np.diff(q, axis=0) >= -1e-9).all(),
          "non-decreasing", "non-decreasing" if (np.diff(q, axis=0) >= -1e-9).all() else "violated")
    d = mc.deficit(p)
    rs = [mc.reliability(d, c) for c in np.linspace(0, 9000, 50)]
    check("R(C) is non-decreasing in C", (np.diff(rs) >= 0).all(), "non-decreasing", f"R from {rs[0]:.3f} to {rs[-1]:.3f}")
    return d


def test_optimisation(d):
    d = d[:1500]
    q, m = mc.capacity_quantile(d, 0.95), mc.capacity_milp(d, 0.95)
    b, it = mc.capacity_bisection(d, 0.95, tol=1.0)
    check("MILP optimum = exact quantile", abs(q - m) < 1e-3, f"{q:.3f} MW", f"{m:.3f} MW")
    check("Bisection within tolerance of the optimum", 0 <= b - q <= 1.0, f"[{q:.2f}, {q+1:.2f}] MW", f"{b:.2f} MW, {len(it)} iterations")
    expected_it = int(np.ceil(np.log2(d.max() / 1.0)))
    check("Bisection iterations = ceil(log2(range / tol))", len(it) == expected_it, expected_it, len(it))
    check("Constraint satisfied at the optimum", mc.reliability(d, m) >= 0.95, ">= 0.95", f"{mc.reliability(d, m):.4f}")
    check("Constraint violated just below the optimum", mc.reliability(d, m - 1e-3) < 0.95, "< 0.95", f"{mc.reliability(d, m - 1e-3):.4f}")
    toy = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    check("Toy problem: 5 scenarios, alpha = 0.8 -> 4th smallest deficit", mc.capacity_milp(toy, 0.8) == 4.0, 4.0, mc.capacity_milp(toy, 0.8))


if __name__ == "__main__":
    test_constants()
    test_mle_recovers_parameters()
    test_closed_form_vs_numeric_lognormal()
    test_inverse_transform()
    test_samplers()
    d = test_generation_model()
    test_optimisation(d)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} tests passed")
    assert all(RESULTS)
