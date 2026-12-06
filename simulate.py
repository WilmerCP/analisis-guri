import numpy as np
import pandas as pd
from scipy import stats, optimize
import matplotlib.pyplot as plt

d_logn = stats.lognorm(s=0.5566, scale=np.exp(7.3252))
d_gam  = stats.gamma(a=3.4154, scale=518.2)
d_weib = stats.weibull_min(c=1.8349, scale=2004.4)

for name, d in [("Lognormal", d_logn), ("Gamma", d_gam), ("Weibull", d_weib)]:
    print(name, "P1 =", d.ppf(0.01), "| P5 =", d.ppf(0.05),
          "| P50 =", d.ppf(0.50), "| P95 =", d.ppf(0.95))