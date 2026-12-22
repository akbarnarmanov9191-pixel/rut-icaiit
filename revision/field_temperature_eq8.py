"""Local air-pavement temperature relation (Eq. 8) from 14 regional summer maxima and comparison with the SHRP model (Eq. 7)."""
import numpy as np
from scipy import stats

Ta = np.array([46]*5 + [44]*7 + [41]*2, float)          # air, C
Ts = np.array([72]*5 + [65]*5 + [66]*2 + [58]*2, float)  # pavement, C
fit = stats.linregress(Ta, Ts)
print(f"Eq. 8: Ts = {fit.slope:.2f} Ta {fit.intercept:+.1f}, R2 = {fit.rvalue**2:.3f}")
shrp = lambda a, L=41.3: (a - 0.00618*L*L + 0.2289*L + 42.2) * 0.9545 - 17.78
for a in (41, 44, 46):
    print(a, "C air: SHRP", round(shrp(a), 1), "C; Eq. 8", round(fit.intercept + fit.slope*a, 1), "C")
