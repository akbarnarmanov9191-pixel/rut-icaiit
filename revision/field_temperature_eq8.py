"""Revision 1: local air-pavement temperature relation (Eq. 8) from 14 regional summer maxima,
comparison with the SHRP model (Eq. 7) and binder selection with the upper 90 % prediction bound."""
import numpy as np
from scipy import stats

# Data set II: final rut depth, mm, at 50/60/70 C (None = censored at 15 mm)
S2 = {('A','BND 60/90'):[3.26,4.38,8.51],('A','BND 50/70'):[1.85,3.85,4.62],('A','PMB 40'):[1.58,3.38,4.06],
      ('B','BND 60/90'):[3.90,4.79,9.15],('B','BND 50/70'):[1.61,2.82,6.09],('B','PMB 40'):[1.44,2.41,5.18],
      ('V','BND 60/90'):[5.97,7.70,None],('V','BND 50/70'):[5.29,6.81,14.08],('V','PMB 40'):[5.07,6.55,12.15]}

def xr(T, t, b):  # selected log-linear model: types A and B pooled
    z = (T - 60) / 10
    return np.array([1, z, z*z, t == 'V', b == 'BND 50/70', b == 'PMB 40'], float)

X, y = [], []
for (t, b), v in S2.items():
    for T, h in zip([50, 60, 70], v):
        if h is not None:
            X.append(xr(T, t, b)); y.append(h)
X = np.array(X); ly = np.log(y); n, p = X.shape
c, *_ = np.linalg.lstsq(X, ly, rcond=None)
s2 = ((ly - X @ c) ** 2).sum() / (n - p); XtXi = np.linalg.inv(X.T @ X)

def rut(T, t, b, q=0.90):
    x = xr(min(max(T, 50), 70), t, b); m = x @ c
    sp = np.sqrt(s2 * (1 + x @ XtXi @ x))
    return np.exp(m), np.exp(m + stats.t.ppf(q, n - p) * sp)

# Data set III: maximum summer air / pavement surface temperature, 14 regions of Uzbekistan
Ta = np.array([46]*5 + [44]*7 + [41]*2, float)
Ts = np.array([72]*5 + [65]*5 + [66]*2 + [58]*2, float)
fit = stats.linregress(Ta, Ts)
print(f"Eq.8: Ts = {fit.slope:.2f} Ta {fit.intercept:+.1f}, R2 = {fit.rvalue**2:.3f}")

shrp = lambda a, L=41.3: (a - 0.00618*L*L + 0.2289*L + 42.2) * 0.9545 - 17.78   # Eq. 7

for name, temp in [('SHRP Eq.7', shrp), ('local Eq.8', lambda a: fit.intercept + fit.slope*a)]:
    print(name)
    for a in range(38, 47):
        T = temp(a); row = []
        for lim in (4.0, 6.5):
            pick = 'none'
            for b in ('BND 60/90', 'BND 50/70', 'PMB 40'):
                md, up = rut(T, 'A', b)
                if up <= lim: pick = f'{b} ({md:.2f}/{up:.2f})'; break
            row.append(pick)
        flag = ' (outside 50-70 C)' if not 50 <= T <= 70 else ''
        print(f"  Ta={a} T={T:.1f}{flag}: heavy {row[0]}; light {row[1]}")
