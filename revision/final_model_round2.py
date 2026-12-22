"""Round 2: selected log-linear model of final rut depth, prediction bounds, LOOCV and binder selection."""
import csv
from pathlib import Path
import numpy as np
from scipy import stats

D = list(csv.DictReader(open(Path(__file__).parent.parent / 'data' / 'final_rut_depth.csv')))
row = lambda T, t, b: np.array([1, (T - 60) / 10, t == 'V', b == 'BND 50/70', b == 'PMB 40'], float)
U = [d for d in D if d['censored'] == '0']
X = np.array([row(float(d['temperature_C']), d['type'], d['binder']) for d in U])
y = np.array([float(d['rut_depth_mm']) for d in U]); ly = np.log(y); n, p = X.shape
c = np.linalg.lstsq(X, ly, rcond=None)[0]
s2 = ((ly - X @ c) ** 2).sum() / (n - p); G = np.linalg.inv(X.T @ X); t90 = stats.t.ppf(0.90, n - p)

def upper(T, b, t='A'):
    x = row(min(max(T, 50), 70), t, b)
    return np.exp(x @ c + t90 * np.sqrt(s2 * (1 + x @ G @ x)))

shrp = lambda a, L=41.3: (a - 0.00618 * L * L + 0.2289 * L + 42.2) * 0.9545 - 17.78   # Eq. 7
local = lambda a: 2.86 * a - 60.03                                                     # Eq. 8

def select(T, lim):
    for b in ('BND 60/90', 'BND 50/70', 'PMB 40'):
        if upper(T, b) <= lim: return f'{b} ({upper(T, b):.2f})'
    return f"none (PMB 40: {upper(T, 'PMB 40'):.2f})"

if __name__ == '__main__':
    print('n', n, 'coefficients', c.round(3), 'SE', np.sqrt(s2 * np.diag(G)).round(3), 's', round(s2 ** .5, 3))
    lo = np.array([np.exp(X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(ly, i), rcond=None)[0]) for i in range(n)])
    print(f'LOOCV RMSE {np.sqrt(((lo - y) ** 2).mean()):.2f} mm, MAPE {100 * (abs(lo - y) / y).mean():.1f} %')
    for a in range(38, 47):
        print(a, *[f'{nm} T={T:.1f}: {select(T, 4.0)}; {select(T, 6.5)}' for nm, T in
              (('SHRP', shrp(a)), ('-3', shrp(a) - 3), ('+3', shrp(a) + 3), ('Eq.8', local(a)))], sep=' | ')
