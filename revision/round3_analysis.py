"""Round 3: grouped cross-validation without the unidentifiable type V fold, MAE and R2 for all models,
fold results, checks on the PMB 40 values and deterministic temperature scenarios up to +/-6.6 C."""
import warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parent.parent
SPECS = {'full': ['z', 'z2', 'B', 'V', 'b57', 'pmb'], 'without z2': ['z', 'B', 'V', 'b57', 'pmb'],
         'A and B pooled': ['z', 'z2', 'V', 'b57', 'pmb'], 'both (selected)': ['z', 'V', 'b57', 'pmb']}
SEL = 'both (selected)'

def load(swap=False):
    D = pd.read_csv(ROOT / 'data' / 'final_rut_depth.csv').rename(columns={'temperature_C': 'T', 'rut_depth_mm': 'h'})
    if swap:   # PMB 40 values of types A and B at 50 and 60 C interchanged, as used in rounds 1 and 2
        for T, a, b in ((50, 1.58, 1.44), (60, 3.38, 2.41)):
            q = (D.binder == 'PMB 40') & (D['T'] == T)
            D.loc[q & (D.type == 'A'), 'h'] = a; D.loc[q & (D.type == 'B'), 'h'] = b
    D['z'] = (D['T'] - 60) / 10; D['z2'] = D.z ** 2
    for k, c, v in (('B', 'type', 'B'), ('V', 'type', 'V'), ('b57', 'binder', 'BND 50/70'), ('pmb', 'binder', 'PMB 40')): D[k] = (D[c] == v) * 1.
    D['combo'] = D.type + ' ' + D.binder
    return D[D.censored == 0].reset_index(drop=True)

def aicc(U, nm):
    X = design(U[SPECS[nm]].values); y = np.log(U.h.values); n, p = X.shape; k = p + 1   # residual variance counted
    return n * np.log(((y - X @ ols(X, y)) ** 2).mean()) + 2 * k + 2 * k * (k + 1) / (n - k - 1)

def type_b(U):
    """Heavy-traffic limits (4.0 mm) from the model with a separate type B term."""
    X = design(U[SPECS['without z2']].values); y = np.log(U.h.values); n, p = X.shape; c = ols(X, y)
    s2 = ((y - X @ c) ** 2).sum() / (n - p); G = np.linalg.inv(X.T @ X); q = stats.t.ppf(.975, n - p) * np.sqrt(s2 * G[2, 2])
    print('type B factor', np.exp([c[2], c[2] - q, c[2] + q]).round(2))
    for t in 'AB':
        r = []
        for a in range(36, 47):
            for b in ('BND 60/90', 'BND 50/70', 'PMB 40', 'none'):
                x = np.array([1, (min(max(shrp(a), 50), 70) - 60) / 10, t == 'B', 0, b == 'BND 50/70', b == 'PMB 40'], float)
                if b == 'none' or np.exp(x @ c + stats.t.ppf(.9, n - p) * np.sqrt(s2 * (1 + x @ G @ x))) <= 4.0: r.append(f'{a}: {b}'); break
        print('type', t, r)

design = lambda X: np.column_stack([np.ones(len(X)), X])
ols = lambda X, v: np.linalg.lstsq(X, v, rcond=None)[0]

def predictor(U, nm):
    y = U.h.values; ly = np.log(y)
    if nm in SPECS:
        X = design(U[SPECS[nm]].values); return lambda tr, te: np.exp(X[te] @ ols(X[tr], ly[tr]))
    Xt = U[['T', 'V', 'b57', 'pmb']].values
    def f(tr, te):
        if nm == 'Linear regression': M, X, l = make_pipeline(StandardScaler(), LinearRegression()), U[SPECS['A and B pooled']].values, 0
        elif nm == 'Random forest': M, X, l = RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0), Xt, 0
        elif nm == 'Monotone boosting': M, X, l = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=3, max_depth=3, monotonic_cst=[1, 1, -1, -1], random_state=0), Xt, 0
        else: M, X, l = make_pipeline(StandardScaler(), GaussianProcessRegressor(kernel=ConstantKernel(1.) * RBF([1] * 4, (1e-2, 1e3)) + WhiteKernel(1e-2, (1e-5, 1)), normalize_y=True, n_restarts_optimizer=5, random_state=0)), Xt, 1
        M.fit(X[tr], ly[tr] if l else y[tr]); p = M.predict(X[te]); return np.exp(p) if l else p
    return f

def metrics(y, p):
    e = p - y; return np.sqrt((e ** 2).mean()), abs(e).mean(), 100 * (abs(e) / y).mean(), 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()

def cv(U, nm):
    f = predictor(U, nm); n = len(U); lo = np.zeros(n); g = np.full(n, np.nan)
    for i in range(n): m = np.arange(n) == i; lo[m] = f(~m, m)
    for q in U.combo.unique():
        if q.startswith('V'): continue          # its fold leaves the type V coefficient unidentifiable (design rank 4 of 5)
        m = (U.combo == q).values; g[m] = f(~m, m)
    return lo, g

def fit(U):
    X = design(U[SPECS[SEL]].values); ly = np.log(U.h.values); c = ols(X, ly); n, p = X.shape
    return c, ((ly - X @ c) ** 2).sum() / (n - p), np.linalg.inv(X.T @ X), n - p

def upper(m, T, b):
    c, s2, G, dof = m; x = np.array([1, (min(max(T, 50), 70) - 60) / 10, 0, b == 'BND 50/70', b == 'PMB 40'], float)
    return np.exp(x @ c + stats.t.ppf(.9, dof) * np.sqrt(s2 * (1 + x @ G @ x)))

def select(m, T, lim):
    for b in ('BND 60/90', 'BND 50/70', 'PMB 40'):
        if upper(m, T, b) <= lim: return f'{b} {upper(m, T, b):.2f}'
    return f"none (PMB 40 {upper(m, T, 'PMB 40'):.2f})"

shrp = lambda a, L=41.3: (a - 0.00618 * L * L + 0.2289 * L + 42.2) * 0.9545 - 17.78

if __name__ == '__main__':
    U = load(); y = U.h.values; k6 = ~U.combo.str.startswith('V').values; rows = []
    for nm in [*SPECS, 'Linear regression', 'Random forest', 'Monotone boosting', 'Gaussian process']:
        lo, g = cv(U, nm); rows.append([nm, *metrics(y, lo), *metrics(y[k6], g[k6])])
        if nm == SEL: gs = g
    print('Leave-one-out (20 values) | grouped, six folds of types A and B (18 values)')
    print(pd.DataFrame(rows, columns=['model', 'RMSE', 'MAE', 'MAPE', 'R2', 'gRMSE', 'gMAE', 'gMAPE', 'gR2']).round(4).to_string(index=False))
    print('AICc', {q: round(aicc(U, q), 2) for q in SPECS}); type_b(U)
    print('\nFolds of the selected model')
    for q in U.combo.unique():
        m = (U.combo == q).values
        p = gs[m] if not q.startswith('V') else np.exp(design(U[['z', 'b57', 'pmb']].values)[m] @ ols(design(U[['z', 'b57', 'pmb']].values)[~m], np.log(y[~m])))
        e = metrics(y[m], p); print(f"{q:12} measured {y[m]} predicted {p.round(2)} RMSE {e[0]:.2f} MAPE {e[2]:.1f}" + ('  (no type V term, not in the summary)' if q.startswith('V') else ''))
    m0 = fit(U); W = load(True); m1 = fit(W); N = U[U.binder != 'PMB 40'].reset_index(drop=True)
    print('\nPMB 40 values of A and B interchanged at 50 and 60 C: largest change of coefficients', abs(m0[0] - m1[0]).max().round(6), 'grouped', np.round(metrics(W.h.values[k6], cv(W, SEL)[1][k6]), 3))
    X = design(N[['z', 'V', 'b57']].values); c = ols(X, np.log(N.h.values)); s = np.sqrt(((np.log(N.h.values) - X @ c) ** 2).sum() / (len(N) - 4))
    print('without PMB 40 values: n', len(N), 'coefficients', c.round(3), 's', s.round(3), '| all values', m0[0].round(3), 's', np.sqrt(m0[1]).round(3))
    print('\nDeterministic scenarios, Tashkent (* outside 50-70 C, evaluated at the nearest tested temperature)')
    for a in range(36, 47):
        print(a, *[f"{d:+.1f}: {shrp(a) + d:.1f}{'' if 50 <= shrp(a) + d <= 70 else '*'} {select(m0, shrp(a) + d, 4.0)} / {select(m0, shrp(a) + d, 6.5)}" for d in (-6.6, -3, 0, 3, 6.6)], sep=' | ')
