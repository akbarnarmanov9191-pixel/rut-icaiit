"""Round 2: sensitivity of the binder selection (Table 4) to a +/-3 C shift of the design pavement temperature,
and the exact binomial interval of the one-sided LOOCV coverage (22 of 26)."""
import numpy as np
from scipy import stats
from field_temperature_eq8 import rut, shrp

BINDERS = ('BND 60/90', 'BND 50/70', 'PMB 40')

def select(T, limit):
    return next((b for b in BINDERS if rut(T, 'A', b)[1] <= limit), 'none')

if __name__ == '__main__':
    print('Ta   T20   heavy traffic (4.0 mm): -3 C | 0 | +3 C      light traffic (6.5 mm): -3 C | 0 | +3 C')
    for a in range(38, 47):
        T = shrp(a)
        print(a, round(T, 1), *[' | '.join(select(T + s, lim) for s in (-3, 0, 3)) for lim in (4.0, 6.5)], sep='   ')
    ci = stats.binomtest(22, 26).proportion_ci(0.95)
    print(f'One-sided coverage 22/26, 95 % interval {ci.low:.2f}-{ci.high:.2f}')
