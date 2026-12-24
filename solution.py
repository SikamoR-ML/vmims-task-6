import numpy as np
from scipy.stats import norm, t, kstwo

def mean_ci(x, method=1, confidence=.95, bounds=None):
    n, m = len(x), np.mean(x)
    if method == 3:
        a, b = bounds
        if not a < b or min(x) < a or max(x) > b:
            raise ValueError('Укажите границы распределения')
        d = (b-a) * kstwo.ppf(confidence, n)
        return max(a, m-d), min(b, m+d)
    if method not in (1, 2):
        raise ValueError('Выберите метод 1, 2 или 3')
    d = (norm.ppf((1+confidence)/2) if method == 1 else t.ppf((1+confidence)/2, n-1)) * np.std(x, ddof=1) / np.sqrt(n)
    return m-d, m+d
