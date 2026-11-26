"""Training-only preprocessing and tie-aware validation statistics."""
import warnings
import numpy as np
from scipy.stats import spearmanr


def spearman(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def standardize(train, test):
    """Fit imputation and scaling on train only; transform both arrays."""
    train, test = np.array(train, dtype=float, copy=True), np.array(test, dtype=float, copy=True)
    train[~np.isfinite(train)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fill = np.nanmedian(train, axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    train = np.where(np.isfinite(train), train, fill)
    test = np.where(np.isfinite(test), test, fill)
    mean, scale = train.mean(axis=0), train.std(axis=0)
    scale = np.where(scale < 1e-8, 1.0, scale)
    return (train - mean) / scale, (test - mean) / scale
