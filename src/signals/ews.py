"""
Early-warning indicators on scalar time series.

Rolling indicators are NaN until a full window is available. Estimating them on
a growing partial window makes variance climb at the start of *any* series
(white noise included), which biases the Kendall-tau trend upwards.
"""

import numpy as np
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from typing import Callable, Dict, Optional


def detrend(x: np.ndarray, method: str = "gaussian", bandwidth: float = 4.0) -> np.ndarray:
    if method == "gaussian":
        trend = gaussian_filter1d(x, sigma=bandwidth)
    elif method == "linear":
        t = np.arange(len(x))
        slope, intercept = np.polyfit(t, x, 1)
        trend = slope * t + intercept
    else:
        trend = np.zeros_like(x)
    return x - trend


def _rolling(x: np.ndarray, window: int, fn: Callable[[np.ndarray], float]) -> np.ndarray:
    """Apply `fn` to each trailing window of exactly `window` samples."""
    window = int(window)
    if window < 3:
        raise ValueError(f"window must be >= 3, got {window}")
    out = np.full(len(x), np.nan)
    for i in range(window - 1, len(x)):
        out[i] = fn(x[i - window + 1:i + 1])
    return out


def rolling_variance(x, window=15):
    return _rolling(x, window, np.var)


def rolling_autocorr(x, lag=1, window=15):
    def ar(seg):
        a, b = seg[:-lag], seg[lag:]
        if np.std(a) <= 1e-9 or np.std(b) <= 1e-9:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])
    return _rolling(x, window, ar)


def rolling_skew(x, window=15):
    # Skewness of a constant segment is undefined; report it as symmetric.
    return _rolling(x, window,
                    lambda seg: 0.0 if np.std(seg) <= 1e-9 else float(stats.skew(seg)))


def kendall_tau(y):
    """Trend of `y` against time, ignoring NaN (warm-up) entries."""
    y = np.asarray(y, dtype=float)
    t = np.flatnonzero(~np.isnan(y))
    if len(t) < 3:
        return 0.0
    tau, _ = stats.kendalltau(t, y[t])
    return 0.0 if np.isnan(tau) else float(tau)


def detect_drift_onset(offtopic: np.ndarray, threshold: float = 0.30,
                       window: int = 5) -> Optional[int]:
    """
    First turn where the causal rolling mean of the off-topic fraction exceeds
    `threshold`, or None if it never does. Only full windows count, so a single
    stray document in the first turns is not reported as drift.
    """
    smooth = _rolling(np.asarray(offtopic, dtype=float), window, np.mean)
    idx = np.flatnonzero(np.nan_to_num(smooth, nan=-np.inf) > threshold)
    return int(idx[0]) if len(idx) else None


def lead_time(drift_onset: Optional[int], curve: np.ndarray,
              quantile: float = 0.9) -> Optional[int]:
    """
    Turns between the EWS curve first exceeding its own `quantile` and drift
    onset; positive means the EWS fired first. The quantile is taken over the
    whole episode, so this is a retrospective score, not an online detector.
    """
    curve = np.asarray(curve, dtype=float)
    if drift_onset is None or np.count_nonzero(~np.isnan(curve)) < 4:
        return None
    thresh = np.nanquantile(curve, quantile)
    idx = np.flatnonzero(np.nan_to_num(curve, nan=-np.inf) > thresh)
    return int(drift_onset - idx[0]) if len(idx) else None


def compute_ews(signal: np.ndarray, window: int = 15, detrend_method: str = "gaussian",
                bandwidth: float = 4.0) -> Dict[str, np.ndarray]:
    x = detrend(signal, detrend_method, bandwidth)
    var = rolling_variance(x, window)
    ar1 = rolling_autocorr(x, window=window)
    skw = rolling_skew(x, window)
    return {
        "signal": signal,
        "residual": x,
        "variance": var,
        "autocorr": ar1,
        "skewness": skw,
        "tau_variance": kendall_tau(var),
        "tau_autocorr": kendall_tau(ar1),
        "tau_skewness": kendall_tau(skw),
    }
