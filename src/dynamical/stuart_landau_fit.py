"""
Estimate the effective Stuart–Landau parameter mu(t) from a 2D trajectory.

For a Stuart–Landau oscillator, r' = mu r - r^3, so
   mu_hat(t) ≈ r'(t)/r(t) + r(t)^2.
A sign change of mu_hat indicates the onset of a limit cycle (drift).
"""

import numpy as np


def estimate_mu(Z: np.ndarray, dt: float = 1.0, smooth: int = 5) -> np.ndarray:
    r = np.linalg.norm(Z, axis=1)
    # Normalise by the number of samples actually under the kernel: plain
    # mode="same" zero-pads, which fakes a radius collapse at both ends.
    kernel = np.ones(min(smooth, len(r)))
    r = np.convolve(r, kernel, mode="same") / np.convolve(np.ones_like(r), kernel, mode="same")
    dr = np.gradient(r, dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = dr / np.maximum(r, 1e-6) + r**2
    return np.nan_to_num(mu)
