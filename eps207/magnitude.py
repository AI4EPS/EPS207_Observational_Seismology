"""Least squares with error bars, and the maximum-likelihood b-value."""
import numpy as np


def least_squares(G, d):
    """Fit d = G m. Returns m and its covariance, with the data variance estimated from the residuals."""
    GtG_inv = np.linalg.inv(G.T @ G)
    m = GtG_inv @ G.T @ d
    r = d - G @ m
    variance = r @ r / (len(d) - len(m))
    return m, variance * GtG_inv


def b_value(magnitude, mc, bin_width):
    """b-value of the magnitudes at or above mc (Aki, 1965) and its standard error (Shi & Bolt, 1982).

    Magnitudes reported in bins of bin_width, usually 0.1, follow a geometric law, not an exponential one
    (Tinti & Mulargia, 1987). Use 0 for magnitudes that are not rounded.
    """
    above = magnitude[magnitude >= mc - bin_width / 2] - mc
    mean = above.mean()
    beta = np.log(1 + bin_width / mean) / bin_width if bin_width > 0 else 1 / mean
    b = beta / np.log(10)
    return b, np.log(10) * b**2 * above.std(ddof=1) / np.sqrt(len(above))
