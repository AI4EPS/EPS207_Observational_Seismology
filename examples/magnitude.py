"""Plant a magnitude scale and a b-value, and recover both with their error bars."""
import matplotlib.pyplot as plt
import numpy as np

from eps207.magnitude import b_value, least_squares

rng = np.random.default_rng(0)

# log10 A = a + b M + c log10 R, with 0.3 of scatter
TRUTH = np.array([-3.0, 1.0, -1.7])
magnitude, distance = rng.uniform(1, 5, 300), 10 ** rng.uniform(1, 2.3, 300)
G = np.column_stack([np.ones(300), magnitude, np.log10(distance)])
log_amplitude = G @ TRUTH + rng.normal(0, 0.3, 300)
m, covariance = least_squares(G, log_amplitude)
error = np.sqrt(np.diag(covariance))
print("coefficients:", ", ".join(f"{v:.2f} ± {e:.2f}" for v, e in zip(m, error)), " planted:", TRUTH)
assert np.all(np.abs(m - TRUTH) < 3 * error)

# a Gutenberg-Richter catalogue with b = 1, complete above magnitude 1 and reported to 0.1
B, MC, BIN = 1.0, 1.0, 0.1
catalog = np.round(MC - BIN / 2 + rng.exponential(1 / (B * np.log(10)), 2000), 1)
b, b_error = b_value(catalog, MC, BIN)
print(f"b-value: {b:.3f} ± {b_error:.3f}  planted: {B}")
assert abs(b - B) < 3 * b_error

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3), layout="constrained")
ax[0].scatter(distance, log_amplitude - m[1] * magnitude, s=6, c="0.6", label="readings")
r = np.array([10, 200])
ax[0].plot(r, m[0] + m[2] * np.log10(r), c="C3", label="least squares")
ax[0].plot(r, TRUTH[0] + TRUTH[2] * np.log10(r), "k--", lw=1, label="planted")
ax[0].set(xscale="log", xlabel="distance (km)", ylabel="log$_{10}$ amplitude $-$ $b M$", title="Attenuation")
bins = np.arange(MC, catalog.max() + BIN, BIN)
count = np.array([(catalog >= edge - BIN / 2).sum() for edge in bins])
ax[1].semilogy(bins, count, "o", ms=3, c="0.6", label="catalogue")
ax[1].semilogy(bins, len(catalog) * 10 ** (-b * (bins - MC)), c="C3", label=f"b = {b:.2f} ± {b_error:.2f}")
ax[1].semilogy(bins, len(catalog) * 10 ** (-B * (bins - MC)), "k--", lw=1, label="planted, b = 1")
ax[1].set(xlabel="magnitude", ylabel="events at or above", ylim=(0.5, None), title="Gutenberg–Richter")
for a in ax:
    a.legend(frameon=False, fontsize=8)
fig.savefig("examples/figures/magnitude.png", dpi=200)
