"""Plant a strike-slip earthquake, and recover its moment tensor with the right Earth model and with a wrong one."""
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfilt

from eps207.focal_mechanism import moment_tensor, normal_and_slip
from eps207.moment_tensor import invert, tensor_green

URL = "https://github.com/AI4EPS/EPS207_Observational_Seismology/releases/download/data-2026fall/"
RATE = 10      # samples per second
DEPTH = 7.0
BAND = (0.02, 0.1)      # Hz
NAMES = ("TSS", "TDS", "RSS", "RDS", "RDD", "REX", "ZSS", "ZDS", "ZDD", "ZEX")
rng = np.random.default_rng(0)

data = Path("examples/data")
data.mkdir(exist_ok=True)
for name in ("geysers_green_gil7.npz", "synthetic_true_earth.npz"):
    if not (data / name).exists():
        urlretrieve(URL + name, data / name)
model = np.load(data / "geysers_green_gil7.npz")      # (depth, station, T), cm for 1e20 dyne-cm = 1e13 N m
other = np.load(data / "synthetic_true_earth.npz")      # paths up to 15% slower in the top 5 km
azimuth = np.array([313.6, 79.6, 147.7, 182.6, 6.6, 63.4, 153.1, 54.5])      # Berkeley stations around The Geysers
depth = np.flatnonzero(model["depth_km"] == DEPTH)[0]
green = tensor_green({name: model[name][depth].astype(float) for name in NAMES}, azimuth)
earths = {"right Earth": green,
          "wrong Earth": tensor_green({name: other[name][0].astype(float) for name in NAMES}, azimuth)}


def prepare(x):
    """Band-pass, then 120 s at one sample per second: the same for the waveforms and the Green's functions."""
    return sosfilt(butter(3, BAND, "bandpass", fs=RATE, output="sos"), x, axis=-1)[..., : 120 * RATE : RATE]


def record(green, m, noise=0.05):
    """Waveforms (N, 3, T) of the source m, with white noise of a fraction of each station's peak."""
    u = np.einsum("nckt,k->nct", green, m)
    return prepare(u + noise * np.abs(u).max(axis=(1, 2), keepdims=True) * rng.normal(size=u.shape))


def angle(m1, m2):
    """Angle (degrees) between two tensors: 0 the same source, 90 unrelated. The off-diagonal terms count twice."""
    w = np.array([1, 2, 2, 1, 2, 1])
    return np.degrees(np.arccos(np.clip(w @ (m1 * m2) / np.sqrt((w @ m1**2) * (w @ m2**2)), -1, 1)))


def double_couple(strike, dip, rake):
    return moment_tensor(*normal_and_slip(*np.transpose([(strike, dip, rake)])))[0][np.triu_indices(3)]


G = prepare(green)


def recover(earth, m):
    """Waveforms made in one Earth and inverted with the model's: the tensor, the variance reduction and the waveforms."""
    waveform = record(earths[earth], m)
    return *invert(waveform, G), waveform


# an explosion first pushes the nearest station up and outward
explosion = np.array([1, 0, 0, 1, 0, 1]) @ green[0, 1:]      # (radial and vertical, T)
first = np.argmax(np.abs(explosion[1]) > 0.1 * np.abs(explosion[1]).max())
assert np.all(explosion[:, first] > 0)

planted = [double_couple(rng.uniform(0, 360), np.degrees(np.arccos(rng.random())), rng.uniform(-180, 180))
           for _ in range(40)]
error = {earth: np.median([angle(recover(earth, m)[0], m) for m in planted]) for earth in earths}
print(f"median error over 40 planted tensors: {error['right Earth']:.0f} degrees with the right Earth, "
      f"{error['wrong Earth']:.0f} with the wrong one")
m, variance_reduction = invert(prepare(rng.normal(size=green[:, :, 0].shape)), G)
print(f"noise alone: variance reduction {variance_reduction:.1f}%")
assert error["right Earth"] < 6 < error["wrong Earth"] and variance_reduction < 5

truth = 10 ** (1.5 * 5.0 + 9.1 - 13) * double_couple(335.0, 80.0, -165.0)      # Mw 5.0, in 1e13 N m
fig = plt.figure(figsize=(7.2, 3.9), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1.7, 1])
ax, a = left.subplots(3, 3, sharex=True, sharey="row"), right.subplots()
a.plot(truth / 1e3, "ks", ms=9, mfc="none", label="planted")
for earth, color in {"right Earth": "C0", "wrong Earth": "C3"}.items():
    m, variance_reduction, waveform = recover(earth, truth)
    a.plot(m / 1e3, "o", c=color, ms=5, label=f"{earth}: {angle(m, truth):.0f}° off,\nvariance reduction {variance_reduction:.0f}%")
    print(f"{earth}: {angle(m, truth):.0f} degrees from the planted tensor, variance reduction {variance_reduction:.0f}%")
a.axhline(0, c="0.8", lw=0.7, zorder=0)
a.set_xticks(range(6), ["Mxx", "Mxy", "Mxz", "Myy", "Myz", "Mzz"], fontsize=8)
a.set(ylabel="moment (10$^{16}$ N m)", ylim=(-4, 9))
a.legend(frameon=False, fontsize=8, loc="upper left")
fit = np.einsum("nckt,k->nct", G, m)
for row, n in zip(ax, (0, 2, 6)):
    for c, component in enumerate(("transverse", "radial", "vertical")):
        row[c].plot(waveform[n, c], "k", lw=0.8)
        row[c].plot(fit[n, c], "C3", lw=0.8)
        row[c].set_title(component if n == 0 else None, fontsize=9)
    row[0].set_ylabel(f"{model['distance_km'][n]:.0f} km")
    row[0].set_yticks([])
ax[-1, 1].set_xlabel("time after the origin (s)")
left.suptitle("Records from the wrong Earth (black) and the fit (red)", fontsize=10)
fig.savefig("examples/figures/moment_tensor.png", dpi=200)
