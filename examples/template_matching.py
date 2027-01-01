"""Hide smaller copies of a real earthquake in 34 minutes of real noise, and find them with it."""
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

from eps207.template_matching import match_template, time_shift

URL = "https://github.com/AI4EPS/EPS207_Observational_Seismology/releases/download/data-2026fall/"
RATE = 100      # samples per second
rng = np.random.default_rng(0)

path = Path("examples/data/geysers_patch_2016.npz")
path.parent.mkdir(exist_ok=True)
if not path.exists():
    urlretrieve(URL + path.name, path)
arrays = np.load(path)
# 60 Geysers earthquakes on the vertical of 10 stations: 37 s of noise, then the earthquake in the last 10 s
record = arrays["net"][:, :, 2].astype(float) * arrays["net_scale"][:, :, 2, None]      # (60, 10, 4700), µm/s
record = sosfiltfilt(butter(4, [5, 20], "bandpass", fs=RATE, output="sos"), record, axis=-1)
quiet = np.delete(record, [13, 57], axis=0)[:, :, 100:3600]      # another earthquake arrives in these two
noise = np.concatenate(quiet, axis=-1)      # (10, 203000)

n_template = 2 * RATE
p_index = 3700 + arrays["p_index"][arrays["net_event"][0]].astype(int)
start = p_index - 20      # the template starts 0.2 s before P, at a different time on each station
shift = start - start.min()
template = np.stack([record[0, c, s : s + n_template] for c, s in enumerate(start)])      # the first earthquake, M 1.4

data = noise.copy()
planted = np.sort(rng.choice(np.arange(5, 198), 20, replace=False)) * 1000
smaller = rng.permutation(np.linspace(2, 4, 20))      # magnitudes below the template: waves 100 to 10,000 times smaller
for p, dm in zip(planted, smaller):
    for c, s in enumerate(shift):
        data[c, p + s : p + s + n_template] += 10**-dm * template[c]

index, correlation, cc = match_template(template, data, shift)
found = np.array([np.abs(index - p).min() <= 2 for p in planted])
n_false = len(index) - found.sum()
n_null = len(match_template(template, noise, shift)[0])
print(f"{found.sum()} of {len(planted)} copies found, {n_false} false detections; {n_null} detections in the noise alone")
print(f"found up to {smaller[found].max():.1f} magnitudes below the template; the first miss is at {smaller[~found].min():.1f}")
assert found[smaller < 2.5].all() and n_false == 0 and n_null == 0

# delay the earthquake's record at one station by 3.4 samples and measure it, as relocation needs
trace = record[0, 0]
delayed = np.fft.irfft(np.fft.rfft(trace) * np.exp(-2j * np.pi * np.fft.rfftfreq(len(trace)) * 3.4), len(trace))
_, _, cc_delayed = match_template(template[:1], delayed[None], shift=[0])
measured = time_shift(cc_delayed, start[0], max_shift=10)[0]
print(f"time shift: {measured:.2f} samples, planted 3.40")
assert abs(measured - 3.4) < 0.1

fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.8), layout="constrained")
k = np.flatnonzero(found)[smaller[found].argmax()]      # the smallest copy that was found
station = 1
weakest = planted[k] + shift[station]
t = np.arange(data.shape[1]) / RATE
window = slice(weakest - 300, weakest + 500)
ax[0].plot(t[window], data[station, window], c="0.6", lw=0.7, label="record")
ax[0].plot(t[weakest : weakest + n_template], 10 ** -smaller[k] * template[station], c="C3", lw=0.9, label="hidden copy")
ax[0].set(ylabel="velocity (µm/s)", xlabel="time (s)",
          title=f"The smallest copy found, {smaller[k]:.1f} magnitudes below the template, at one station")
stack = cc.mean(axis=0)
ax[1].plot(t[: len(stack)] / 60, stack, c="0.6", lw=0.3)
ax[1].plot(index / RATE / 60, correlation, "v", c="C3", ms=5, label="detections")
ax[1].plot(planted[~found] / RATE / 60, np.full((~found).sum(), -0.12), "^", c="k", ms=5, label="missed copies")
ax[1].set(xlabel="time (min)", ylabel="mean correlation", ylim=(-0.2, 1.25), title="The average over ten stations")
for a in ax:
    a.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
fig.savefig("examples/figures/template_matching.png", dpi=200)
