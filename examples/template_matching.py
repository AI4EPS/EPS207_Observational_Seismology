"""Hide ten repeats of an earthquake in an hour of noise, and find them with the earthquake as the template."""
import matplotlib.pyplot as plt
import numpy as np

from eps207.template_matching import match_template, time_shift

RATE = 100      # samples per second
rng = np.random.default_rng(0)
n_channel, n_template, n_data = 6, 200, 3600 * RATE
shift = rng.integers(0, 500, n_channel)      # moveout: when the template starts on each channel (samples)
shift -= shift.min()
template = np.exp(-np.arange(n_template) / 50) * rng.normal(size=(n_channel, n_template))
template /= template.std(axis=1, keepdims=True)

data = rng.normal(size=(n_channel, n_data))      # noise of unit amplitude
planted = np.sort(rng.choice(np.arange(5, 355), 10, replace=False)) * 1000
amplitude = 10 ** rng.uniform(-0.5, 0.5, 10)      # signal-to-noise ratios from 0.3 to 3
for start, a in zip(planted, amplitude):
    for c in range(n_channel):
        data[c, start + shift[c] : start + shift[c] + n_template] += a * template[c]

index, correlation, cc = match_template(template, data, shift)
hit = np.isin(index, planted)
print(f"{len(index)} detections: {hit.sum()} of {len(planted)} repeats, {(~hit).sum()} false")
assert hit.sum() == len(planted) and np.all(hit)

# delay one channel by 3.4 samples and measure it, as relocation needs
frequency = np.fft.rfftfreq(n_data)
smooth = np.fft.irfft(np.fft.rfft(data[0]) * np.exp(-((frequency / 0.1) ** 2)), n_data)
delayed = np.fft.irfft(np.fft.rfft(smooth) * np.exp(-2j * np.pi * frequency * 3.4), n_data)
strongest = planted[amplitude.argmax()]
_, _, cc_delayed = match_template(smooth[None, strongest : strongest + n_template], delayed[None], shift=[0])
measured = time_shift(cc_delayed, strongest, max_shift=10)[0]
print(f"time shift: {measured:.2f} samples, planted 3.40")
assert abs(measured - 3.4) < 0.1

fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.8), layout="constrained")
weakest = planted[amplitude.argmin()] + shift[0]
window = slice(weakest - 300, weakest + 500)
t = np.arange(n_data) / RATE
ax[0].plot(t[window], data[0, window], c="0.6", lw=0.7, label="record")
ax[0].plot(t[weakest : weakest + n_template], amplitude.min() * template[0], c="C3", lw=0.9, label="hidden repeat")
ax[0].set(ylabel="amplitude", xlabel="time (s)", title=f"The weakest repeat, {amplitude.min():.1f} of the noise, on one channel")
stack = cc.mean(axis=0)
ax[1].plot(t[: len(stack)] / 60, stack, c="0.6", lw=0.3)
ax[1].plot(index / RATE / 60, correlation, "v", c="C3", ms=5, label="detections")
ax[1].set(xlabel="time (min)", ylabel="mean correlation", ylim=(-0.2, 1.1),
          title="Every repeat stands out after averaging six channels")
for a in ax:
    a.legend(frameon=False, fontsize=8, loc="upper left")
fig.savefig("examples/figures/template_matching.png", dpi=200)
