"""Train the small picker on 900 labelled windows from The Geysers, and score it on earthquakes it has not seen."""
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from eps207.picking import Picker, detect_picks, make_target, predict, train

URL = "https://github.com/AI4EPS/EPS207_Observational_Seismology/releases/download/data-2026fall/"
RATE = 100      # samples per second
TOLERANCE = 10      # a pick within 0.1 s of the analyst's is correct

data = Path("examples/data")
data.mkdir(exist_ok=True)
for name in ("geysers_picking_2016.npz", "geysers_picking_2016.csv.gz"):
    if not (data / name).exists():
        urlretrieve(URL + name, data / name)
arrays = np.load(data / "geysers_picking_2016.npz")
windows = pd.read_csv(data / "geysers_picking_2016.csv.gz")
label = {"P": arrays["p_index"], "S": arrays["s_index"]}      # (windows, 4), -1 where there is no pick

# a window whose S was never labelled would teach the network to call its S wave noise
complete = windows.s_labelled | (windows.kind == "noise")
train_set = np.flatnonzero((windows.set == "train") & complete)
test_set = np.flatnonzero((windows.set == "test") & complete)
print(f"{len(train_set)} training and {len(test_set)} test windows; "
      f"{((windows.set == 'test') & ~complete).sum()} test windows left out, their S unlabelled")
waveform = torch.tensor(arrays["waveform"].astype(np.float32))      # (windows, 3, 3000)
target = torch.stack([make_target(p[p >= 0], s[s >= 0], waveform.shape[-1]) for p, s in zip(label["P"], label["S"])])

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = Picker().to(device)
history = train(model, waveform[train_set].to(device), target[train_set].to(device))
probability = predict(model, waveform[test_set].to(device)).cpu().numpy()


def score(phase):
    """Precision and recall on the test windows."""
    n_correct = n_pick = n_label = 0
    for p, index in zip(probability, label[phase][test_set]):
        picks = detect_picks(p).query("phase_type == @phase").phase_index.to_numpy()
        index = index[index >= 0]
        n_correct += sum(np.any(np.abs(picks - i) <= TOLERANCE) for i in index)
        n_pick, n_label = n_pick + len(picks), n_label + len(index)
    return n_correct / n_pick, n_correct / n_label


for phase in "PS":
    precision, recall = score(phase)
    print(f"{phase}: precision {precision:.2f}, recall {recall:.2f}")
    assert min(precision, recall) > 0.75

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), width_ratios=[1, 2], layout="constrained")
ax[0].semilogy(np.arange(len(history)) + 1, history, c="k")
ax[0].set(xlabel="epoch", ylabel="cross-entropy", title="Training")
k = np.flatnonzero(windows.kind[test_set] == "event")[0]
t = np.arange(waveform.shape[-1]) / RATE
for c, name in enumerate("ENZ"):
    ax[1].plot(t, waveform[test_set[k], c] / waveform[test_set[k], c].abs().max() / 2 + 3.5 - c, c="0.5", lw=0.4)
    ax[1].text(0, 3.6 - c, name)
for c, (phase, color) in enumerate([("P", "C0"), ("S", "C3")], start=1):
    ax[1].plot(t, probability[k, c], c=color, label=f"{phase} probability")
    for i in label[phase][test_set[k]]:
        if i >= 0:
            ax[1].axvline(i / RATE, c=color, lw=0.8, ls=":")
ax[1].set(xlabel="time (s)", yticks=[0, 1], title="A test window (dotted: analyst's picks)")
ax[1].legend(frameon=False, fontsize=8, loc="center right")
fig.savefig("examples/figures/picking.png", dpi=200)
