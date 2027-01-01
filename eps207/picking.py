"""Phase picking with a small convolutional network, after PhaseNet (Zhu & Beroza, 2019)."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

PHASES = ["noise", "P", "S"]      # the three classes, in the order of the network's output


class Picker(nn.Sequential):
    """Waveforms (B, 3, T) -> scores (B, 3, T) of noise, P and S at every sample.

    Each layer looks three times farther than the last, so five layers of kernel 7 see 727 samples (7 s at 100 Hz).
    PhaseNet is a U-Net instead: it shortens the record, then lengthens it again.
    """

    def __init__(self, channels=32, kernel=7, dilations=(1, 3, 9, 27, 81)):
        layers = []
        for c_in, d in zip([3] + [channels] * len(dilations), dilations):
            layers += [nn.Conv1d(c_in, channels, kernel, padding="same", dilation=d), nn.BatchNorm1d(channels), nn.ReLU()]
        super().__init__(*layers, nn.Conv1d(channels, len(PHASES), 1))


def normalize(waveform):
    """Zero mean and unit standard deviation for each component, (..., T)."""
    waveform = waveform - waveform.mean(dim=-1, keepdim=True)
    return waveform / (waveform.std(dim=-1, keepdim=True) + 1e-6)


def make_target(p_index, s_index, n_sample, width=10.0):
    """Target probabilities (3, T): a Gaussian of standard deviation width (samples) at each pick, noise elsewhere."""
    t = np.arange(n_sample)
    p, s = [np.exp(-0.5 * ((t[:, None] - index) / width) ** 2).sum(axis=1).clip(max=1) for index in (p_index, s_index)]
    noise = (1 - p - s).clip(min=0)
    return torch.tensor(np.stack([noise, p, s]) / (noise + p + s), dtype=torch.float32)


def train(model, waveform, target, n_epoch=30, batch_size=32, lr=3e-3):
    """Minimize the cross-entropy between the predicted and the target probabilities. Returns the loss per epoch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(n_epoch):
        model.train()
        losses = []
        for batch in torch.randperm(len(waveform)).split(batch_size):
            loss = F.cross_entropy(model(normalize(waveform[batch])), target[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append(np.mean(losses))
    return history


@torch.no_grad()
def predict(model, waveform):
    """Probabilities (B, 3, T) of noise, P and S."""
    model.eval()
    return model(normalize(waveform)).softmax(dim=1)


def detect_picks(probability, threshold=0.3, min_separation=50):
    """Peaks of the P and S probabilities (3, T) of one record, in PhaseNet's columns."""
    picks = []
    for phase, p in zip(PHASES[1:], probability[1:]):
        index, peak = find_peaks(p, height=threshold, distance=min_separation)
        picks.append(pd.DataFrame({"phase_index": index, "phase_type": phase, "phase_score": peak["peak_heights"]}))
    return pd.concat(picks, ignore_index=True)
