"""Template matching: find the repeats of a known earthquake in a continuous record (Gibbons & Ringdal, 2006)."""
import numpy as np
from scipy.signal import correlate, find_peaks


def normalized_cross_correlation(template, data):
    """Correlation coefficient of template (n,) with every window of data (N,): (N - n + 1,), in [-1, 1]."""
    n = len(template)
    template = (template - template.mean()) / template.std()
    data = data - data.mean()
    window_sum = np.cumsum(np.r_[0, data])
    window_sum2 = np.cumsum(np.r_[0, data**2])
    mean = (window_sum[n:] - window_sum[:-n]) / n
    variance = (window_sum2[n:] - window_sum2[:-n]) / n - mean**2
    dead = variance < 1e-12 * data.var()      # a gap filled with zeros correlates with nothing
    return np.where(dead, 0, correlate(data, template, mode="valid") / (n * np.sqrt(np.where(dead, 1, variance))))


def match_template(template, data, shift, threshold=8.0, min_separation=100):
    """Scan data (C, N) with template (C, n), whose channel c starts shift[c] samples after the first one.

    Returns the detections: the sample where the first channel's match starts, the mean correlation there, and the
    correlation traces (C, L), each advanced by its shift. The threshold is in median absolute deviations of the live
    part of the record.
    """
    L = data.shape[1] - template.shape[1] - max(shift) + 1
    cc = np.stack([normalized_cross_correlation(template[c], data[c])[s : s + L] for c, s in enumerate(shift)])
    stack = cc.mean(axis=0)
    live = stack[stack != 0]
    mad = np.median(np.abs(live - np.median(live)))
    index, _ = find_peaks(stack, height=threshold * mad, distance=min_separation)
    return index, stack[index], cc


def time_shift(cc, index, max_shift):
    """Arrival time of a detection on each channel (C,), in samples after index: the peak of a parabola through cc."""
    assert max_shift <= index < cc.shape[1] - max_shift, "the detection is too close to an end of the record"
    window = cc[:, index - max_shift : index + max_shift + 1]
    k = window[:, 1:-1].argmax(axis=1) + 1
    left, peak, right = window[np.arange(len(cc)), [k - 1, k, k + 1]]
    return k - max_shift + 0.5 * (left - right) / (left - 2 * peak + right)
