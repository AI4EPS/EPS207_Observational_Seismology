"""Phase association by expectation-maximization, after GaMMA (Zhu et al., 2022).

A Gaussian mixture in which each cluster is an earthquake: its mean is the arrival time the earthquake predicts at the
pick's station, so updating the mean is locating the earthquake. One more, uniform cluster takes the false picks.
"""
import numpy as np
import pandas as pd

from eps207.location import gauss_newton_step, linearize, pick_arrays


def linearize_events(m, t_obs, station, velocity):
    """Residual r (N, K) of every pick for every event, and its derivatives G (N, K, 4)."""
    r, G = zip(*[linearize(m_k, t_obs, station, velocity) for m_k in m])
    return np.stack(r, axis=1), np.stack(G, axis=1)


def expectation(r, sigma, fraction, duration):
    """E-step: the probability (N, K + 1) that pick i belongs to event k; the last column is the false picks."""
    log_normal = -0.5 * (r / sigma) ** 2 - np.log(np.sqrt(2 * np.pi) * sigma)      # (N, K)
    log_uniform = np.full((len(r), 1), -np.log(duration))
    log_p = np.log(fraction) + np.hstack([log_normal, log_uniform])
    return np.exp(log_p - np.logaddexp.reduce(log_p, axis=1, keepdims=True))


def maximization(m, r, G, gamma, sigma_min, damping):
    """M-step: move each event one Gauss-Newton step (not all the way), with its picks weighted by gamma, and update
    its residual spread and its share of the picks."""
    gamma_event = gamma[:, :-1]
    m = m + np.array([gauss_newton_step(G[:, k], r[:, k], gamma_event[:, k], damping) for k in range(len(m))])
    sigma = np.sqrt((gamma_event * r**2).sum(axis=0) / gamma_event.sum(axis=0) + sigma_min**2)
    return m, sigma, gamma.mean(axis=0)


def associate(picks, stations, velocity, n_start, min_picks=8, sigma_start=2.0, sigma_min=0.05, damping=0.1,
              start_depth=5.0, n_iter=200):
    """Group picks into earthquakes, from n_start candidates spread evenly in time: about one per second of picks.

    sigma_min is the picking error (s). Returns the events that keep at least min_picks picks, and the picks with
    their event_index (-1: false pick).
    """
    t_obs, station, v = pick_arrays(picks, stations, velocity)
    duration = np.ptp(t_obs)
    x, y, _ = station.mean(axis=0)
    m = np.array([[x, y, start_depth, t0] for t0 in np.linspace(0, duration, n_start)])      # (K, 4)
    sigma = np.full(n_start, sigma_start)
    fraction = np.full(n_start + 1, 1 / (n_start + 1))
    for _ in range(n_iter):
        r, G = linearize_events(m, t_obs, station, v)
        gamma = expectation(r, sigma, fraction, duration)
        alive = gamma[:, :-1].sum(axis=0) > 1      # a candidate left with less than one pick is dropped
        m, sigma, fraction = maximization(m[alive], r[:, alive], G[:, alive], gamma[:, np.r_[alive, True]],
                                          sigma_min, damping)

    r, _ = linearize_events(m, t_obs, station, v)
    label = expectation(r, sigma, fraction, duration).argmax(axis=1)      # len(m): the false picks
    keep = np.flatnonzero(np.bincount(label, minlength=len(m) + 1)[:-1] >= min_picks)
    keep = keep[np.argsort(m[keep, 3])]
    event_index = np.full(len(m) + 1, -1)
    event_index[keep] = np.arange(len(keep))
    events = pd.DataFrame(m[keep, :3], columns=["x_km", "y_km", "z_km"])
    events["time"] = picks.phase_time.min() + pd.to_timedelta(m[keep, 3], unit="s")
    events.insert(0, "event_index", range(len(keep)))
    return events, picks.assign(event_index=event_index[label])
