"""Earthquake location by Gauss-Newton least squares (Geiger, 1912), in a uniform Earth.

An earthquake is m = (x, y, z, t0). Its wave reaches station s_i at t_i = t0 + |x - s_i| / v_i.
"""
import numpy as np
import pandas as pd


def pick_arrays(picks, stations, velocity):
    """The picks as arrays: seconds after the first pick (N,), station positions (N, 3), wave speeds (N,)."""
    assert picks.phase_type.isin(velocity.keys()).all(), f"phase_type must be one of {list(velocity)}"
    t = (picks.phase_time - picks.phase_time.min()).dt.total_seconds().to_numpy()
    station = stations.set_index("station_id").loc[picks.station_id, ["x_km", "y_km", "z_km"]].to_numpy()
    return t, station, picks.phase_type.map(velocity).to_numpy()


def travel_time(source, station, velocity):
    """Travel times (N,) and their gradient with respect to the source (N, 3)."""
    offset = source - station
    distance = np.linalg.norm(offset, axis=-1)
    return distance / velocity, offset / (distance * velocity)[:, None]


def linearize(m, t_obs, station, velocity):
    """Residuals r (N,) and G = dt/dm (N, 4) at m, so that a small step dm should satisfy G dm = r."""
    t, gradient = travel_time(m[:3], station, velocity)
    return t_obs - (m[3] + t), np.column_stack([gradient, np.ones(len(t))])


def gauss_newton_step(G, r, w, damping=0.0):
    """Solve (G'WG + damping diag(G'WG)) dm = G'W r. Damping shortens the step where the data say little."""
    GtWG = (G.T * w) @ G
    return np.linalg.solve(GtWG + damping * np.diag(np.diag(GtWG)), G.T @ (w * r))


def huber_weight(r, sigma):
    """1 for residuals within 1.345 sigma, then falling as 1/|r|, so that one bad pick cannot drag the location."""
    return 1 / np.maximum(1, np.abs(r) / (1.345 * sigma))


def locate(picks, stations, velocity, sigma=0.05, start_depth=5.0, max_iter=100):
    """Locate one earthquake. sigma is the picking error (s).

    Returns the event (x_km, y_km, z_km, time) and the covariance (4, 4) of (x, y, z, t0), in km and s. The covariance
    assumes that every picking error is of size sigma, so bad picks and a wrong velocity make it too small.
    """
    t_obs, station, v = pick_arrays(picks, stations, velocity)
    first = np.argmin(t_obs)
    m = np.array([*station[first, :2], start_depth, t_obs[first]])      # under the station that saw it first
    assert start_depth > station[first, 2], "the starting depth must be below the first station"
    for _ in range(max_iter):
        r, G = linearize(m, t_obs, station, v)
        w = huber_weight(r, sigma)
        dm = gauss_newton_step(G, r, w)
        m = m + dm
        if np.abs(dm).max() < 1e-5:
            break
    covariance = sigma**2 * np.linalg.inv((G.T * w) @ G)
    time = picks.phase_time.min() + pd.Timedelta(seconds=m[3])
    return pd.Series({"x_km": m[0], "y_km": m[1], "z_km": m[2], "time": time}), covariance
