"""Double-difference relocation of one cluster of earthquakes (Waldhauser & Ellsworth, 2000), in a uniform Earth.

Two nearby earthquakes i, j share most of their path to station k, so the difference of their travel times,
dt = t_ik - t_jk, depends on the vector between them and hardly on the Earth along the path.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

from eps207.location import travel_time


def differential_times(picks, events, max_separation):
    """dt (s) of every pair of events within max_separation (km) at every station and phase they share."""
    time = events.set_index("event_index").time
    picks = picks.assign(travel_time=(picks.phase_time - picks.event_index.map(time)).dt.total_seconds())
    pairs = picks.merge(picks, on=["station_id", "phase_type"], suffixes=("1", "2")).query("event_index1 < event_index2")
    x = events.set_index("event_index")[["x_km", "y_km", "z_km"]]
    separation = np.linalg.norm(x.loc[pairs.event_index1].to_numpy() - x.loc[pairs.event_index2].to_numpy(), axis=1)
    pairs = pairs[separation < max_separation]
    return pairs[["event_index1", "event_index2", "station_id", "phase_type"]].assign(
        dt=pairs.travel_time1 - pairs.travel_time2)


def relocate(dt, events, stations, velocity, damping=0.01, n_iter=10):
    """Move the events to fit the differential times. Returns events with the new x_km, y_km, z_km and time."""
    row = pd.Series(range(len(events)), index=events.event_index)
    i, j = row[dt.event_index1].to_numpy(), row[dt.event_index2].to_numpy()
    station = stations.set_index("station_id").loc[dt.station_id, ["x_km", "y_km", "z_km"]].to_numpy()
    v = dt.phase_type.map(velocity).to_numpy()
    m = np.column_stack([events[["x_km", "y_km", "z_km"]], np.zeros(len(events))])      # (E, 4): x, y, z, shift of t0

    n, one = len(dt), np.ones(len(dt))
    columns = np.hstack([4 * i[:, None] + np.arange(4), 4 * j[:, None] + np.arange(4)])      # (N, 8)
    for _ in range(n_iter):
        t_i, gradient_i = travel_time(m[i, :3], station, v)
        t_j, gradient_j = travel_time(m[j, :3], station, v)
        r = dt.dt.to_numpy() - ((t_i + m[i, 3]) - (t_j + m[j, 3]))
        values = np.column_stack([gradient_i, one, -gradient_j, -one])      # (N, 8): each row touches two events
        G = csr_matrix((values.ravel(), columns.ravel(), 8 * np.arange(n + 1)), shape=(n, m.size))
        dm = lsqr(G, r, damp=damping)[0].reshape(m.shape)
        m += dm - dm.mean(axis=0)      # differential times do not see a shift of the whole cluster
    return events.assign(x_km=m[:, 0], y_km=m[:, 1], z_km=m[:, 2], time=events.time + pd.to_timedelta(m[:, 3], unit="s"))
