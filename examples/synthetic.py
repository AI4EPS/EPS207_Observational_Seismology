"""A planted region for the examples: stations, earthquakes and picks, in the tables the research codes read."""
import numpy as np
import pandas as pd

VELOCITY = {"P": 6.0, "S": 6.0 / 1.73}
START = pd.Timestamp("2026-01-01")


def make_stations(rng, n_station=16, half_width=20.0):
    x, y = rng.uniform(-half_width, half_width, (2, n_station))
    return pd.DataFrame({"station_id": [f"S{i:02d}" for i in range(n_station)],
                         "x_km": x, "y_km": y, "z_km": rng.uniform(-1.5, 0.0, n_station)})


def make_events(rng, n_event, duration, half_width=12.0):
    x, y = rng.uniform(-half_width, half_width, (2, n_event))
    return pd.DataFrame({"event_index": range(n_event), "x_km": x, "y_km": y, "z_km": rng.uniform(3, 12, n_event),
                         "time": START + pd.to_timedelta(np.sort(rng.uniform(0, duration, n_event)), unit="s")})


def make_picks(rng, events, stations, sigma):
    """A P and an S pick of every event at every station, with Gaussian picking error sigma (s)."""
    picks = events.merge(stations, how="cross", suffixes=("", "_station")).merge(
        pd.DataFrame({"phase_type": ["P", "S"]}), how="cross")
    offset = picks[["x_km", "y_km", "z_km"]].to_numpy() - picks[["x_km_station", "y_km_station", "z_km_station"]].to_numpy()
    t = np.linalg.norm(offset, axis=1) / picks.phase_type.map(VELOCITY) + rng.normal(0, sigma, len(picks))
    picks["phase_time"] = picks.time + pd.to_timedelta(t, unit="s")
    return picks[["event_index", "station_id", "phase_type", "phase_time"]]
