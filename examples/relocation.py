"""Plant two parallel faults 600 m apart. Structure under the stations blurs them; differential times separate them."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eps207.location import locate
from eps207.relocation import differential_times, relocate
from examples.synthetic import VELOCITY, make_events, make_picks, make_stations

XYZ = ["x_km", "y_km", "z_km"]
STRIKE = np.array([0.8, 0.6])      # unit vector along the faults (east, north)
NORMAL = np.array([-0.6, 0.8])

rng = np.random.default_rng(1)
stations = make_stations(rng)
n_event = 80
events = make_events(rng, n_event, duration=86400)
along, fault = rng.uniform(-1.5, 1.5, n_event), rng.choice([-0.3, 0.3], n_event)
events[["x_km", "y_km"]] = along[:, None] * STRIKE + fault[:, None] * NORMAL
events["z_km"] = rng.uniform(7, 9, n_event)

# the same delay for every event at a station and phase (0.15 s), then the error of the time itself
delay = {(s, p): rng.normal(0, 0.15) for s in stations.station_id for p in "PS"}


def delayed_picks(sigma):
    picks = make_picks(rng, events, stations, sigma)
    shift = [delay[key] for key in zip(picks.station_id, picks.phase_type)]
    return picks.assign(phase_time=picks.phase_time + pd.to_timedelta(shift, unit="s"))


picks, correlated = delayed_picks(0.05), delayed_picks(0.003)      # analyst picks; cross-correlation times
located = pd.DataFrame([{"event_index": i, **locate(p, stations, VELOCITY)[0]} for i, p in picks.groupby("event_index")])
relocated = relocate(differential_times(picks, located, 2.0), located, stations, VELOCITY)
relocated_cc = relocate(differential_times(correlated, located, 2.0), located, stations, VELOCITY)


def relative_error(catalog):
    """Median distance (m) of the events from the truth, each cluster measured from its own centre."""
    error = (catalog[XYZ] - catalog[XYZ].mean()) - (events[XYZ] - events[XYZ].mean())
    return 1e3 * np.median(np.linalg.norm(error, axis=1))


results = {"planted": events, "located one by one": located, "double difference, picks": relocated,
           "double difference, correlation": relocated_cc}
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.6), sharex=True, sharey=True, layout="constrained")
for a, (name, catalog) in zip(ax, results.items()):
    print(f"{name}: relative error {relative_error(catalog):.0f} m")
    center = catalog[["x_km", "y_km"]] - catalog[["x_km", "y_km"]].mean()
    a.scatter(*center.to_numpy().T, s=5, c=np.where(fault > 0, "C3", "C0"))
    a.set_title(name.replace(", ", ",\n").replace("located ", "located\n"), fontsize=8)
    a.set(xlabel="east (km)", aspect="equal")
ax[0].set_ylabel("north (km)")
fig.savefig("examples/figures/relocation.png", dpi=200)
assert relative_error(relocated) < relative_error(located)
assert relative_error(relocated_cc) < 30
