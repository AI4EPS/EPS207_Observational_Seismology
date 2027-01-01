"""Plant earthquakes, give a tenth of their picks large errors, and locate them one by one."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

from eps207.location import locate
from examples.synthetic import VELOCITY, make_events, make_picks, make_stations

SIGMA = 0.05      # picking error (s)
XYZ = ["x_km", "y_km", "z_km"]

rng = np.random.default_rng(0)
stations = make_stations(rng)
events = make_events(rng, n_event=200, duration=86400)
picks = make_picks(rng, events, stations, SIGMA)
bad = rng.random(len(picks)) < 0.1
outliers = picks.copy()
outliers.loc[bad, "phase_time"] += pd.to_timedelta(rng.uniform(-3, 3, bad.sum()), unit="s")


def location_errors(picks, huber_sigma=SIGMA):
    """Distance (km) of each location from the truth, and whether the 95% error ellipsoid holds the truth."""
    distance, inside = [], []
    for truth, (_, picks_event) in zip(events.itertuples(), picks.groupby("event_index")):
        event, covariance = locate(picks_event, stations, VELOCITY, huber_sigma)
        error = (event[XYZ] - [truth.x_km, truth.y_km, truth.z_km]).to_numpy(float)
        distance.append(np.linalg.norm(error))
        inside.append(error @ np.linalg.solve(covariance[:3, :3], error) < chi2.ppf(0.95, df=3))
    return np.array(distance), np.mean(inside)


clean, coverage = location_errors(picks)
huber, coverage_bad = location_errors(outliers)
plain, _ = location_errors(outliers, huber_sigma=1e3)      # so wide that every pick has weight 1
print(f"median error: {1e3 * np.median(clean):.0f} m; the 95% ellipsoid holds the truth {coverage:.0%} of the time")
print(f"with 10% bad picks: {1e3 * np.median(huber):.0f} m with the Huber weights, {1e3 * np.median(plain):.0f} m without")
print(f"the ellipsoid, which knows nothing of bad picks, then holds the truth only {coverage_bad:.0%} of the time")
assert 0.90 < coverage < 0.99
assert np.median(huber) < 1.5 * np.median(clean) < np.median(plain)

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained")
located = pd.DataFrame([locate(p, stations, VELOCITY)[0] for _, p in outliers[outliers.event_index < 30].groupby("event_index")])
ax[0].plot(stations.x_km, stations.y_km, "^", c="0.6", label="stations")
ax[0].plot(events.x_km[:30], events.y_km[:30], "o", mfc="none", c="k", label="planted")
ax[0].plot(located.x_km, located.y_km, ".", c="C3", label="located")
ax[0].set(xlabel="east (km)", ylabel="north (km)", aspect="equal", title="30 of the earthquakes")
ax[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
for error, color, label in [(clean, "k", "good picks"), (huber, "C3", "10% bad picks, Huber"),
                            (plain, "0.6", "10% bad picks, least squares")]:
    ax[1].plot(np.sort(error), np.linspace(0, 100, len(error)), c=color, label=label)
ax[1].set(xscale="log", xlim=(0.001, 20), xlabel="location error (km)", ylabel="events within (%)", title="Huber weights resist bad picks")
ax[1].legend(frameon=False, fontsize=7, loc="upper left")
fig.savefig("examples/figures/location.png", dpi=200)
