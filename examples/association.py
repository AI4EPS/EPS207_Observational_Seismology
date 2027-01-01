"""Mix the picks of ten earthquakes in one minute with false picks, and sort them out again."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eps207.association import associate
from examples.synthetic import START, VELOCITY, make_events, make_picks, make_stations

rng = np.random.default_rng(0)
stations = make_stations(rng)
events = make_events(rng, n_event=10, duration=60)
picks = make_picks(rng, events, stations, sigma=0.05)
picks = picks[rng.random(len(picks)) < 0.8]      # a fifth of the picks are missed
n_false = 60
false = pd.DataFrame({"event_index": -1, "station_id": rng.choice(stations.station_id, n_false),
                      "phase_type": rng.choice(["P", "S"], n_false),
                      "phase_time": START + pd.to_timedelta(rng.uniform(0, 70, n_false), unit="s")})
picks = pd.concat([picks, false], ignore_index=True)

found, assigned = associate(picks.drop(columns="event_index"), stations, VELOCITY, n_start=70)

# a planted event is recovered if one found event holds 90% of its picks, and they make up 90% of that event
table = pd.crosstab(picks.event_index, assigned.event_index).drop(index=-1).drop(columns=-1, errors="ignore")
total = picks.event_index.value_counts()[table.index], assigned.event_index.value_counts()[table.columns]
recovered = ((table.ge(0.9 * total[0], axis=0)) & (table.ge(0.9 * total[1], axis=1))).any(axis=1)
print(f"{len(found)} events found; {recovered.sum()} of the {len(events)} planted events recovered")
print(f"{(assigned.event_index[picks.event_index == -1] == -1).mean():.0%} of the false picks left out")
assert recovered.sum() >= 9 and len(found) <= 11

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True, sharey=True, layout="constrained")
x = picks.station_id.map(stations.set_index("station_id").x_km)
t = (picks.phase_time - START).dt.total_seconds()
ax[0].scatter(t, x, s=6, c="0.3")
ax[0].set(xlabel="time (s)", ylabel="station, east (km)", title=f"{len(picks)} picks")
is_false = assigned.event_index == -1
ax[1].scatter(t[is_false], x[is_false], s=6, c="0.8")
ax[1].scatter(t[~is_false], x[~is_false], s=6, c=assigned.event_index[~is_false], cmap="tab10")
ax[1].plot((found.time - START).dt.total_seconds(), found.x_km, "k*", ms=8, label="events found")
ax[1].set(xlabel="time (s)", title=f"{len(found)} events; false picks in gray")
ax[1].legend(frameon=False, fontsize=8)
fig.savefig("examples/figures/association.png", dpi=200)
