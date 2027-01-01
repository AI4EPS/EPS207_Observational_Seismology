"""Mix the picks of ten earthquakes with false picks and sort them out: first well apart, then on top of each other."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eps207.association import associate
from examples.synthetic import START, VELOCITY, make_events, make_picks, make_stations

N_EVENT, N_FALSE, N_TRIAL = 10, 60, 10


def simulate(seed, duration):
    """Ten earthquakes in duration seconds, a fifth of their picks missed, and 60 false picks."""
    rng = np.random.default_rng(seed)
    stations = make_stations(rng)
    picks = make_picks(rng, make_events(rng, N_EVENT, duration), stations, sigma=0.05)
    picks = picks[rng.random(len(picks)) < 0.8]
    false_time = START + pd.to_timedelta(rng.uniform(0, duration + 10, N_FALSE), unit="s")
    false = pd.DataFrame({"event_index": -1, "station_id": rng.choice(stations.station_id, N_FALSE),
                          "phase_type": rng.choice(["P", "S"], N_FALSE), "phase_time": false_time})
    return stations, pd.concat([picks, false], ignore_index=True)


def count_recovered(planted, found):
    """Planted events for which one found event holds 90% of the picks, which make up 90% of that found event."""
    shared = pd.crosstab(planted, found).drop(index=-1).drop(columns=-1, errors="ignore")
    of_planted = shared.div(planted.value_counts()[shared.index], axis=0)
    of_found = shared.div(found.value_counts()[shared.columns], axis=1)
    return ((of_planted >= 0.9) & (of_found >= 0.9)).any(axis=1).sum()


recovered = {}
for duration in (300, 60):
    recovered[duration] = []
    for seed in range(N_TRIAL):
        stations, picks = simulate(seed, duration)
        found, assigned = associate(picks.drop(columns="event_index"), stations, VELOCITY, n_start=duration)
        recovered[duration].append(count_recovered(picks.event_index, assigned.event_index))
    print(f"{N_EVENT} events in {duration} s: {np.mean(recovered[duration]):.1f} recovered on average "
          f"over {N_TRIAL} random cases, {min(recovered[duration])} in the worst")
assert np.mean(recovered[300]) > 9 and np.mean(recovered[60]) > 8

stations, picks = simulate(0, 60)
found, assigned = associate(picks.drop(columns="event_index"), stations, VELOCITY, n_start=60)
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
