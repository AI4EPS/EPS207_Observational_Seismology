"""Plant mechanisms, reverse a tenth of their first motions, and recover them with many and with few stations."""
import matplotlib.pyplot as plt
import numpy as np

from eps207.focal_mechanism import grid_search, kagan_angle, normal_and_slip, p_radiation, ray_direction

rng = np.random.default_rng(0)


def observe(mechanism, n_station, bad_fraction=0.1):
    """Ray angles and first motions (+1 up, -1 down) at random stations; bad_fraction of them are reversed."""
    azimuth, takeoff = rng.uniform(0, 360, n_station), np.degrees(np.arccos(rng.uniform(-0.8, 0.8, n_station)))
    normal, slip = normal_and_slip(*np.transpose([mechanism]))
    polarity = np.sign(p_radiation(ray_direction(azimuth, takeoff), normal, slip)[:, 0])
    return azimuth, takeoff, polarity * np.where(rng.random(n_station) < bad_fraction, -1, 1)


def draw_mechanism(ax, mechanism, **style):
    """Nodal lines on the lower hemisphere, equal-area projection."""
    x, y = np.meshgrid(np.linspace(-1, 1, 201), np.linspace(-1, 1, 201))
    radius = np.hypot(x, y)
    inside = radius <= 1
    takeoff = 180 - 2 * np.degrees(np.arcsin(np.where(inside, radius, 0) / np.sqrt(2)))
    ray = ray_direction(np.degrees(np.arctan2(x, y)), takeoff).reshape(-1, 3)
    A = p_radiation(ray, *normal_and_slip(*np.transpose([mechanism]))).reshape(x.shape)
    ax.contour(x, y, np.where(inside, A, np.nan), levels=[0], **style)


def draw_polarities(ax, azimuth, takeoff, polarity):
    """Rays that leave upward are drawn where they would leave through the lower hemisphere."""
    azimuth = np.radians(np.where(takeoff < 90, azimuth + 180, azimuth))
    radius = np.sqrt(2) * np.sin(np.radians(np.minimum(takeoff, 180 - takeoff)) / 2)
    x, y = radius * np.sin(azimuth), radius * np.cos(azimuth)
    for sign, face, label in [(1, "k", "up"), (-1, "w", "down")]:
        ax.scatter(x[polarity == sign], y[polarity == sign], s=12, fc=face, ec="k", lw=0.7, zorder=3, label=label)


truth = (335.0, 80.0, -165.0)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), layout="constrained")
error = {}
for a, n_station in zip(ax, (60, 12)):
    azimuth, takeoff, polarity = observe(truth, n_station)
    best, acceptable = grid_search(azimuth, takeoff, polarity)
    for mechanism in rng.permutation(acceptable)[:40]:
        draw_mechanism(a, mechanism, colors="0.8", linewidths=0.4)
    draw_mechanism(a, truth, colors="k", linewidths=1.2)
    draw_mechanism(a, best, colors="C3", linewidths=1.2)
    draw_polarities(a, azimuth, takeoff, polarity)
    a.add_patch(plt.Circle((0, 0), 1, fill=False))
    a.set(aspect="equal", title=f"{n_station} stations: {len(acceptable)}\nacceptable mechanisms")
    a.axis("off")

    planted = np.column_stack([rng.uniform(0, 360, 40), np.degrees(np.arccos(rng.random(40))), rng.uniform(-180, 180, 40)])
    error[n_station] = [kagan_angle(grid_search(*observe(m, n_station))[0], m) for m in planted]
    print(f"{n_station} stations: median error {np.median(error[n_station]):.0f} degrees over 40 planted mechanisms")
    ax[2].plot(np.sort(error[n_station]), np.linspace(0, 100, 40), c={60: "C3", 12: "C0"}[n_station], label=f"{n_station} stations")
ax[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(-0.15, -0.15))
ax[2].set(xlabel="error, Kagan angle (°)", ylabel="mechanisms within (%)", title="40 planted mechanisms")
ax[2].legend(frameon=False, fontsize=8)
fig.savefig("examples/figures/focal_mechanism.png", dpi=200)
assert np.median(error[60]) < 15 < np.median(error[12])
