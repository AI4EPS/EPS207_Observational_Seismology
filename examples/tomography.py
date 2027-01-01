"""Plant a checkerboard, and then nothing at all, and see what the ray paths recover of each."""
import matplotlib.pyplot as plt
import torch

from eps207.tomography import invert, travel_time

torch.manual_seed(0)
SPACING, V0, SIGMA = 2.0, 3.0, 0.05      # km, km/s, s
SMOOTHING = 300.0      # the residual is then near the data error: 100 fits the noise (42 ms), 1000 misses the data (60 ms)
SHAPE = (31, 46)      # nodes north and east: 60 km by 90 km
n_source, n_station = 60, 25

y, x = torch.meshgrid(*[SPACING * torch.arange(n) for n in SHAPE], indexing="ij")
checkerboard = V0 * (1 + 0.1 * torch.sign(torch.sin(torch.pi * x / 15) * torch.sin(torch.pi * y / 15)))
extent = torch.tensor([90.0, 60.0])
source = torch.rand(n_source, 2) * extent
station = torch.rand(n_station, 2) * extent * torch.tensor([0.7, 1.0])      # no station in the eastern 27 km
source_ray, station_ray = source.repeat_interleave(n_station, 0), station.repeat(n_source, 1)


def observe_and_invert(velocity_true):
    """Velocity map recovered from noisy travel times through velocity_true, and the residuals."""
    t_obs = travel_time(1 / velocity_true, source_ray, station_ray, SPACING) + SIGMA * torch.randn(len(source_ray))
    velocity = invert(t_obs, source_ray, station_ray, SHAPE, SPACING, V0, SIGMA, SMOOTHING)
    return velocity, t_obs - travel_time(1 / velocity, source_ray, station_ray, SPACING)


velocity, residual = observe_and_invert(checkerboard)
null, _ = observe_and_invert(torch.full(SHAPE, V0))      # whatever appears here is an artefact of the noise
covered = (x > 10) & (x < 55) & (y > 10) & (y < 50)      # where rays cross in many directions
correlation = torch.corrcoef(torch.stack([velocity[covered], checkerboard[covered]]))[0, 1]
print(f"residual {1e3 * residual.std():.0f} ms (data error {1e3 * SIGMA:.0f} ms); correlation with the truth {correlation:.2f}")

print(f"null test: {100 * (null / V0 - 1).std():.1f}% of false structure, against the planted 10%")

fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.2), sharex=True, sharey=True, layout="constrained")
for s, r in zip(source_ray[::5], station_ray[::5]):
    ax[1].plot(*torch.stack([s, r]).T, c="0.7", lw=0.2)
ax[1].plot(*source.T, ".", c="C3", ms=3)
ax[1].plot(*station.T, "^", c="k", ms=3)
for a, v, title in [(ax[0], checkerboard, "Planted"), (ax[1], None, "Rays (1 in 5)"), (ax[2], velocity, "Recovered"),
                    (ax[3], null, "Null test")]:
    if v is not None:
        image = a.pcolormesh(x, y, 100 * (v / V0 - 1), cmap="RdBu", vmin=-10, vmax=10)
    a.set(title=title, xlabel="east (km)", aspect="equal", xlim=(0, 90), ylim=(0, 60))
ax[0].set_ylabel("north (km)")
fig.colorbar(image, ax=ax, label="velocity change (%)", shrink=0.8)
fig.savefig("examples/figures/tomography.png", dpi=200)
assert residual.std() < 1.5 * SIGMA and correlation > 0.7 and (null / V0 - 1).std() < 0.03
