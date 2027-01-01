"""Straight-ray travel-time tomography by automatic differentiation, in PyTorch."""
import torch
import torch.nn.functional as F


def travel_time(slowness, source, receiver, spacing, n_sample=100):
    """Integral of slowness along straight rays, (N,).

    slowness (ny, nx) in s/km at the nodes of a grid that starts at (0, 0); source and receiver (N, 2) as (x, y) in km.
    All are float32, as PyTorch makes them.
    """
    u = (torch.arange(n_sample) + 0.5) / n_sample
    ray = source[:, None] + u[:, None] * (receiver - source)[:, None]      # (N, n_sample, 2)
    size = spacing * (torch.tensor(slowness.shape[::-1]) - 1)
    ends = torch.cat([source, receiver])
    assert (ends >= 0).all() and (ends <= size).all(), "every source and receiver must be inside the grid"
    on_ray = F.grid_sample(slowness[None, None], (2 * ray / size - 1)[None], align_corners=True)      # bilinear
    return on_ray[0, 0].mean(dim=1) * torch.linalg.norm(receiver - source, dim=1)


def roughness(model):
    """Mean squared difference between neighbouring nodes."""
    return model.diff(dim=0).square().mean() + model.diff(dim=1).square().mean()


def invert(t_obs, source, receiver, shape, spacing, velocity_start, sigma, smoothing, n_iter=200):
    """Velocity map (ny, nx) that fits the travel times to their error sigma (s) and stays smooth.

    The unknown is m = ln(slowness / starting slowness), so that the slowness stays positive.
    """
    m = torch.zeros(shape, requires_grad=True)
    optimizer = torch.optim.LBFGS([m], max_iter=n_iter, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        r = t_obs - travel_time(torch.exp(m) / velocity_start, source, receiver, spacing)
        loss = (r / sigma).square().mean() + smoothing * roughness(m)
        loss.backward()
        return loss

    optimizer.step(closure)
    return velocity_start * torch.exp(-m.detach())
