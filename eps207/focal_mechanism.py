"""Focal mechanism from P first motions by grid search, after HASH (Hardebeck & Shearer, 2002).

Axes are x north, y east, z down. Angles are in degrees: azimuth clockwise from north, takeoff from the upward
vertical as in SKHASH (0 up, 180 down).
"""
import numpy as np


def ray_direction(azimuth, takeoff):
    """Unit vectors (N, 3) along the rays as they leave the source."""
    azimuth, takeoff = np.radians(azimuth), np.radians(takeoff)
    return np.stack([np.sin(takeoff) * np.cos(azimuth), np.sin(takeoff) * np.sin(azimuth), -np.cos(takeoff)], axis=-1)


def normal_and_slip(strike, dip, rake):
    """Fault normal and slip vector, each (..., 3) (Aki & Richards, 2002, eqs. 4.88 and 4.89)."""
    strike, dip, rake = np.radians(strike), np.radians(dip), np.radians(rake)
    normal = np.stack([-np.sin(dip) * np.sin(strike), np.sin(dip) * np.cos(strike), -np.cos(dip)], axis=-1)
    slip = np.stack([np.cos(rake) * np.cos(strike) + np.cos(dip) * np.sin(rake) * np.sin(strike),
                     np.cos(rake) * np.sin(strike) - np.cos(dip) * np.sin(rake) * np.cos(strike),
                     -np.sin(rake) * np.sin(dip)], axis=-1)
    return normal, slip


def p_radiation(ray, normal, slip):
    """P amplitude 2 (ray . n)(ray . s) in [-1, 1], (N, M) for N rays and M mechanisms: positive is up."""
    return 2 * (ray @ normal.T) * (ray @ slip.T)


def mechanism_grid(step):
    """Strike, dip, rake (M, 3), even over all orientations: that takes even steps in cos(dip), not in dip."""
    strike, cos_dip, rake = np.meshgrid(np.arange(0, 360, step), np.arange(0, 1, np.radians(step)),
                                        np.arange(-180, 180, step), indexing="ij")
    return np.column_stack([strike.ravel(), np.degrees(np.arccos(cos_dip)).ravel(), rake.ravel()])


def moment_tensor(normal, slip):
    """Unit double couples n s' + s n', (M, 3, 3). Both nodal planes give the same tensor."""
    M = normal[:, :, None] * slip[:, None, :]
    return M + M.transpose(0, 2, 1)


def grid_search(azimuth, takeoff, polarity, step=5.0, bad_fraction=0.1):
    """Find the mechanisms that explain the polarities: up > 0, down < 0, |polarity| the confidence in [0, 1].

    Returns the preferred (strike, dip, rake) and the acceptable set (M, 3). A mechanism is acceptable if it misses at
    most bad_fraction of the polarities, or as few as any mechanism does. The preferred one is nearest the set's mean.
    """
    azimuth, takeoff, polarity = map(np.asarray, (azimuth, takeoff, polarity))
    mechanism = mechanism_grid(step)
    normal, slip = normal_and_slip(*mechanism.T)
    A = p_radiation(ray_direction(azimuth, takeoff), normal, slip)      # (N, M)
    missed = np.abs(polarity) @ (np.sign(A) != np.sign(polarity)[:, None])      # (M,)
    acceptable = missed <= max(missed.min(), bad_fraction * np.abs(polarity).sum())
    M = moment_tensor(normal[acceptable], slip[acceptable])
    nearest = np.einsum("mij,ij->m", M, M.mean(axis=0)).argmax()
    return mechanism[acceptable][nearest], mechanism[acceptable]


def kagan_angle(mechanism1, mechanism2):
    """Smallest rotation (degrees) that turns one double couple into the other (Kagan, 1991)."""
    axes = []
    for mechanism in (mechanism1, mechanism2):
        normal, slip = normal_and_slip(*mechanism)
        axes.append(np.stack([normal + slip, normal - slip, np.sqrt(2) * np.cross(normal, slip)]) / np.sqrt(2))      # T, P, B
    cosines = np.sum(axes[0] * axes[1], axis=1)      # each axis has no sign, so four rotations are equivalent
    signs = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    return np.degrees(np.arccos(np.clip(((signs @ cosines).max() - 1) / 2, -1, 1)))
