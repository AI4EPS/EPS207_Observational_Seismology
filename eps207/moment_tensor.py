"""Moment tensor from waveforms by least squares, after TDMT (Dreger, 2003).

Axes are x north, y east, z down. The six unknowns are in TDMT's output order: Mxx, Mxy, Mxz, Myy, Myz, Mzz.
"""
import numpy as np

from .magnitude import least_squares


def tensor_green(fundamental, azimuth):
    """Green's functions (N, 3, 6, T) of the six unknowns at N stations, on the transverse, radial and vertical (up).

    fundamental maps ten names to waveforms (N, T), computed once for a layered Earth; azimuth (degrees) points from the
    source to each station. A name is the component of motion, then the source: SS strike-slip, DS dip-slip, DD 45-degree
    dip-slip, EX explosion. The signs are those TDMT uses after it reads a file: multiply ZSS, ZDS, ZDD, REX and ZEX of a
    TDMT file by -1 first. They are opposite to Aki's tensor, hence the minus in the last line.
    """
    a = np.radians(azimuth)[:, None]
    sin, cos, sin2, cos2 = np.sin(a), np.cos(a), np.sin(2 * a), np.cos(2 * a)
    SS, DS = fundamental["TSS"], fundamental["TDS"]
    green = [[sin2 * SS / 2, -cos2 * SS, -sin * DS, -sin2 * SS / 2, cos * DS, np.zeros_like(SS)]]
    for c in "RZ":
        SS, DS, DD, EX = (fundamental[c + source] for source in ("SS", "DS", "DD", "EX"))
        green.append([DD / 6 - cos2 * SS / 2 + EX / 3, -sin2 * SS, cos * DS,
                      DD / 6 + cos2 * SS / 2 + EX / 3, sin * DS, EX / 3 - DD / 3])
    return -np.moveaxis(np.array(green), 2, 0)


def invert(waveform, green):
    """Fit the waveforms (N, 3, T) with Green's functions (N, 3, 6, T), both filtered and cut the same way.

    Every sample has the same weight. Returns m (6,), in units of the moment the Green's functions were computed for, and
    the variance reduction (%): 100 is a perfect fit, 0 no fit.
    """
    d = waveform.ravel()
    G = green.transpose(0, 1, 3, 2).reshape(-1, 6)      # one row for each sample
    m, _ = least_squares(G, d)
    r = d - G @ m
    return m, 100 * (1 - r @ r / (d @ d))
