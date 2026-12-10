"""Where the pore axis runs, how far a point lies from it, and how wide the aperture is.

Pure: numpy only, nothing here imports PyRosetta, so it is tested on constructed geometry.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

# The ring is degenerate when its minor in-plane variance is below this fraction of its major one
# (width under ~10% of length): the centroids are then nearly collinear and the plane normal is set by
# noise. A hexamer ring has a ratio near 1; an elongated but real one stays well above 0.01.
_DEGENERATE_RATIO = 1e-2
# Largest distance of any chain centroid from the fitted plane, as a fraction of the ring's rms in-plane
# radius. The project's assemblies are generated from one chain by crystallographic symmetry, so their
# centroids are exact C6 images and the ratio is 0.0; minimisation drift is sub-angstrom. At the real
# ~22 A radius 0.1 allows ~2.2 A of deviation, costs nothing on any input expected here, and refuses a
# tilt large enough to corrupt every distance measured from the axis.
_MAX_OFF_PLANE_FRACTION = 0.1
# Components within this relative margin of the largest count as tied, and the first index wins.
_TIE_MARGIN = 1e-9


def pore_axis(ca_coords: np.ndarray, chains: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(centroid, axis)``: the ring's centre and the unit vector along the pore.

    ``ca_coords`` is ``(N, 3)`` and ``chains`` names the chain of each row. Rows are averaged per
    chain first, so a chain with more resolved atoms does not pull the centroid toward itself; the
    centroid is the mean of the chain centroids.

    Which eigenvector: the chain centroids of a symmetric hexamer lie in a plane perpendicular to the
    six-fold axis, so they have two large in-plane spreads and one near-zero spread along the axis.
    The axis is the eigenvector of the SMALLEST eigenvalue of their covariance, not the largest
    ("principal axis" in the usual greatest-variance sense is an in-plane direction and is wrong here).

    Sign: an eigenvector is only defined up to sign, so the axis is flipped until its component of
    LARGEST magnitude is positive (ties, within 1e-9 relative, go to the lowest index of x, y, z). The
    largest component is the one noise perturbs least, so the sign is stable under coordinate noise, not
    only under row reordering; reading the first component above a tolerance is not (a z-normal axis has
    an x component that noise decides). The rule reads only the axis, so it is the same for a ring
    centred on the origin.

    Where it is NOT stable: when the two largest-magnitude components are equal and OPPOSITE in sign,
    to within roughly the coordinate noise (for example an axis along (1, -1, 0); the band is about
    0.5-1% of the leading components at 0.01-0.05 A noise), the sign can differ between noisy
    measurements of the same structure. Same-sign ties, such as (1, 1, 0), are stable. This is
    irreducible for any sign convention: an undirected axis is a point on projective space, which admits
    no continuous choice of sign, so every rule has some set of axes where a tiny perturbation flips it.
    This rule puts that set where real axes rarely lie, instead of at x ~ 0 as a first-component rule does.

    THE SIGN IS A CONVENTION WITH NO PHYSICAL MEANING. No consumer may read direction from it. Entry
    versus exit (1,2-propanediol in, propanoate out) must be established from the structure, for example
    which face of the shell is cytosolic, never from the sign of this axis. Every current consumer
    (distance_to_axis, pore_diameter) is sign-invariant.

    Raises ValueError, rather than returning NaN or a guessed axis, for non-finite coordinates, fewer than
    three distinct chains, collinear or coincident centroids, or centroids that are not planar (a chain
    more than 10% of the ring's rms radius off the fitted plane): a wrong axis would silently corrupt
    every distance measured from it, so no axis is better than an arbitrary one.
    """
    coords = np.asarray(ca_coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"ca_coords must have shape (N, 3), got {coords.shape}")
    if not np.isfinite(coords).all():
        raise ValueError("ca_coords contains non-finite values; the pore axis is undefined")
    if len(chains) != len(coords):
        raise ValueError(f"{len(chains)} chain labels for {len(coords)} coordinate rows")
    labels = sorted(set(chains))
    if len(labels) < 3:
        raise ValueError(f"need at least 3 distinct chains to define an axis, got {len(labels)}")
    chain_arr = np.asarray(list(chains))
    centroids = np.array([coords[chain_arr == c].mean(axis=0) for c in labels])
    centroid = centroids.mean(axis=0)
    centered = centroids - centroid
    # eigh returns eigenvalues in ascending order, so column 0 is the smallest-spread direction.
    values, vectors = np.linalg.eigh(centered.T @ centered)
    if values[2] <= 0 or values[1] < _DEGENERATE_RATIO * values[2]:
        raise ValueError("chain centroids are collinear or coincident; the pore axis is undefined")
    axis = vectors[:, 0]
    rms_radius = math.sqrt((values[1] + values[2]) / len(centroids))
    if np.abs(centered @ axis).max() > _MAX_OFF_PLANE_FRACTION * rms_radius:
        raise ValueError("chain centroids are not planar; the pore axis would be unreliable")
    magnitudes = np.abs(axis)
    leading = int(np.argmax(magnitudes >= magnitudes.max() * (1 - _TIE_MARGIN)))
    if axis[leading] < 0:
        axis = -axis
    return centroid, axis


def distance_to_axis(point: np.ndarray, centroid: np.ndarray, axis: np.ndarray) -> float:
    """Perpendicular distance from ``point`` to the line through ``centroid`` along ``axis``.

    Displacement along the axis does not count. 0.0 is a real measurement (the point is on the axis);
    non-finite input gives NaN, never 0.0. ``axis`` need not be unit length but must not be zero.
    """
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("axis has zero length")
    unit = axis / norm
    offset = np.asarray(point, dtype=float) - np.asarray(centroid, dtype=float)
    return float(np.linalg.norm(offset - np.dot(offset, unit) * unit))


def pore_diameter(lining_coords: np.ndarray, centroid: np.ndarray, axis: np.ndarray) -> float:
    """Twice the smallest distance from the axis of any lining atom: the pore's constriction.

    The minimum, not the mean or maximum, by decision: what limits passage is the narrowest point, and
    a mean would report a passable pore that one residue in fact blocks. ``lining_coords`` is any
    number of ``(N, 3)`` points (about thirty for five residues in six chains), not one per chain.

    This is a centre-to-centre aperture: atoms are points, with no van der Waals radius subtracted, so
    it compares variants with each other but is wider than the space a metabolite actually has.

    An empty ``lining_coords`` returns NaN (no data); 0.0 would claim a pore closed to the axis, which
    is a real measurement a lining atom sitting on the axis can produce. Any non-finite coordinate also
    gives NaN, never a diameter computed from the remaining atoms.
    """
    lining = np.asarray(lining_coords, dtype=float).reshape(-1, 3)
    if len(lining) == 0:
        return float("nan")
    # A non-finite atom makes the whole diameter NaN rather than being skipped: the diameter is a minimum
    # over parts of one structure, so the missing atom may be the constriction, and dropping it would
    # overstate the aperture. (Python's min() would also drop a NaN depending on its position.)
    if not np.isfinite(lining).all():
        return float("nan")
    return 2.0 * min(distance_to_axis(p, centroid, axis) for p in lining)
