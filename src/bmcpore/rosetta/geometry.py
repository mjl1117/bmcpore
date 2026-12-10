"""Where the pore axis runs, how far a point lies from it, and how wide the aperture is.

Pure: numpy only, nothing here imports PyRosetta, so it is tested on constructed geometry.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# A component of the axis smaller than this is treated as zero when fixing the sign, so floating-point
# noise (an exact z axis comes back as [1e-17, -3e-17, 1]) cannot decide which way the axis points.
_SIGN_TOLERANCE = 1e-6
# The ring is degenerate when its second-largest spread is below this fraction of its largest: the
# centroids are then collinear (or coincident) and no unique plane normal exists.
_DEGENERATE_RATIO = 1e-6


def pore_axis(ca_coords: np.ndarray, chains: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(centroid, axis)``: the ring's centre and the unit vector along the pore.

    ``ca_coords`` is ``(N, 3)`` and ``chains`` names the chain of each row. Rows are averaged per
    chain first, so a chain with more resolved atoms does not pull the centroid toward itself; the
    centroid is the mean of the chain centroids.

    Which eigenvector: the chain centroids of a symmetric hexamer lie in a plane perpendicular to the
    six-fold axis, so they have two large in-plane spreads and one near-zero spread along the axis.
    The axis is the eigenvector of the SMALLEST eigenvalue of their covariance, not the largest
    ("principal axis" in the usual greatest-variance sense is an in-plane direction and is wrong here).

    Sign: an eigenvector is only defined up to sign, so the axis is flipped until its first component
    larger than 1e-6 in x, y, z order is positive. The rule reads only the axis, not the centroid, so it
    is the same for a ring centred on the origin (where "points away from the centroid" is undefined) and
    does not depend on row order. Near a coordinate plane the choice can jump, which is inherent to any
    fixed-frame rule; it is deterministic, which is what repeated calls need.

    Raises ValueError, rather than returning NaN or a guessed axis, for fewer than three distinct chains,
    collinear centroids, or coincident centroids: a wrong axis would silently corrupt every distance
    measured from it, so no axis is better than an arbitrary one.
    """
    coords = np.asarray(ca_coords, dtype=float)
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError(f"ca_coords must have shape (N, 3), got {coords.shape}")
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
    for component in axis:
        if abs(component) > _SIGN_TOLERANCE:
            if component < 0:
                axis = -axis
            break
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
    is a real measurement a lining atom sitting on the axis can produce.
    """
    lining = np.asarray(lining_coords, dtype=float).reshape(-1, 3)
    if len(lining) == 0:
        return float("nan")
    return 2.0 * min(distance_to_axis(p, centroid, axis) for p in lining)
