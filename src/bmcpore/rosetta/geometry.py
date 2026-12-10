"""Where the pore axis runs, how far a point lies from it, how wide the aperture is, and which of
the shell's two faces is the concave one.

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

# The two in-plane radial bands ``concave_face`` compares, as fractions of the FUNNEL radius it is
# given (never of the widest atom present: see that function). Fractions, deliberately not quantiles:
# atoms crowd toward large radius (area grows with r), so the 10th percentile of a shell's radii is
# still far out in the disc and a quantile-defined "near the axis" band would not be near the axis.
# At PduA's 16 A funnel these put the near-axis band inside 4 A, which is the pore mouth, and the rim
# band between 12 and 16 A, which is the funnel's own outer edge. A quarter and three quarters leave
# the middle half of the funnel out of both bands on purpose: the recession is a comparison between
# the two ends, and widening either band toward the middle blunts it.
_AXIS_BAND = 0.25
_RIM_BAND = 0.75
# How far out from the innermost in-funnel atom the near-axis band reaches when the fraction above
# would fall short of the pore itself, in angstroms. A real shell is HOLLOW on the axis: 3NGK's
# closest backbone atom is 4.51 A out, so 0.25 x 16.0 = 4.00 A selected nothing at all and the
# funnel mode could not attach on PduA (the author's measurement). 2.0 A is about one backbone
# shell, so the band holds the pore lining rather than one stray atom.
_AXIS_PAD = 2.0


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

    Non-finite input returns NaN from an explicit test rather than by letting the arithmetic produce
    it: dividing a non-finite axis by its non-finite norm, or subtracting two infinities, yields the
    right NaN but emits a numpy RuntimeWarning while doing it, and a library should not warn on a
    documented path. A zero axis is still refused first, non-finite point or not.
    """
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("axis has zero length")
    point = np.asarray(point, dtype=float)
    centroid = np.asarray(centroid, dtype=float)
    if not (np.isfinite(norm) and np.isfinite(axis).all() and np.isfinite(point).all()
            and np.isfinite(centroid).all()):
        return float("nan")
    unit = axis / norm
    offset = point - centroid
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


def _unit_axis(axis: np.ndarray) -> np.ndarray:
    """``axis`` as a unit vector; refuses a zero one, as ``distance_to_axis`` does.

    A non-finite axis has no direction, so it comes back as NaNs for the caller to decide about,
    tested for rather than divided (which gives the same NaNs with a numpy warning).
    """
    axis = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis)
    if norm == 0:
        raise ValueError("axis has zero length")
    if not (np.isfinite(norm) and np.isfinite(axis).all()):
        return np.full(3, float("nan"))
    return axis / norm


def concave_face(
    backbone_coords: np.ndarray,
    centroid: np.ndarray,
    axis: np.ndarray,
    funnel_radius: float,
) -> np.ndarray:
    """The unit vector along ``axis`` that points out of the shell's CONCAVE face.

    ``centroid`` and ``axis`` come from :func:`pore_axis`. ``funnel_radius`` is how far out the
    funnel reaches, in angstroms, from the regime's config.

    The criterion, measured and not assumed: the concave face is the axial direction in which the
    surface recedes further as the in-plane radius falls. For each direction along the axis the
    surface is the extreme coordinate along it, taken once in a band near the axis and once in a band
    at the rim; the recession is how far the surface has fallen back between the two, and the
    direction with the larger recession is the concave one.

    **The near-axis band cannot be empty on a shell with an open pore, and that is deliberate.** It
    is ``_AXIS_BAND`` of ``funnel_radius`` OR the innermost in-funnel atom plus ``_AXIS_PAD``,
    whichever is wider. A fraction alone does not work: a real hexamer is hollow on the axis, so the
    innermost atom sits at the pore radius and a band inside that radius selects nothing. On 3NGK the
    fraction gives 4.00 A against an innermost backbone atom at 4.51 A, and this function returned
    NaN for the primary regime - the funnel mode could not attach at all. Anchoring to the innermost
    atom is a guarantee rather than a calibration: that atom is always within its own radius plus a
    non-negative pad, so the band holds at least the pore lining whatever the pore's radius is. The
    fraction is kept as a floor so a shell that really is solid on the axis (and a constructed oracle
    that has atoms at r = 0) is measured over a band of real width rather than over one atom.

    Magnitudes, and which is which. On the 3NGK-proportioned bowl this module is tested against (16 A
    deep, 16 A rim, 5.8 A thick on the axis and 28 A at the rim) the shipped bands give a concave
    recession of **15.15 A against 3.34 A** on the convex side, a 4.5-fold margin. Those are this
    code's own output, on constructed coordinates. The hollow-core oracle - the same bowl with
    everything inside 4.51 A of the axis removed, which is the regime a real shell is in - gives
    **13.63 A against 1.44 A**.

    The real-structure figures in this docstring are the author's measurements with this code on
    assemblies that are NOT committed here, and are labelled where they appear. No number here is
    this function's output on a real structure inside a test. Two of them are worth having: the
    funnel radii each regime's config sets (16.0 on 3NGK, 20.0 on 5D6V, each the radius at which that
    structure's concave surface stops rising), and the faces and recessions below.

    **The bands are measured against ``funnel_radius``, not against the widest atom present, and
    atoms beyond ``funnel_radius`` are excluded altogether.** A hexamer's widest point is its lateral
    tiling corner, about twice the funnel rim (37.0 A against roughly 16 A on 3NGK, as the author
    measured), so a rim band placed at a fraction of the widest atom would measure the tiling edge
    and not the funnel at all. The funnel radius is the only thing that makes this a measurement of
    the funnel.

    **Pass BACKBONE atoms only.** The near-axis surface of a real shell is set by whatever reaches
    furthest in, and with sidechains included that is the pore lysine's NZ: on 3NGK, LYS37's NZ (the
    scanned residue) sets it, and on 5D6V the all-atom and backbone-only surfaces differ by 4.3 A
    (+9.78 against +5.46). A funnel geometry that moved with the residue being scanned would confound
    the comparison the ddG and docking stages exist to make, because the restraint region would be a
    different region for each variant. Note what this is and is not: on 3NGK it does not change the
    answer (K37G shifts the recession by about 5 A and the face comes back the same), so this
    prevents a confound rather than fixing a wrong result.

    **This reads the structure only.** It never reads the sign ``pore_axis`` returned, which is an
    arbitrary convention with no physical meaning (see :func:`pore_axis`), so flipping that sign
    cannot flip which face comes back concave. "The concave side" is a directional claim, and this
    is where the direction is established.

    Returns a vector of NaNs ("no data"), never a guessed direction, when the question has no answer
    from these coordinates: no atoms, a non-finite coordinate, nothing within ``funnel_radius``, the
    rim band empty (nothing at the funnel's edge to compare the pore with), the two bands overlapping
    because ``funnel_radius`` is too small to separate a pore lining from a rim, or the two recessions
    exactly tied, which is what a flat slab with no funnel on either face gives. The empty-band NaN
    is kept for the case where a band genuinely holds nothing; what changed is that the near-axis band
    is no longer placed where it is bound to be empty.

    **The two regimes answer differently, and that is the strongest argument for measuring this at
    all.** On 3NGK the concave face comes back +axis; on 5D6V it comes back -axis. Two homologous
    hexamers (80.2% identical), opposite answers, and the axis sign a shortcut would have read is an
    arbitrary convention in each of them, so no rule that read it could be right for both. The
    recessions behind those two answers, measured by the author on the real assemblies at a 0.45 x
    funnel_radius calibration band rather than the shipped band: 3NGK +13.43 concave against +4.68
    convex (2.9x), 5D6V +10.48 against +5.78. A one-sided reading of 5D6V's +face height profile had
    suggested the opposite answer for it; comparing both recessions is what settles it, which is what
    this function does and a profile does not.
    """
    if not funnel_radius > 0:
        raise ValueError(
            f"funnel_radius must be positive to place the bands; got {funnel_radius}"
        )
    coords = np.asarray(backbone_coords, dtype=float).reshape(-1, 3)
    unit = _unit_axis(axis)
    centroid = np.asarray(centroid, dtype=float)
    no_data = np.full(3, float("nan"))
    if len(coords) == 0 or not (np.isfinite(coords).all() and np.isfinite(unit).all()
                                and np.isfinite(centroid).all()):
        return no_data

    offset = coords - centroid
    along = offset @ unit
    radius = np.linalg.norm(offset - np.outer(along, unit), axis=1)
    # Everything beyond the funnel is another part of the shell and has no say in which face the
    # funnel is on; the rim band is the outer edge OF THE FUNNEL, so it is bounded both ways.
    inside = radius <= funnel_radius
    if not inside.any():
        return no_data
    # The pore is hollow, so the near-axis band is anchored to the innermost atom actually present and
    # is never placed inside the pore radius, where it would select nothing. See the docstring.
    axis_limit = max(_AXIS_BAND * funnel_radius, float(radius[inside].min()) + _AXIS_PAD)
    rim_limit = _RIM_BAND * funnel_radius
    if axis_limit >= rim_limit:
        # The pore lining reaches the rim band: there is no funnel between them to measure, which is a
        # funnel_radius too small for this structure rather than a face pointing either way.
        return no_data
    near_axis = inside & (radius <= axis_limit)
    at_rim = inside & (radius >= rim_limit)
    if not at_rim.any():
        return no_data

    # Along +axis the surface is the largest coordinate; along -axis it is the smallest, so that
    # direction's recession is written with the signs reversed rather than by negating the axis.
    recession_plus = float(along[at_rim].max() - along[near_axis].max())
    recession_minus = float(along[near_axis].min() - along[at_rim].min())
    scale = max(abs(recession_plus), abs(recession_minus))
    if abs(recession_plus - recession_minus) <= _TIE_MARGIN * scale:
        return no_data
    return unit if recession_plus > recession_minus else -unit


def in_funnel(
    point: np.ndarray,
    centroid: np.ndarray,
    axis: np.ndarray,
    face: np.ndarray,
    max_radius: float,
) -> bool:
    """True when ``point`` lies on the ``face`` side of the ring and within ``max_radius`` of the axis.

    ``face`` is :func:`concave_face`'s answer for the funnel, so "on the face side" means strictly
    past the ring's mid-plane in that direction: a point exactly on the mid-plane is not in the
    funnel, because which side it would descend is not decided.

    ``face`` must lie along ``axis`` (either sign); anything else is a caller error, not a point
    outside the funnel, because the funnel's mouth is defined with respect to the pore axis.

    A non-finite point, centroid or face returns False. This is not a measurement that can be NaN:
    the question is whether a point is inside a region, and a point with no coordinates is not known
    to be inside one.
    """
    if not max_radius > 0:
        raise ValueError(f"max_radius must be positive to bound a funnel; got {max_radius}")
    unit = _unit_axis(axis)
    face_unit = _unit_axis(face)
    if not np.isfinite(face_unit).all():
        return False
    if not np.isfinite(unit).all():
        raise ValueError("axis is not finite, so the funnel has no mouth to be inside of")
    if abs(float(face_unit @ unit)) < 1 - 1e-6:
        raise ValueError("face must lie along axis; the funnel mouth is defined about the pore axis")
    point = np.asarray(point, dtype=float)
    centroid = np.asarray(centroid, dtype=float)
    if not (np.isfinite(point).all() and np.isfinite(centroid).all()):
        return False
    if float((point - centroid) @ face_unit) <= 0:
        return False
    return distance_to_axis(point, centroid, unit) < max_radius
