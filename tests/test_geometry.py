"""Pore geometry, tested on constructed shapes whose answers are known analytically (the oracle is the
construction, never a second implementation of the eigendecomposition). Pure numpy: no PyRosetta."""
import math
import warnings

import numpy as np
import pytest

from bmcpore.rosetta.geometry import (
    concave_face,
    distance_to_axis,
    in_funnel,
    pore_axis,
    pore_diameter,
)

Z = np.array([0.0, 0.0, 1.0])
CHAINS = list("ABCDEF")


def hexagon_in_xy_plane(radius, z=0.0):
    angles = np.arange(6) * math.pi / 3
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles), np.full(6, z)])


def tilted(coords, rotation_about_y_degrees):
    t = math.radians(rotation_about_y_degrees)
    rot = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    return coords @ rot.T


def test_the_axis_of_a_synthetic_hexamer_is_the_symmetry_axis():
    centroid, axis = pore_axis(hexagon_in_xy_plane(10.0), CHAINS)
    assert np.allclose(np.abs(axis), [0, 0, 1], atol=1e-6)
    assert np.allclose(centroid[:2], [0, 0], atol=1e-6)


def test_the_axis_is_the_normal_not_an_in_plane_direction():
    # ORACLE: a hexagon tilted 30 degrees about y has its normal at [sin30, 0, cos30]. The greatest-variance
    # direction lies in the plane, perpendicular to this.
    _, axis = pore_axis(tilted(hexagon_in_xy_plane(10.0), 30), CHAINS)
    assert np.allclose(axis, [0.5, 0.0, math.sqrt(3) / 2], atol=1e-9)


def test_the_axis_is_a_unit_vector():
    _, axis = pore_axis(tilted(hexagon_in_xy_plane(7.0), 40), CHAINS)
    assert np.linalg.norm(axis) == pytest.approx(1.0)


def ring_with_normal(normal, radius=10.0, noise=0.0, seed=0):
    # ORACLE: build the hexagon from the stated normal, so the true axis is known by construction.
    n = np.asarray(normal, float) / np.linalg.norm(normal)
    u = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    angles = np.arange(6) * math.pi / 3
    ring = radius * (np.outer(np.cos(angles), u) + np.outer(np.sin(angles), v))
    return ring + np.random.default_rng(seed).normal(0, noise, ring.shape)


def test_the_axis_sign_makes_the_largest_component_positive():
    # ORACLE: the stated rule. Normals led by z, by x, by y, and a negative-led one: each must come back
    # with its largest-magnitude component positive.
    for normal, expected in [
        ((0, 0, -1), (0, 0, 1)),
        ((-0.5, 0, math.sqrt(3) / 2), (-0.5, 0, math.sqrt(3) / 2)),
        ((0.9, 0.1, 0.1), (0.9, 0.1, 0.1)),
        ((-0.1, -0.9, 0.2), (0.1, 0.9, -0.2)),   # y-led, written with its sign wrong
        ((0.2, 0.9, 0.1), (0.2, 0.9, 0.1)),
    ]:
        want = np.array(expected) / np.linalg.norm(expected)
        _, axis = pore_axis(ring_with_normal(normal), CHAINS)
        assert np.allclose(axis, want, atol=1e-9), normal


def test_the_axis_sign_is_stable_under_coordinate_noise():
    # Row permutation only reorders identical input; noise is what a real structure does. 0.05 A noise on a
    # radius-10 ring, 400 trials per axis, including near-diagonal axes with two comparable components.
    for normal in [(0, 0, 1), (0.6, 0, 0.8), (0.1, 0.7, 0.72), (0.5, 0.5, 0.71), (0, 1, 0)]:
        n = np.array(normal, float) / np.linalg.norm(normal)
        lead = int(np.argmax(np.abs(n)))
        signs = {
            float(np.sign(pore_axis(ring_with_normal(normal, noise=0.05, seed=i), CHAINS)[1][lead]))
            for i in range(400)
        }
        assert signs == {1.0}, normal


def test_noise_in_a_zero_component_cannot_flip_the_axis():
    # A z-normal hexagon returns x and y components of about 1e-17 with arbitrary sign. If the sign rule
    # read them, some rotations of the ring would come back as -z.
    rng = np.random.default_rng(3)
    for _ in range(300):
        phase = rng.uniform(0, 2 * math.pi)
        angles = np.arange(6) * math.pi / 3 + phase
        r = rng.uniform(3, 12)
        ring = np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(6, rng.uniform(-5, 5))])
        ring[:, :2] += rng.uniform(-50, 50, 2)
        _, axis = pore_axis(ring, CHAINS)
        assert axis[2] == pytest.approx(1.0)


def test_the_axis_does_not_depend_on_row_order():
    coords = tilted(hexagon_in_xy_plane(10.0), 25)
    rng = np.random.default_rng(0)
    c0, a0 = pore_axis(coords, CHAINS)
    for _ in range(20):
        order = rng.permutation(6)
        c, a = pore_axis(coords[order], [CHAINS[i] for i in order])
        assert np.allclose(a, a0, atol=1e-12)
        assert np.allclose(c, c0, atol=1e-12)


def test_the_axis_is_the_same_for_a_ring_at_the_origin_and_one_translated():
    # A rule based on "away from the centroid" is undefined at the origin; this one must agree.
    ring = tilted(hexagon_in_xy_plane(10.0), 25)
    _, at_origin = pore_axis(ring, CHAINS)
    c, moved = pore_axis(ring + np.array([100.0, -40.0, 7.0]), CHAINS)
    assert np.allclose(moved, at_origin, atol=1e-9)
    assert np.allclose(c, [100.0, -40.0, 7.0], atol=1e-9)


def test_the_centroid_averages_chains_not_atoms():
    # Chain A has ten atoms symmetric about its own centre, the others one each. A per-atom mean would
    # sit near A; the mean of chain centroids stays at the ring centre.
    ring = hexagon_in_xy_plane(10.0)
    heavy_a = [ring[0] + [0, 0, d] for d in np.linspace(-1, 1, 10)]
    coords = np.vstack([heavy_a, ring[1:]])
    chains = ["A"] * 10 + CHAINS[1:]
    centroid, axis = pore_axis(coords, chains)
    assert np.allclose(centroid, [0, 0, 0], atol=1e-9)
    assert np.allclose(np.abs(axis), [0, 0, 1], atol=1e-6)


def test_an_axis_needs_at_least_three_distinct_chains():
    ring = hexagon_in_xy_plane(10.0)
    with pytest.raises(ValueError, match="at least 3"):
        pore_axis(ring[:2], ["A", "B"])
    # Six rows but only two chains: rows are not chains.
    with pytest.raises(ValueError, match="at least 3"):
        pore_axis(ring, list("AABBAB"))


def test_collinear_and_coincident_centroids_have_no_axis():
    line = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]])
    with pytest.raises(ValueError, match="collinear"):
        pore_axis(line, list("ABCD"))
    with pytest.raises(ValueError, match="collinear"):
        pore_axis(np.ones((4, 3)), list("ABCD"))


def test_mismatched_labels_and_bad_shapes_are_refused():
    with pytest.raises(ValueError, match="chain labels"):
        pore_axis(hexagon_in_xy_plane(10.0), list("ABC"))
    with pytest.raises(ValueError, match="shape"):
        pore_axis(np.zeros((6, 2)), CHAINS)


def test_distance_to_axis_ignores_displacement_along_the_axis():
    centroid = np.zeros(3)
    assert distance_to_axis(np.array([3.0, 4.0, 0.0]), centroid, Z) == pytest.approx(5.0)
    assert distance_to_axis(np.array([3.0, 4.0, 99.0]), centroid, Z) == pytest.approx(5.0)


def test_distance_to_axis_uses_the_centroid_and_a_tilted_axis():
    # ORACLE: a point one unit off a line through (1,1,1) along x is at distance 1 however far along x.
    x = np.array([1.0, 0.0, 0.0])
    assert distance_to_axis(np.array([50.0, 2.0, 1.0]), np.ones(3), x) == pytest.approx(1.0)


def test_distance_to_axis_does_not_require_a_unit_axis():
    assert distance_to_axis(np.array([3.0, 4.0, 9.0]), np.zeros(3), 7.0 * Z) == pytest.approx(5.0)


def test_a_point_on_the_axis_is_zero_not_nan():
    d = distance_to_axis(np.array([0.0, 0.0, 12.0]), np.zeros(3), Z)
    assert d == 0.0 and not math.isnan(d)


def test_distance_of_a_nonfinite_point_is_nan_not_zero():
    assert math.isnan(distance_to_axis(np.array([np.nan, 0.0, 0.0]), np.zeros(3), Z))


def test_a_zero_axis_is_refused():
    with pytest.raises(ValueError, match="zero length"):
        distance_to_axis(np.ones(3), np.zeros(3), np.zeros(3))


def test_pore_diameter_of_a_known_ring_is_twice_its_radius():
    assert pore_diameter(hexagon_in_xy_plane(3.0), np.zeros(3), Z) == pytest.approx(6.0)


def test_pore_diameter_is_the_constriction_not_the_mean_or_the_maximum():
    # ORACLE: lining atoms at radii 2, 4, 5, 9 from the axis. Twice the minimum is 4.0; the mean
    # (radius 5 -> 10.0) and the maximum (18.0) are different numbers, so only the minimum passes.
    lining = np.array([[2.0, 0, 1], [0, 4.0, -3], [-5.0, 0, 8], [0, -9.0, 0]])
    assert pore_diameter(lining, np.zeros(3), Z) == pytest.approx(4.0)


def test_pore_diameter_accepts_any_number_of_lining_atoms():
    # About thirty atoms, five per chain at varying heights, none nearer than radius 3.5.
    rng = np.random.default_rng(1)
    radii = rng.uniform(3.5, 8.0, 30)
    radii[17] = 3.5
    angles = rng.uniform(0, 2 * math.pi, 30)
    lining = np.column_stack([radii * np.cos(angles), radii * np.sin(angles), rng.uniform(-5, 5, 30)])
    assert pore_diameter(lining, np.zeros(3), Z) == pytest.approx(7.0)
    assert pore_diameter(lining[:1], np.zeros(3), Z) == pytest.approx(2 * radii[0])


def test_pore_diameter_follows_the_given_axis_and_centroid():
    ring = hexagon_in_xy_plane(3.0)
    centroid, axis = pore_axis(tilted(ring, 30) + 50.0, CHAINS)
    assert pore_diameter(tilted(ring, 30) + 50.0, centroid, axis) == pytest.approx(6.0)


def test_pore_diameter_of_no_lining_is_nan_not_zero():
    assert math.isnan(pore_diameter(np.empty((0, 3)), np.zeros(3), Z))


def test_a_lining_atom_on_the_axis_closes_the_pore_to_a_real_zero():
    lining = np.array([[0.0, 0.0, 2.0], [4.0, 0.0, 0.0]])
    d = pore_diameter(lining, np.zeros(3), Z)
    assert d == 0.0 and not math.isnan(d)


def test_a_nonfinite_lining_atom_makes_the_diameter_nan_in_any_position():
    # Filtering would overstate the aperture: the missing atom may be the constriction.
    for lining in ([[np.nan, 0, 0], [3, 0, 0]], [[3, 0, 0], [np.nan, 0, 0]], [[3, 0, 0], [np.inf, 0, 0]]):
        assert math.isnan(pore_diameter(np.array(lining, float), np.zeros(3), Z))


def test_nonfinite_ca_coordinates_are_refused_with_value_error():
    ring = hexagon_in_xy_plane(10.0)
    ring[2, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        pore_axis(ring, CHAINS)


def test_a_chain_far_out_of_plane_is_refused_not_averaged_into_a_tilted_axis():
    ring = hexagon_in_xy_plane(10.0)
    ring[0, 2] = 30.0
    with pytest.raises(ValueError, match="not planar"):
        pore_axis(ring, CHAINS)


def test_a_slightly_disordered_hexamer_is_accepted_and_a_larger_deviation_refused():
    # Alternating +-0.95 A on a radius-10 ring is 9.5% (under the 10% limit): accepted, and the axis stays on
    # z because the deviations are symmetric. +-1.05 A is 10.5%: refused. These bracket the limit from both
    # sides, so loosening or tightening it fails one of them.
    ring = hexagon_in_xy_plane(10.0)
    ring[:, 2] = [0.95, -0.95] * 3
    _, axis = pore_axis(ring, CHAINS)
    assert np.allclose(axis, Z, atol=1e-9)
    ring[:, 2] = [1.05, -1.05] * 3
    with pytest.raises(ValueError, match="not planar"):
        pore_axis(ring, CHAINS)


def test_an_elongated_but_real_ring_is_accepted_and_a_near_line_is_refused():
    # Boundary of the collinearity check: width 30% of length is a real (squashed) ring, 5% is a line.
    def ellipse(width):
        a = np.arange(6) * math.pi / 3
        return np.column_stack([10 * np.cos(a), 10 * width * np.sin(a), np.zeros(6)])
    _, axis = pore_axis(ellipse(0.3), CHAINS)
    assert np.allclose(np.abs(axis), Z, atol=1e-9)
    with pytest.raises(ValueError, match="collinear"):
        pore_axis(ellipse(0.05), CHAINS)


def test_components_that_differ_by_one_percent_are_not_treated_as_tied():
    # ORACLE: normal (-0.705, 0.71, 0.1): y is the largest, so y must be positive and x stays negative. A tie
    # margin wide enough to swallow a 0.7% difference would pick x and flip the whole axis.
    _, axis = pore_axis(ring_with_normal((-0.705, 0.71, 0.1)), CHAINS)
    want = np.array([-0.705, 0.71, 0.1]) / np.linalg.norm([-0.705, 0.71, 0.1])
    assert np.allclose(axis, want, atol=1e-9)


def test_an_exact_tie_goes_to_the_lowest_index_whichever_way_the_eigenvector_points():
    # ORACLE: normal (1,1,0) (and its negation) ties x and y; the rule makes x, the lower index, positive.
    for normal in [(1, 1, 0), (-1, -1, 0), (1, -1, 0)]:
        _, axis = pore_axis(ring_with_normal(normal), CHAINS)
        assert axis[0] > 0, normal


def test_an_opposite_sign_tie_keeps_the_right_line_and_may_flip_the_sign():
    # DOCUMENTED instability: with the two largest components equal and opposite, noise decides the sign.
    # What must hold regardless is that the LINE is right and that sign-invariant measures do not care.
    normal = np.array([1.0, -1.0, 0.0]) / math.sqrt(2)
    point = np.array([3.0, 1.0, 2.0])
    signs, distances = set(), set()
    for i in range(200):
        centroid, axis = pore_axis(ring_with_normal(normal, noise=0.05, seed=i), CHAINS)
        assert abs(axis @ normal) > 0.99
        signs.add(float(np.sign(axis[0])))
        distances.add(round(distance_to_axis(point, np.zeros(3), axis), 1))
    assert signs == {1.0, -1.0}      # the documented flip actually occurs at this noise
    assert len(distances) <= 3        # while the distance to the axis does not depend on the sign


def test_a_nonfinite_centroid_or_axis_makes_the_diameter_nan():
    lining = np.array([[3.0, 0, 0], [0, 4.0, 0]])
    nan, inf = float("nan"), float("inf")
    for centroid, axis in [
        ([nan, 0, 0], Z), ([inf, 0, 0], Z), (np.zeros(3), [nan, 0, 1]), (np.zeros(3), [inf, 0, 0]),
    ]:
        assert math.isnan(pore_diameter(lining, np.array(centroid, float), np.array(axis, float)))


# --------------------------------------------------------------------------------------------
# Which face is concave, and what counts as inside the funnel
# --------------------------------------------------------------------------------------------

RIM = 16.0   # the funnel radius every bowl below is built to, and every call passes


def bowl(depth=16.0, rim_radius=RIM, axis_thickness=5.8, rim_thickness=28.0, n=40):
    """A bowl opening along +z, built from its two surfaces, with 3NGK's measured proportions.

    DELIBERATE INDEPENDENT ORACLE: the shape is built opening along +z, so which face is concave is
    known from the construction and is not recomputed from the code under test. The top surface
    rises from 0 on the axis to ``depth`` at the rim (so the surface recedes by ``depth`` going
    inward, the concave side); the bottom surface thickens outward from ``axis_thickness`` to
    ``rim_thickness``, which leaves the convex side receding by only
    ``rim_thickness - axis_thickness - depth`` (6.2 A at these numbers, as measured on 3NGK).
    """
    r = np.linspace(0.0, rim_radius, n)
    theta = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    rr, tt = np.meshgrid(r, theta)
    rr, tt = rr.ravel(), tt.ravel()
    top = depth * (rr / rim_radius) ** 2
    bottom = top - (axis_thickness + (rim_thickness - axis_thickness) * rr / rim_radius)
    xy = np.column_stack([rr * np.cos(tt), rr * np.sin(tt)])
    return np.vstack([np.column_stack([xy, top]), np.column_stack([xy, bottom])])


def flanged(bowl_coords, rim_radius=RIM, span=2.0, n=60):
    """``bowl_coords`` plus a flat lateral flange out to ``span`` times the rim radius.

    DELIBERATE INDEPENDENT ORACLE for the regime the plain bowl cannot reach. A real hexamer's widest
    atoms are its lateral tiling corners, about twice the funnel rim (37.0 A against roughly 16 A on
    3NGK, per the author's measurement), so on a real structure the widest radius is nothing to do
    with the funnel. The flange reproduces that: it is flat, it carries no funnel, and it sits where
    bands placed at a fraction of the WIDEST radius would land. A rim band defined off the widest
    atom measures the flange and gets no answer or the wrong one; a rim band defined off the funnel
    radius ignores the flange entirely and still finds the bowl's own face.
    """
    r = np.linspace(rim_radius * 1.05, rim_radius * span, 12)
    theta = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
    rr, tt = np.meshgrid(r, theta)
    rr, tt = rr.ravel(), tt.ravel()
    xy = np.column_stack([rr * np.cos(tt), rr * np.sin(tt)])
    # The flange slopes AWAY from the bowl's own opening: outside the funnel the surface falls as the
    # radius grows, so read on its own it recedes along -z while the funnel recedes along +z. A real
    # tiling edge need not oppose the funnel, but it may, and a rule that reads the widest atoms is
    # then not merely measuring the wrong thing - it gets the opposite answer.
    top = -1.5 * (rr - rim_radius)
    return np.vstack([bowl_coords,
                      np.column_stack([xy, top]), np.column_stack([xy, top - 6.0])])


def test_the_concave_face_of_a_synthetic_bowl_is_the_side_it_opens_towards():
    # ORACLE: the bowl is built opening along +z (see `bowl`), so the answer is known by construction.
    coords = bowl(depth=16.0, rim_radius=RIM)
    centroid, axis = pore_axis(hexagon_in_xy_plane(10.0), CHAINS)
    assert np.dot(concave_face(coords, centroid, axis, RIM), [0, 0, 1]) > 0.99


def test_the_concave_face_does_not_depend_on_the_sign_of_the_axis():
    # The pore_axis contract: the sign is an arbitrary convention, so direction must come from the
    # structure. Flipping the axis must not flip which face is concave.
    coords, centroid = bowl(), np.zeros(3)
    up = np.array([0.0, 0.0, 1.0])
    assert np.allclose(concave_face(coords, centroid, up, RIM), concave_face(coords, centroid, -up, RIM))
    assert np.allclose(concave_face(coords, centroid, up, RIM), up)


def test_a_bowl_opening_the_other_way_gives_the_other_face():
    # Guards against a function that returns +axis whatever it is given: the same bowl mirrored in z
    # must come back as -z.
    coords = bowl()
    mirrored = coords * np.array([1.0, 1.0, -1.0])
    assert np.allclose(concave_face(mirrored, np.zeros(3), Z, RIM), -Z)


def test_the_concave_face_is_returned_as_a_unit_vector_along_the_given_axis():
    coords = bowl()
    face = concave_face(coords, np.zeros(3), 7.0 * Z, RIM)
    assert np.linalg.norm(face) == pytest.approx(1.0)


def test_the_concave_face_of_a_tilted_translated_bowl_follows_the_structure():
    # ORACLE: the same bowl rotated 30 degrees about y opens along the rotated +z, [sin30, 0, cos30],
    # and moving it does not change which way it opens.
    coords = tilted(bowl(), 30) + np.array([40.0, -12.0, 5.0])
    centroid, axis = pore_axis(tilted(hexagon_in_xy_plane(10.0), 30) + np.array([40.0, -12.0, 5.0]), CHAINS)
    assert np.allclose(concave_face(coords, centroid, axis, RIM), [0.5, 0.0, math.sqrt(3) / 2], atol=1e-6)


def test_a_slab_with_no_funnel_on_either_face_has_no_concave_face():
    # ORACLE: two flat parallel surfaces recede by exactly nothing on both sides, so neither face is
    # the concave one. NaN is "no data"; a guessed direction would put the funnel mode on an
    # arbitrary face of a structure that has no funnel.
    r = np.linspace(0.0, 18.0, 40)
    theta = np.linspace(0.0, 2 * math.pi, 40, endpoint=False)
    rr, tt = np.meshgrid(r, theta)
    xy = np.column_stack([rr.ravel() * np.cos(tt.ravel()), rr.ravel() * np.sin(tt.ravel())])
    slab = np.vstack([np.column_stack([xy, np.full(len(xy), 4.0)]),
                      np.column_stack([xy, np.full(len(xy), -4.0)])])
    assert np.isnan(concave_face(slab, np.zeros(3), Z, RIM)).all()


def test_an_annulus_with_nothing_near_the_axis_has_no_concave_face():
    # The recession is a comparison between the rim and the axis. With no atom near the axis there is
    # nothing to compare, and answering from the rim alone would be an invention.
    theta = np.linspace(0.0, 2 * math.pi, 60, endpoint=False)
    rr = np.linspace(17.0, 18.0, 5)
    rr, tt = np.meshgrid(rr, theta)
    rr, tt = rr.ravel(), tt.ravel()
    annulus = np.column_stack([rr * np.cos(tt), rr * np.sin(tt), 3.0 * np.cos(2 * tt)])
    assert np.isnan(concave_face(annulus, np.zeros(3), Z, RIM)).all()


def test_no_coordinates_or_a_nonfinite_one_gives_no_concave_face():
    assert np.isnan(concave_face(np.empty((0, 3)), np.zeros(3), Z, RIM)).all()
    broken = bowl()
    broken[17, 1] = np.nan
    assert np.isnan(concave_face(broken, np.zeros(3), Z, RIM)).all()
    assert np.isnan(concave_face(bowl(), np.array([np.nan, 0.0, 0.0]), Z, RIM)).all()
    assert np.isnan(concave_face(bowl(), np.zeros(3), np.array([np.inf, 0.0, 1.0]), RIM)).all()


def test_atoms_only_on_the_axis_have_no_concave_face():
    on_axis = np.column_stack([np.zeros(5), np.zeros(5), np.linspace(-4, 4, 5)])
    assert np.isnan(concave_face(on_axis, np.zeros(3), Z, RIM)).all()


def test_a_zero_axis_has_no_concave_face_and_is_refused():
    with pytest.raises(ValueError, match="zero length"):
        concave_face(bowl(), np.zeros(3), np.zeros(3), RIM)


def test_the_funnel_holds_points_past_the_mid_plane_and_inside_the_radius():
    # ORACLE: written-out points. 18.0 is an arbitrary funnel radius chosen to make the arithmetic
    # readable - no shipped config holds it, and `in_funnel` takes the radius as an argument rather
    # than knowing one.
    assert in_funnel(np.array([0.0, 0.0, 5.0]), np.zeros(3), Z, Z, 18.0)
    assert in_funnel(np.array([17.0, 0.0, 0.5]), np.zeros(3), Z, Z, 18.0)
    assert not in_funnel(np.array([19.0, 0.0, 5.0]), np.zeros(3), Z, Z, 18.0)  # outside the rim
    assert not in_funnel(np.array([0.0, 0.0, -5.0]), np.zeros(3), Z, Z, 18.0)  # the convex side
    assert not in_funnel(np.array([0.0, 0.0, 0.0]), np.zeros(3), Z, Z, 18.0)   # exactly mid-plane


def test_the_funnel_follows_the_face_not_the_axis_sign():
    # The same point, the same axis, the opposite concave face: the answer must flip with the face.
    point = np.array([1.0, 0.0, 5.0])
    assert in_funnel(point, np.zeros(3), Z, Z, 18.0)
    assert not in_funnel(point, np.zeros(3), Z, -Z, 18.0)
    assert in_funnel(point, np.zeros(3), -Z, Z, 18.0)  # axis sign alone changes nothing


def test_the_funnel_is_measured_from_the_centroid():
    centroid = np.array([10.0, 10.0, 10.0])
    assert in_funnel(np.array([10.0, 10.0, 15.0]), centroid, Z, Z, 18.0)
    assert not in_funnel(np.array([10.0, 10.0, 5.0]), centroid, Z, Z, 18.0)
    assert not in_funnel(np.array([40.0, 10.0, 15.0]), centroid, Z, Z, 18.0)


def test_a_point_with_no_coordinates_is_not_in_the_funnel():
    assert not in_funnel(np.array([np.nan, 0.0, 5.0]), np.zeros(3), Z, Z, 18.0)
    assert not in_funnel(np.array([0.0, 0.0, 5.0]), np.array([np.nan, 0.0, 0.0]), Z, Z, 18.0)
    assert not in_funnel(np.array([0.0, 0.0, 5.0]), np.zeros(3), Z, np.array([np.nan, 0.0, 1.0]), 18.0)


def test_a_funnel_needs_a_positive_radius_and_a_face_along_the_axis():
    point = np.array([0.0, 0.0, 5.0])
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="max_radius"):
            in_funnel(point, np.zeros(3), Z, Z, bad)
    with pytest.raises(ValueError, match="along axis"):
        in_funnel(point, np.zeros(3), Z, np.array([1.0, 0.0, 0.0]), 18.0)
    with pytest.raises(ValueError, match="along axis"):
        in_funnel(point, np.zeros(3), Z, np.array([0.3, 0.0, 0.95]), 18.0)


def test_no_numpy_warning_is_emitted_on_the_documented_nonfinite_paths():
    # Parked finding P41: the NaN these return is right, but it used to arrive through a divide by a
    # non-finite norm, which made numpy warn. A library should not warn on a documented path.
    nan, inf = float("nan"), float("inf")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert math.isnan(distance_to_axis(np.array([1.0, 0, 0]), np.zeros(3), np.array([nan, 0, 1])))
        assert math.isnan(distance_to_axis(np.array([1.0, 0, 0]), np.zeros(3), np.array([inf, 0, 0])))
        assert math.isnan(distance_to_axis(np.array([nan, 0, 0]), np.zeros(3), Z))
        assert math.isnan(distance_to_axis(np.array([1.0, 0, 0]), np.array([inf, 0, 0]), Z))
        assert math.isnan(pore_diameter(np.array([[3.0, 0, 0]]), np.zeros(3), np.array([inf, 0, 0])))
        assert math.isnan(pore_diameter(np.array([[inf, 0, 0], [3.0, 0, 0]]), np.zeros(3), Z))
        assert np.isnan(concave_face(bowl(), np.zeros(3), np.array([nan, 0, 1]), RIM)).all()


def hollow(bowl_coords, pore_radius=4.51):
    """``bowl_coords`` with every atom inside ``pore_radius`` of the axis removed.

    DELIBERATE INDEPENDENT ORACLE for the regime a solid bowl cannot reach: a real shell is a ring of
    chains around an OPEN pore, so its innermost atom sits at the pore radius and there is nothing
    nearer the axis than that. The plain bowl has atoms at r = 0, which is why a near-axis band placed
    inside the pore radius looked fine in every test and returned NaN on the real primary structure.
    The default 4.51 A is the author's measurement of 3NGK's innermost backbone atom, so this bowl is
    hollow to the same radius the shipped funnel_radius of 16.0 A has to cope with.

    The bowl's own opening is unchanged, so the answer is still +z by construction.
    """
    coords = np.asarray(bowl_coords, float)
    return coords[np.linalg.norm(coords[:, :2], axis=1) >= pore_radius]


def recessions(coords, funnel_radius=RIM, centroid=None, axis=None):
    """The two recessions the shipped bands give, for quoting magnitudes in a report.

    Not an oracle and not asserted against: a restatement of the measure, kept here so the numbers a
    report quotes are the ones the shipped constants produce rather than hand-binned by eye.
    """
    from bmcpore.rosetta.geometry import _AXIS_BAND, _AXIS_PAD, _RIM_BAND

    centroid = np.zeros(3) if centroid is None else centroid
    axis = Z if axis is None else axis
    offset = np.asarray(coords, float) - centroid
    along = offset @ axis
    radius = np.linalg.norm(offset - np.outer(along, axis), axis=1)
    inside = radius <= funnel_radius
    near = inside & (radius <= max(_AXIS_BAND * funnel_radius, radius[inside].min() + _AXIS_PAD))
    rim = inside & (radius >= _RIM_BAND * funnel_radius)
    return (float(along[rim].max() - along[near].max()),
            float(along[near].min() - along[rim].min()))


def test_a_lateral_flange_wider_than_the_funnel_does_not_decide_the_face():
    # ORACLE: the bowl opens along +z and the flange is flat and carries no funnel (see `flanged`),
    # so the answer is still +z. This is the regime a plain bowl cannot reach: here the widest atom
    # is at twice the rim, as a hexamer's tiling corner is, so bands placed at a fraction of the
    # widest radius would be measuring the flange.
    coords = flanged(bowl())
    radii = np.linalg.norm(coords[:, :2], axis=1)
    assert radii.max() == pytest.approx(2.0 * RIM)      # the flange really is twice the funnel
    assert np.allclose(concave_face(coords, np.zeros(3), Z, RIM), Z)


def test_bands_placed_off_the_widest_atom_would_get_the_flanged_bowl_wrong():
    """Why the bands are measured against the funnel radius. Not a test of production code.

    This recomputes the REJECTED rule — bands at a fraction of the widest radius — on the same
    coordinates, to show that it does not agree with the construction. It is marked as such so no
    one reads it as a second implementation of the shipped measure: the shipped rule's own answer is
    asserted in the test above.
    """
    coords = flanged(bowl())
    widest = np.linalg.norm(coords[:, :2], axis=1).max()
    along, radius = coords[:, 2], np.linalg.norm(coords[:, :2], axis=1)
    near = radius <= 0.25 * widest
    rim = radius >= 0.75 * widest
    rejected_plus = along[rim].max() - along[near].max()
    rejected_minus = along[near].min() - along[rim].min()
    # The rejected rule reads the flange, which slopes the other way, and so answers -z for a bowl
    # that opens along +z by construction. The shipped rule's answer on these same coordinates is
    # asserted in the test above.
    assert rejected_minus > rejected_plus


def test_the_rim_band_reads_the_funnel_edge_and_not_the_middle_of_the_funnel():
    # Pins _RIM_BAND. A ridge added strictly inside the funnel but below the rim band (at 0.5 x RIM,
    # between the two bands) must not change the answer; the same ridge placed in the rim band, high
    # enough to outweigh the bowl, must flip it. A rim band widened to 0.5 or narrowed to 1.0 fails
    # one of the two.
    from bmcpore.rosetta.geometry import _RIM_BAND

    assert _RIM_BAND == 0.75
    base = bowl()

    def ridge(radius, height, n=60):
        theta = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), np.full(n, height)])

    between = np.vstack([base, ridge(0.5 * RIM, -60.0)])
    assert np.allclose(concave_face(between, np.zeros(3), Z, RIM), Z)
    in_band = np.vstack([base, ridge(0.9 * RIM, -60.0)])
    assert np.allclose(concave_face(in_band, np.zeros(3), Z, RIM), -Z)


def test_the_near_axis_band_reads_the_pore_mouth_and_not_the_middle_of_the_funnel():
    # Pins _AXIS_BAND, the same way round: a feature at 0.5 x RIM is in neither band, one at
    # 0.1 x RIM is in the near-axis band and decides the answer.
    from bmcpore.rosetta.geometry import _AXIS_BAND

    assert _AXIS_BAND == 0.25
    base = bowl()

    def plug(radius, height, n=40):
        theta = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), np.full(n, height)])

    between = np.vstack([base, plug(0.5 * RIM, 80.0)])
    assert np.allclose(concave_face(between, np.zeros(3), Z, RIM), Z)
    in_band = np.vstack([base, plug(0.1 * RIM, 80.0)])
    assert np.allclose(concave_face(in_band, np.zeros(3), Z, RIM), -Z)


def test_a_sidechain_reaching_in_over_the_axis_moves_the_measurement():
    """Why `concave_face` must be given backbone atoms only.

    ORACLE: the bowl's own face is +z by construction. A single atom standing up over the axis - a
    pore lysine's NZ, which on 3NGK is what sets the near-axis surface - changes the recession by its
    own height, and a tall enough one inverts the answer. The funnel's geometry must not move with
    the residue being scanned, so the pose reader passes backbone atoms; this test is what says the
    requirement is real rather than cautious.
    """
    base = bowl()
    plain = recessions(base)
    nz = np.array([[0.0, 0.0, 5.0]])          # r = 0, t = +5: a sidechain tip over the mouth
    with_nz = recessions(np.vstack([base, nz]))
    # ORACLE from the construction: the bowl's top surface reaches `depth` = 16.0 A at its rim, which
    # is the rim band, and the tip at +5.0 A now stands higher than any of the bowl near the axis, so
    # it sets the near-axis surface and the +z recession becomes exactly 16.0 - 5.0.
    assert with_nz[0] == pytest.approx(16.0 - 5.0)
    assert with_nz[0] < plain[0]
    assert np.allclose(concave_face(np.vstack([base, nz]), np.zeros(3), Z, RIM), Z)
    tall = np.array([[0.0, 0.0, 40.0]])
    assert np.allclose(concave_face(np.vstack([base, tall]), np.zeros(3), Z, RIM), -Z)


def test_the_funnel_radius_must_be_positive_and_bounds_what_is_read():
    for bad in (0.0, -16.0):
        with pytest.raises(ValueError, match="funnel_radius"):
            concave_face(bowl(), np.zeros(3), Z, bad)
    # A funnel radius so small that the rim band holds nothing is "no data", not an answer from the
    # near-axis band alone.
    assert np.isnan(concave_face(bowl(rim_radius=RIM), np.zeros(3), Z, 0.001)).all()


def test_a_bowl_with_an_open_pore_still_has_a_measurable_face():
    """The real-shell regime: nothing inside the pore radius, as in every hexamer.

    ORACLE: the bowl opens along +z by construction and `hollow` removes only atoms near the axis,
    which changes no surface the measure reads except the near-axis one. The fraction alone would put
    the near-axis band at 0.25 x 16.0 = 4.00 A, inside the 4.51 A pore, and select nothing - which is
    what happened on 3NGK, where this function returned NaN and the funnel mode could not attach.
    """
    coords = hollow(bowl())
    radii = np.linalg.norm(coords[:, :2], axis=1)
    # The band the fraction alone would use is empty on these coordinates, so this test fails if the
    # anchoring is removed rather than passing for an unrelated reason.
    from bmcpore.rosetta.geometry import _AXIS_BAND

    assert not (radii <= _AXIS_BAND * RIM).any()
    assert radii.min() == pytest.approx(4.51, abs=0.5)
    assert np.allclose(concave_face(coords, np.zeros(3), Z, RIM), Z)


def test_the_near_axis_band_holds_the_pore_lining_and_not_one_ring_of_it():
    # Pins the pad: the band reaches _AXIS_PAD beyond the innermost atom, so it holds several radial
    # shells of the lining rather than the single innermost ring. Counting ATOMS would not say that -
    # this bowl's innermost ring alone is 80 atoms, so an atom count passes with the pad at 0 and the
    # claim in this comment would be false. Counting distinct radii is what the pad actually changes.
    from bmcpore.rosetta.geometry import _AXIS_PAD

    assert _AXIS_PAD == 2.0
    coords = hollow(bowl())
    radii = np.linalg.norm(coords[:, :2], axis=1)
    shells = np.unique(np.round(radii[radii <= radii.min() + _AXIS_PAD], 6))
    assert len(shells) > 1, "the band holds one radial shell, so the pad is doing nothing"
    assert len(np.unique(np.round(radii[radii <= radii.min()], 6))) == 1
    # And the band stays a pore band: it does not reach the rim band, or there would be no funnel
    # between them to measure.
    assert radii.min() + _AXIS_PAD < 0.75 * RIM


def test_a_funnel_radius_too_small_to_separate_the_pore_from_the_rim_is_no_data():
    # The new NaN path: with the pore lining at 4.51 A and a 7 A funnel radius, the anchored band
    # (6.51 A) reaches past the rim band (5.25 A) and there is no funnel left between them. NaN, not
    # a face read off two overlapping bands.
    coords = hollow(bowl())
    assert np.isnan(concave_face(coords, np.zeros(3), Z, 7.0)).all()
    assert np.allclose(concave_face(coords, np.zeros(3), Z, RIM), Z)   # and 16.0 still works


def test_the_fraction_floor_keeps_the_band_wide_on_a_structure_solid_to_the_axis():
    """Pins the `_AXIS_BAND` floor in the near-axis band, which the anchoring alone does not.

    The anchored term is the innermost atom plus the pad. On a structure with atoms at r = 0 - a
    constructed oracle, or a shell genuinely plugged on the axis - that is 2.0 A, while the fraction
    gives 4.00 A at a 16 A funnel. ORACLE: a plug at 0.2 x RIM = 3.2 A sits between the two, so it is
    read only if the floor is kept, and it is placed high enough to invert the bowl's own answer. With
    the floor dropped the band stops at 2.0 A, the plug is unread, and the answer stays +z.
    """
    from bmcpore.rosetta.geometry import _AXIS_BAND, _AXIS_PAD

    base = bowl()
    assert np.linalg.norm(base[:, :2], axis=1).min() == 0.0      # solid to the axis
    inner = 0.2 * RIM
    assert _AXIS_PAD < inner < _AXIS_BAND * RIM                  # between the two terms of the max()
    theta = np.linspace(0.0, 2 * math.pi, 40, endpoint=False)
    plug = np.column_stack([inner * np.cos(theta), inner * np.sin(theta), np.full(40, 80.0)])
    assert np.allclose(concave_face(np.vstack([base, plug]), np.zeros(3), Z, RIM), -Z)


def test_bands_that_exactly_meet_are_no_data():
    """The overlap refusal is `>=`, and this is the case that distinguishes it from `>`.

    ORACLE: written-out rings. The lining sits at r = 4.0, so the anchored band reaches 6.0 A, and a
    funnel radius of 8.0 puts the rim band's inner edge at 0.75 x 8.0 = 6.0 A exactly. The two bands
    meet at a single radius: there is no funnel between them, so there is no recession to compare and
    the answer is no data. A strict `>` would measure a face from two touching bands instead.
    """
    theta = np.linspace(0.0, 2 * math.pi, 24, endpoint=False)

    def ring(radius, height):
        return np.column_stack([radius * np.cos(theta), radius * np.sin(theta),
                                np.full(len(theta), height)])

    coords = np.vstack([ring(4.0, 2.0), ring(4.0, -2.0), ring(8.0, 9.0), ring(8.0, -3.0)])
    assert np.isnan(concave_face(coords, np.zeros(3), Z, 8.0)).all()
    # Nudging the funnel radius so the bands separate gives an answer again, so the test above is
    # about the equality and not about these coordinates being unmeasurable.
    assert np.isfinite(concave_face(coords, np.zeros(3), Z, 8.5)).all()
