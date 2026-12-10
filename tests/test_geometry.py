"""Pore geometry, tested on constructed shapes whose answers are known analytically (the oracle is the
construction, never a second implementation of the eigendecomposition). Pure numpy: no PyRosetta."""
import math

import numpy as np
import pytest

from bmcpore.rosetta.geometry import distance_to_axis, pore_axis, pore_diameter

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
