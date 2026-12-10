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


def test_the_axis_sign_is_the_first_nonnegligible_component_positive():
    # ORACLE: the stated rule. Normal along +z or -z (both are valid eigenvectors) must come back as +z;
    # a normal with a negative x tilt must come back with x > 0.
    _, axis = pore_axis(hexagon_in_xy_plane(10.0), CHAINS)
    assert axis[2] == pytest.approx(1.0)
    _, axis = pore_axis(tilted(hexagon_in_xy_plane(10.0), -30), CHAINS)
    assert axis[0] > 0
    assert np.allclose(axis, [0.5, 0.0, -math.sqrt(3) / 2], atol=1e-9)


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
