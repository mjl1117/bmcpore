"""Docking at the pore, in the funnel, or with no hypothesis imposed.

Two kinds of test, and as much as possible is in the first kind. The pure ones need no PyRosetta:
the measurements a result is made of, the funnel's geometry, the convergence measure's NaN rule and
the trajectory seeds. They run in a default offline run. The rest are marked ``rosetta`` because
they need a real pose, a real score function and a real constraint set, and PyRosetta is licensed
and is not installed everywhere (see ``docs/testing.md``).

The fixture assembly is built in memory, not read from a committed structure: no PDB file and no
ligand params file is committed here (PyRosetta's licence covers neither, and the real prepared
assembly is stage 06's output). Six identical 45-residue helices are splayed into a cone that opens
along +z, so the structure HAS a concave face, which is what the funnel mode needs, and residues
37-41 — KIGSG, as in PduA — line its narrow end below the mid-plane, as the real constriction does.
A one-residue chain stands in for the parameterised metabolite. It is a substrate for the machinery,
not a model of the hexamer: no energy or distance measured from it means anything biologically, and
nothing here asserts that any of them do.
"""
import math

import numpy as np
import pytest

import bmcpore.rosetta.docking as docking
from bmcpore.config import DOCK_MODES, DockingCfg
from bmcpore.rosetta.docking import (
    DockMode,
    add_funnel_constraints,
    add_pore_constraints,
    convergence_rmsd,
    count_contacts,
    dock_variant,
    funnel_ball,
    interface_dg,
    min_pair_distance,
    placement_rmsd,
    strip_constraints,
    trajectory_seeds,
)
from bmcpore.rosetta.geometry import in_funnel

# The shipped docking numbers (configs/pdua.yaml), with the restraint anchored on PduA's own pore
# residues. `tiers` is empty: nothing here goes through stage 09's tier plan.
CFG = DockingCfg(
    pore_constraint_residues=[37, 38, 39, 40, 41],
    constraint_distance=5.0,
    constraint_stdev=1.0,
    constraint_weight=10.0,
    translation_range=2.0,
    rotation_range=45.0,
    mc_kt=1.0,
    tiers={},
    promote=True,
    mode="pore",
    funnel_radius=18.0,
)

Z = np.array([0.0, 0.0, 1.0])


# --------------------------------------------------------------------------------------------
# Pure: no PyRosetta, no marker.
# --------------------------------------------------------------------------------------------

def test_importing_the_module_does_not_require_pyrosetta(monkeypatch):
    """PyRosetta is licensed and absent on CI, so every import of it must be inside a function."""
    import importlib
    import sys

    saved = dict(vars(docking))
    monkeypatch.setitem(sys.modules, "pyrosetta", None)  # makes `import pyrosetta` raise
    try:
        importlib.reload(docking)  # must not raise
    finally:
        vars(docking).update(saved)


def test_the_mode_type_and_the_configs_mode_list_are_one_set():
    """Two spellings of the same closed set: the config validates against one, this module types
    against the other, and a mode added to only one of them would load and then not dispatch."""
    from typing import get_args

    assert set(get_args(DockMode)) == set(DOCK_MODES)
    assert len(DOCK_MODES) == 3


def test_the_smallest_distance_between_two_sets_of_atoms():
    # ORACLE: written-out points. The closest pair is (0,0,0)-(1,0,0), not the closest centroids.
    a = np.array([[0.0, 0, 0], [20.0, 0, 0]])
    b = np.array([[1.0, 0, 0], [9.0, 0, 0]])
    assert min_pair_distance(a, b) == pytest.approx(1.0)
    assert min_pair_distance(b, a) == pytest.approx(1.0)


def test_two_atoms_in_the_same_place_are_a_real_zero_distance():
    d = min_pair_distance(np.array([[1.0, 2, 3]]), np.array([[1.0, 2, 3], [8.0, 0, 0]]))
    assert d == 0.0 and not math.isnan(d)


def test_no_atoms_or_a_nonfinite_one_is_no_distance_rather_than_zero():
    atoms = np.array([[1.0, 0, 0]])
    assert math.isnan(min_pair_distance(np.empty((0, 3)), atoms))
    assert math.isnan(min_pair_distance(atoms, np.empty((0, 3))))
    # Not skipped: the missing atom may be the closest one, so dropping it would overstate the gap.
    assert math.isnan(min_pair_distance(np.array([[np.nan, 0, 0], [5.0, 0, 0]]), atoms))


def test_contacts_count_residues_not_atom_pairs():
    # ORACLE: two residues within the cut-off, one of them with six atoms in range, and one residue
    # out of range. A count of atom pairs would answer 7; the answer is 2.
    ligand = np.zeros((1, 3))
    near_many = np.array([[2.0, 0, 0]] * 6)
    near_one = np.array([[3.0, 0, 0], [40.0, 0, 0]])
    far = np.array([[30.0, 0, 0]])
    assert count_contacts(ligand, [near_many, near_one, far]) == 2


def test_the_contact_cutoff_is_inclusive_and_must_be_positive():
    ligand = np.zeros((1, 3))
    at_cutoff = [np.array([[4.5, 0, 0]])]
    just_past = [np.array([[4.6, 0, 0]])]
    assert count_contacts(ligand, at_cutoff) == 1
    assert count_contacts(ligand, just_past) == 0
    assert count_contacts(ligand, just_past, cutoff=5.0) == 1
    for bad in (0.0, -1.0):
        with pytest.raises(ValueError, match="cutoff"):
            count_contacts(ligand, at_cutoff, cutoff=bad)


def test_the_placement_rmsd_is_not_superposed_away():
    # ORACLE: the same three atoms moved bodily 3 A along x are 3.0 A apart. A superposing RMSD would
    # answer 0.0 for this, and would then report every pair of docked poses as identical.
    a = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.0, 2.0, 0]])
    assert placement_rmsd(a, a + np.array([3.0, 0, 0])) == pytest.approx(3.0)
    assert placement_rmsd(a, a) == 0.0


def test_the_placement_rmsd_averages_over_atoms():
    # ORACLE: displacements of 3 and 4 on two atoms give sqrt((9 + 16) / 2).
    a = np.zeros((2, 3))
    b = np.array([[3.0, 0, 0], [0.0, 4.0, 0]])
    assert placement_rmsd(a, b) == pytest.approx(math.sqrt(12.5))


def test_two_different_ligands_are_a_caller_error_not_a_large_rmsd():
    with pytest.raises(ValueError, match="not the same ligand"):
        placement_rmsd(np.zeros((2, 3)), np.zeros((3, 3)))


def test_one_trajectory_has_no_convergence_measure_rather_than_a_perfect_one():
    # The project's NaN rule: 0.0 would read as a measured perfect agreement between runs.
    coords = np.zeros((3, 3))
    assert math.isnan(convergence_rmsd([(-5.0, coords)]))
    assert math.isnan(convergence_rmsd([]))
    assert convergence_rmsd([(-5.0, coords)]) != 0.0


def test_a_failed_trajectory_carries_no_placement_and_leaves_the_others_alone():
    coords = np.zeros((3, 3))
    moved = coords + 2.0
    nan = float("nan")
    # One usable trajectory beside a failed one still cannot measure convergence.
    assert math.isnan(convergence_rmsd([(-5.0, coords), (nan, moved)]))
    # Two usable ones can, and the failed one does not enter the average.
    with_failure = convergence_rmsd([(-5.0, coords), (nan, coords + 50.0), (-4.0, moved)])
    assert with_failure == pytest.approx(convergence_rmsd([(-5.0, coords), (-4.0, moved)]))


def test_the_convergence_measure_reads_the_best_scoring_trajectories():
    # ORACLE: four trajectories. The two best-scoring agree to 1 A; the two worst are 100 A away. The
    # best half is what is reported, so the answer is 1.0 and not the spread of the whole cloud.
    base = np.zeros((2, 3))
    placements = [
        (-9.0, base),
        (-8.0, base + np.array([1.0, 0, 0])),
        (-1.0, base + np.array([100.0, 0, 0])),
        (-0.5, base - np.array([100.0, 0, 0])),
    ]
    assert convergence_rmsd(placements) == pytest.approx(1.0)


def test_adding_trajectories_that_agree_lowers_the_measure():
    # ORACLE: written-out placements. Two runs 4 A apart measure 4.0. Adding two more that agree with
    # the better of them to within 1 A makes the best half the three that agree, and the mean pairwise
    # RMSD among those falls below 4. This is the content of "more trajectories reduce the spread":
    # it is agreement between runs, not the trajectory count, that lowers it.
    base = np.zeros((2, 3))
    apart = [(-9.0, base), (-8.0, base + np.array([4.0, 0, 0]))]
    assert convergence_rmsd(apart) == pytest.approx(4.0)
    agreeing = apart + [(-9.5, base + np.array([1.0, 0, 0])), (-9.2, base - np.array([1.0, 0, 0]))]
    assert convergence_rmsd(agreeing) < 4.0


def test_the_funnel_ball_lies_wholly_inside_the_funnel():
    # ORACLE: in_funnel, which is pinned independently in test_geometry.py against written-out points.
    # Every interior point of the ball funnel_ball picks must be inside the funnel.
    centroid = np.array([1.0, -2.0, 3.0])
    limit = 18.0
    centre, radius = funnel_ball(centroid, Z, limit)
    assert radius == pytest.approx(9.0)
    assert np.allclose(centre, centroid + np.array([0.0, 0.0, 9.0]))
    rng = np.random.default_rng(0)
    for _ in range(300):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        point = centre + direction * radius * rng.uniform(0.0, 1.0 - 1e-9)
        assert in_funnel(point, centroid, Z, Z, limit)
    # Its surface touches the mid-plane at exactly one point, which is on the boundary and not in it.
    assert not in_funnel(centre - Z * radius, centroid, Z, Z, limit)


def test_the_rejected_rim_anchored_ball_would_permit_the_two_placements_the_funnel_excludes():
    # Keeps the choice of ball from being arbitrary: a ball centred at the rim height with the full
    # radius is tangent to the mid-plane and to the rim, so its lowest point and its equator - a
    # ligand on neither face, and a ligand at the rim - would both cost the restraint nothing.
    centroid, limit = np.zeros(3), 18.0
    bottom_pole = centroid + Z * 0.0
    equator = centroid + Z * limit + np.array([limit, 0.0, 0.0])
    assert not in_funnel(bottom_pole, centroid, Z, Z, limit)
    assert not in_funnel(equator, centroid, Z, Z, limit)
    # The ball actually used contains neither of them.
    centre, radius = funnel_ball(centroid, Z, limit)
    assert np.linalg.norm(bottom_pole - centre) >= radius
    assert np.linalg.norm(equator - centre) > radius


def test_the_funnel_ball_follows_the_face_and_refuses_a_face_or_radius_it_cannot_use():
    centre, _ = funnel_ball(np.zeros(3), -Z, 18.0)
    assert np.allclose(centre, [0.0, 0.0, -9.0])
    for bad in (0.0, -4.0):
        with pytest.raises(ValueError, match="max_radius"):
            funnel_ball(np.zeros(3), Z, bad)
    with pytest.raises(ValueError, match="zero length"):
        funnel_ball(np.zeros(3), np.zeros(3), 18.0)


def test_the_trajectory_seeds_come_from_the_protocol_seed_and_nothing_else():
    import dataclasses

    seeds = trajectory_seeds(PROTOCOL, 8)
    assert len(seeds) == len(set(seeds)) == 8          # each trajectory is an independent stream
    assert seeds == trajectory_seeds(dataclasses.replace(PROTOCOL), 8)
    assert seeds != trajectory_seeds(dataclasses.replace(PROTOCOL, seed=7), 8)
    assert all(0 <= s < 2**31 - 1 for s in seeds)      # Rosetta reads the seed into a signed int32
    assert trajectory_seeds(PROTOCOL, 3) == seeds[:3]  # a shorter run is a prefix, not a new stream


def test_a_docking_trajectory_does_not_replay_a_ddg_trial_of_the_same_protocol():
    """Different work from the same seed must not get the same random stream."""
    from bmcpore.rosetta.variants import _trial_seeds

    assert set(trajectory_seeds(PROTOCOL, PROTOCOL.n_trials)).isdisjoint(_trial_seeds(PROTOCOL))


def test_docking_nothing_is_refused_rather_than_reported_as_no_data():
    for bad in (0, -1):
        with pytest.raises(ValueError, match="n_trajectories"):
            trajectory_seeds(PROTOCOL, bad)


# --------------------------------------------------------------------------------------------
# Needs PyRosetta.
# --------------------------------------------------------------------------------------------

# The one protocol every rosetta test in this suite shares: a Rosetta session admits one protocol per
# process, so this file reuses the ring suite's rather than initialising a second.
from .test_rosetta_variants import PDUA  # noqa: E402
from .test_rosetta_variants import PROTOCOL  # noqa: E402

CHAINS = list("ABCDEF")
LIGAND_CHAIN = "X"
# 45 residues, so that 37-41 (KIGSG) exist and sit near the C-terminal end, which the construction
# below puts at the narrow end of the cone.
SEQ = PDUA[:45]
# The cone: each helix tilted this far off the axis, its C-terminal end this far from the axis and
# this far below the mid-plane. Chosen so the six ends do not interpenetrate and the shape has a
# concave face; no number here is a measurement of anything.
TILT_DEGREES = 45.0
END_RADIUS = 9.0
END_HEIGHT = -8.0


def _rotation_about_z(theta):
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_taking(a, b):
    """The rotation matrix taking direction ``a`` to direction ``b`` (Rodrigues)."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    b = np.asarray(b, float) / np.linalg.norm(b)
    v = np.cross(a, b)
    cos, sin = float(a @ b), float(np.linalg.norm(v))
    cross = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + cross + cross @ cross * ((1 - cos) / sin**2)


def _heavy_coords(pose, resnum):
    residue = pose.residue(resnum)
    return np.array([[residue.xyz(i).x, residue.xyz(i).y, residue.xyz(i).z]
                     for i in range(1, residue.natoms() + 1)
                     if not residue.atom_is_hydrogen(i)], dtype=float)


def _ca_coords(pose):
    return np.array([[pose.residue(i).xyz("CA").x, pose.residue(i).xyz("CA").y,
                      pose.residue(i).xyz("CA").z] for i in range(1, pose.total_residue() + 1)])


def _moved(pose, rotation, shift):
    """A copy of ``pose`` with every atom rotated then translated."""
    import pyrosetta
    from pyrosetta.rosetta.core.id import AtomID
    from pyrosetta.rosetta.numeric import xyzVector_double_t

    out = pyrosetta.Pose(pose)
    for i in range(1, out.total_residue() + 1):
        for a in range(1, out.residue(i).natoms() + 1):
            v = pose.residue(i).xyz(a)
            x, y, z = rotation @ np.array([v.x, v.y, v.z]) + shift
            out.set_xyz(AtomID(a, i), xyzVector_double_t(x, y, z))
    return out


@pytest.fixture(scope="module")
def assembly():
    """Six 45-residue helices splayed into a cone opening along +z, plus a one-residue ligand chain.

    Built by placing one chain and then generating the other five as exact rotations of it about z,
    so the chain centroids are exact C6 images: the pore axis is exactly +z and the structure is
    exactly planar by construction, which is what the tests below take as their oracle rather than
    recomputing it. The ligand starts on the ring's mid-plane, on neither face, so a mode that puts
    it on the concave face put it there itself.
    """
    import pyrosetta
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import RestrictToRepacking
    from pyrosetta.rosetta.core.pose import PDBInfo, append_pose_to_pose
    from pyrosetta.rosetta.protocols.minimization_packing import MinMover, PackRotamersMover

    from bmcpore.rosetta.session import init_session

    init_session(PROTOCOL)
    sfxn = pyrosetta.create_score_function(PROTOCOL.score_function)

    chain = pyrosetta.pose_from_sequence(SEQ)
    for i in range(1, chain.total_residue() + 1):
        chain.set_phi(i, -57.0)
        chain.set_psi(i, -47.0)
        chain.set_omega(i, 180.0)
    # An ideal helix out of pose_from_sequence has every sidechain in a default rotamer and scores in
    # the tens of thousands. Repack and minimise once so the fixture is not pure clash.
    tf = TaskFactory()
    tf.push_back(RestrictToRepacking())
    packer = PackRotamersMover(sfxn)
    packer.task_factory(tf)
    packer.apply(chain)
    mm = MoveMap()
    mm.set_chi(True)
    MinMover(mm, sfxn, "lbfgs_armijo_nonmonotone", 0.01, True).apply(chain)

    tilt = math.radians(TILT_DEGREES)
    inward_down = -np.array([math.sin(tilt), 0.0, math.cos(tilt)])
    ca = _ca_coords(chain)
    placed = _moved(chain, _rotation_taking(ca[-1] - ca[0], inward_down), np.zeros(3))
    end = _ca_coords(placed)[-1]
    placed = _moved(placed, np.eye(3), np.array([END_RADIUS, 0.0, END_HEIGHT]) - end)

    pose = pyrosetta.Pose()
    for k in range(len(CHAINS)):
        append_pose_to_pose(pose, _moved(placed, _rotation_about_z(k * math.pi / 3), np.zeros(3)), True)
    centre = np.array([0.0, 0.0, _ca_coords(pose)[:, 2].mean()])

    ligand = pyrosetta.pose_from_sequence("A")
    ligand = _moved(ligand, np.eye(3), centre - _heavy_coords(ligand, 1).mean(axis=0))
    append_pose_to_pose(pose, ligand, True)

    info = PDBInfo(pose)
    index = 0
    for ch in CHAINS:
        for number in range(1, len(SEQ) + 1):
            index += 1
            info.chain(index, ch)
            info.number(index, number)
    index += 1
    info.chain(index, LIGAND_CHAIN)
    info.number(index, 1)
    info.obsolete(False)
    pose.pdb_info(info)
    assert pose.total_residue() == len(CHAINS) * len(SEQ) + 1
    return pose


@pytest.fixture
def pose(assembly):
    """A fresh copy of the assembly per test, so a test that attaches restraints cannot leak them."""
    return assembly.clone()


@pytest.fixture
def touching(assembly):
    """The assembly with the ligand slid against the pore, so it HAS an interface to score.

    Needed for the scoring tests and not a nicety: with the ligand at the ring's centre it touches
    nothing, every interface energy is a measured 0.0, and the identity between a constrained and an
    unconstrained score would hold between two zeros however the scoring were written. Measured on
    this fixture, the ligand here sits 2.2 A from the nearest pore atom with six contacting
    residues, and scoring the restraint instead of the interface moves the reported energy from
    +882 to -3e8.
    """
    import pyrosetta
    from pyrosetta.rosetta.core.id import AtomID
    from pyrosetta.rosetta.numeric import xyzVector_double_t

    from bmcpore.rosetta.variants import find_equivalent_residues

    pose = assembly.clone()
    lig = pose.total_residue()
    anchor = find_equivalent_residues(pose, 39, ["A"])[0]
    at = pose.residue(anchor).xyz("CA")
    at = np.array([at.x, at.y, at.z])
    outward = np.array([at[0], at[1], 0.0])
    outward /= np.linalg.norm(outward)
    shift = (at - outward * 4.5) - _heavy_coords(pose, lig).mean(axis=0)
    for a in range(1, pose.residue(lig).natoms() + 1):
        v = pose.residue(lig).xyz(a)
        pose.set_xyz(AtomID(a, lig), xyzVector_double_t(v.x + shift[0], v.y + shift[1], v.z + shift[2]))
    return pose


@pytest.fixture
def lig(assembly):
    """The ligand's pose index: the one residue of the ligand chain, appended last."""
    return assembly.total_residue()


@pytest.fixture
def sf():
    """A sampling score function: ref2015 with the constraint terms counted, as docking samples with."""
    import pyrosetta

    sfxn = pyrosetta.create_score_function(PROTOCOL.score_function)
    docking._enable_constraint_terms(sfxn)
    return sfxn


@pytest.mark.rosetta
def test_the_fixture_is_the_cone_the_tests_assume(pose, lig):
    """Guards every test below: they would be meaningless on a differently shaped assembly."""
    from bmcpore.rosetta.variants import find_equivalent_residues

    info = pose.pdb_info()
    assert info.chain(lig) == LIGAND_CHAIN and pose.residue(lig).is_protein()
    assert docking._protein_chains(pose, lig) == CHAINS
    assert [pose.residue(r).name1() for r in find_equivalent_residues(pose, 37, CHAINS)] == ["K"] * 6
    for number, aa in zip(CFG.pore_constraint_residues, "KIGSG"):
        assert {pose.residue(r).name1() for r in find_equivalent_residues(pose, number, CHAINS)} == {aa}

    centroid, axis, face = docking.pose_pore_frame(pose, CFG, lig)
    # ORACLE: the cone was built from exact rotations about z and opens along +z, so these are known
    # by construction and are not recomputed here.
    assert np.allclose(axis, Z, atol=1e-9)
    assert np.allclose(face, Z, atol=1e-9)
    assert np.allclose(centroid[:2], [0.0, 0.0], atol=1e-9)

    anchors = [r for n in CFG.pore_constraint_residues for r in find_equivalent_residues(pose, n, CHAINS)]
    pore = np.vstack([_heavy_coords(pose, r) for r in anchors])
    along = (pore - centroid) @ Z
    assert along.max() < 0, "the pore must line the narrow end, below the mid-plane"

    start = _heavy_coords(pose, lig).mean(axis=0)
    assert float((start - centroid) @ Z) == pytest.approx(0.0, abs=1e-6)  # on neither face
    assert docking._ligand_jump(pose, lig) == pose.num_jump()


@pytest.mark.rosetta
def test_interface_energy_is_identical_with_and_without_the_constraints_attached(touching, lig, sf):
    """Spec 7.6 / design 5.3: a restraint left in the score function would make every constrained
    variant look better by roughly a constant, which is the project's worst bug one stage over.

    On the ``touching`` pose, which has a real interface: measured, scoring the restraint as well
    moves the reported energy from +882 to -3e8. On a pose where the ligand touches nothing both
    sides of this identity are a measured 0.0 and it would hold whatever the scoring did.
    """
    add_pore_constraints(touching, lig, CFG.pore_constraint_residues, 5.0, 1.0, 10.0)
    with_cst = interface_dg(touching, lig, sf)
    assert not math.isnan(with_cst) and with_cst != 0.0
    strip_constraints(touching)
    assert interface_dg(touching, lig, sf) == pytest.approx(with_cst, abs=1e-9)


@pytest.mark.rosetta
def test_a_nonzero_constraint_weight_actually_changes_the_total_score(touching, lig, sf):
    """Proves the restraints were applied at all, so the test above is not vacuous."""
    before = sf(touching)
    add_pore_constraints(touching, lig, CFG.pore_constraint_residues, 5.0, 1.0, 10.0)
    assert sf(touching) != pytest.approx(before)


@pytest.mark.rosetta
def test_the_restraint_weight_scales_the_restraint_and_not_the_rest_of_the_score(touching, lig, sf):
    """The weight travels with the restraint, so a scoring path cannot inherit it from a score
    function. Ten times the weight must cost ten times as much restraint energy and nothing else."""
    bare = sf(touching)
    light = touching.clone()
    add_pore_constraints(light, lig, CFG.pore_constraint_residues, 5.0, 1.0, 1.0)
    heavy = touching.clone()
    add_pore_constraints(heavy, lig, CFG.pore_constraint_residues, 5.0, 1.0, 10.0)
    assert sf(heavy) - bare == pytest.approx(10.0 * (sf(light) - bare), rel=1e-6)


@pytest.mark.rosetta
def test_the_pore_restraint_anchors_every_named_residue_in_every_chain(pose, lig):
    """A restraint on chain A alone would dock the ligand to one sixth of the pore."""
    add_pore_constraints(pose, lig, CFG.pore_constraint_residues, 5.0, 1.0, 10.0)
    assert pose.constraint_set().has_constraints()
    anchored = {(c.atom(1).rsd(), c.atom(2).rsd())
                for c in pose.constraint_set().get_all_constraints()}
    assert len(anchored) == len(CFG.pore_constraint_residues) * len(CHAINS)
    assert {pair[1] for pair in anchored} == {lig}
    chains = {pose.pdb_info().chain(pair[0]) for pair in anchored}
    assert chains == set(CHAINS)
    numbers = {pose.pdb_info().number(pair[0]) for pair in anchored}
    assert numbers == set(CFG.pore_constraint_residues)


@pytest.mark.rosetta
def test_an_empty_or_unusable_pore_restraint_is_refused_rather_than_restraining_nothing(pose, lig):
    with pytest.raises(ValueError, match="no anchor residues"):
        add_pore_constraints(pose, lig, [], 5.0, 1.0, 10.0)
    with pytest.raises(ValueError, match="stdev"):
        add_pore_constraints(pose, lig, CFG.pore_constraint_residues, 5.0, 0.0, 10.0)


@pytest.mark.rosetta
def test_stripping_the_restraints_leaves_the_pose_with_none(pose, lig):
    add_pore_constraints(pose, lig, CFG.pore_constraint_residues, 5.0, 1.0, 10.0)
    assert pose.constraint_set().has_constraints()
    strip_constraints(pose)
    assert not pose.constraint_set().has_constraints()


@pytest.mark.rosetta
def test_scoring_the_interface_does_not_strip_the_callers_restraints(touching, lig, sf):
    """If it did, the identity test above would pass for the wrong reason: the restraint would be
    gone by the time the second measurement was taken, rather than unable to contribute."""
    add_pore_constraints(touching, lig, CFG.pore_constraint_residues, 5.0, 1.0, 10.0)
    before = _heavy_coords(touching, lig)
    interface_dg(touching, lig, sf)
    assert touching.constraint_set().has_constraints()
    assert placement_rmsd(_heavy_coords(touching, lig), before) == 0.0


@pytest.mark.rosetta
def test_the_funnel_restraint_holds_the_ligand_in_one_ball_on_the_concave_face(pose, lig):
    centroid, axis, face = docking.pose_pore_frame(pose, CFG, lig)
    add_funnel_constraints(pose, lig, centroid, axis, face, CFG.funnel_radius, 1.0, 10.0)
    constraints = list(pose.constraint_set().get_all_constraints())
    assert len(constraints) == 1
    assert {c.atom(1).rsd() for c in constraints} == {lig}


@pytest.mark.rosetta
def test_a_structure_with_no_concave_face_cannot_be_docked_into_a_funnel(pose, lig):
    """NaN is no data: a structure whose concave face cannot be measured has no funnel, and docking
    it "into the funnel" would restrain the ligand to an arbitrary side of it."""
    centroid, axis, _ = docking.pose_pore_frame(pose, CFG, lig)
    with pytest.raises(ValueError, match="no funnel"):
        add_funnel_constraints(pose, lig, centroid, axis, np.full(3, np.nan),
                               CFG.funnel_radius, 1.0, 10.0)


@pytest.mark.rosetta
def test_the_pose_that_is_scored_carries_no_restraints_in_any_of_the_three_modes(monkeypatch, pose, lig):
    """The strip-before-scoring rule, in all three modes, and the unconstrained mode's whole point.

    Observed at the two seams rather than on the caller's pose: dock_variant works on clones, so the
    caller's pose carries no constraints in any mode and asserting on it would pass whatever the
    modes did. ``sampled`` is what the restraint is for and ``scored`` is what must never see one;
    asserting both makes each non-vacuous, because a harness that could not see a constraint at all
    would fail the sampled half for the two restrained modes.
    """
    sampled, scored = [], []
    real_sample, real_dg = docking._sample, docking.interface_dg

    def spy_sample(trial, *args, **kwargs):
        sampled.append(trial.constraint_set().has_constraints())
        return real_sample(trial, *args, **kwargs)

    def spy_dg(trial, *args, **kwargs):
        scored.append(trial.constraint_set().has_constraints())
        return real_dg(trial, *args, **kwargs)

    monkeypatch.setattr(docking, "_sample", spy_sample)
    monkeypatch.setattr(docking, "interface_dg", spy_dg)
    for mode, restrained in [("pore", True), ("funnel", True), ("unconstrained", False)]:
        sampled.clear()
        scored.clear()
        dock_variant(pose, lig, CFG, PROTOCOL, 2, mode=mode)
        assert sampled == [restrained] * 2, mode
        assert scored == [False] * 2, mode


@pytest.mark.rosetta
def test_unconstrained_mode_attaches_no_constraints_at_all(monkeypatch, pose, lig):
    """The failure this pins: a blind dock that silently inherited the pore restraints would look
    like a successful global search while being pinned to the pore.

    The pose asked is the one actually sampled, for the reason given above: the caller's own pose is
    never constrained in any mode, so asserting on it would pin nothing.
    """
    seen = []
    real_sample = docking._sample

    def spy_sample(trial, *args, **kwargs):
        seen.append(len(list(trial.constraint_set().get_all_constraints())))
        return real_sample(trial, *args, **kwargs)

    monkeypatch.setattr(docking, "_sample", spy_sample)
    dock_variant(pose, lig, CFG, PROTOCOL, 2, mode="unconstrained")
    assert seen == [0, 0]
    seen.clear()
    dock_variant(pose, lig, CFG, PROTOCOL, 1, mode="pore")
    assert seen == [len(CFG.pore_constraint_residues) * len(CHAINS)]  # the harness can count them


@pytest.mark.rosetta
def test_the_unconstrained_mode_searches_a_wider_translation_range(monkeypatch, pose, lig):
    """With nothing pulling the ligand anywhere, the configured 2 A step would report "no site" for
    want of sampling rather than for want of a site."""
    ranges = []
    real_sample = docking._sample

    def spy_sample(trial, jump, translation, *args, **kwargs):
        ranges.append(translation)
        return real_sample(trial, jump, translation, *args, **kwargs)

    monkeypatch.setattr(docking, "_sample", spy_sample)
    dock_variant(pose, lig, CFG, PROTOCOL, 1, mode="pore")
    dock_variant(pose, lig, CFG, PROTOCOL, 1, mode="funnel")
    dock_variant(pose, lig, CFG, PROTOCOL, 1, mode="unconstrained")
    pore, funnel, blind = ranges
    assert pore == funnel == CFG.translation_range
    assert blind > CFG.translation_range


@pytest.mark.rosetta
def test_funnel_mode_puts_the_ligand_on_the_concave_face_not_the_convex_one(pose, lig):
    """The funnel mode's claim, with an oracle independent of the code that found the face.

    The fixture's cone opens along +z by construction, so "the concave face" is +z whatever
    ``concave_face`` says. Asserting the ligand's own +z displacement as well as the reported flag
    catches a face read the wrong way round, which a self-consistent implementation (wrong face used
    both to restrain and to report) would otherwise pass.
    """
    centroid, _, _ = docking.pose_pore_frame(pose, CFG, lig)
    result = dock_variant(pose, lig, CFG, PROTOCOL, 8, mode="funnel")
    assert result.on_concave_face
    assert result.distance_from_axis < CFG.funnel_radius
    docked = _heavy_coords(pose, lig)  # the caller's pose is untouched, so this is the start point
    assert float((docked.mean(axis=0) - centroid) @ Z) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.rosetta
def test_the_pore_mode_and_the_funnel_mode_pull_toward_different_sites(pose, lig):
    """The two modes answer different questions, so on this cone they must not land in one place:
    the pore lines the narrow end below the mid-plane and the funnel opens above it."""
    at_pore = dock_variant(pose, lig, CFG, PROTOCOL, 8, mode="pore")
    in_funnel_mode = dock_variant(pose, lig, CFG, PROTOCOL, 8, mode="funnel")
    assert at_pore.min_distance_to_pore < in_funnel_mode.min_distance_to_pore
    assert not at_pore.on_concave_face and in_funnel_mode.on_concave_face


@pytest.mark.rosetta
def test_more_trajectories_never_find_a_worse_optimum_and_extend_the_same_sampling(pose, lig):
    """The part of design 5.3 item 7 that is true of any input, and deterministically so.

    Trajectory k's seed depends on k and on the protocol alone, so a 25-trajectory run IS the
    2-trajectory run plus 23 more: the longer run extends the sampling rather than replacing it, and
    its optimum therefore cannot be worse. What is NOT asserted here is that the placement spread
    falls with trajectory count: see the comment above ``convergence_rmsd``'s marked test below.
    """
    few = dock_variant(pose, lig, CFG, PROTOCOL, 2)
    many = dock_variant(pose, lig, CFG, PROTOCOL, 25)
    assert few.trajectories == many.trajectories[:2]
    assert many.interface_dg <= few.interface_dg
    assert len(many.trajectories) == 25


@pytest.mark.rosetta
def test_the_convergence_measure_is_taken_over_the_trajectories_that_actually_ran(monkeypatch, pose, lig):
    """``ligand_rmsd`` is ``convergence_rmsd`` of the placements the trajectories produced: not of the
    input pose, not of the kept pose against itself, and not of a subset chosen anywhere else.

    This is what this file asserts about the convergence measure on a real pose, and the brief's
    ``test_more_trajectories_reduce_the_ligand_rmsd_spread`` is deliberately NOT shipped in its
    place. Measured on this fixture: every trajectory's interface energy lands within about 1 REU of
    zero (the cone has no binding site, so "best-scoring" is noise), and across five protocol seeds
    and five definitions of the spread - best half, best quarter, best two, best three, all - the
    25-trajectory spread fell below the 2-trajectory one in 9 of 25 combinations. A fixed-seed
    assertion of that inequality would pass by seed luck, not because the behaviour it names holds.
    The measure's actual content is pinned exactly, and without a licence, by
    ``test_the_convergence_measure_reads_the_best_scoring_trajectories`` and
    ``test_adding_trajectories_that_agree_lowers_the_measure`` above.
    """
    captured = {}
    real = docking.convergence_rmsd

    def spy(placements):
        captured[len(placements)] = [(score, np.array(coords)) for score, coords in placements]
        return real(placements)

    monkeypatch.setattr(docking, "convergence_rmsd", spy)
    few = dock_variant(pose, lig, CFG, PROTOCOL, 2)
    many = dock_variant(pose, lig, CFG, PROTOCOL, 8)
    assert sorted(captured) == [2, 8]
    assert few.ligand_rmsd == pytest.approx(real(captured[2]))
    assert many.ligand_rmsd == pytest.approx(real(captured[8]))
    original = _heavy_coords(pose, lig)
    assert all(placement_rmsd(coords, original) > 0.0 for _, coords in captured[8])
    for (score_few, few_coords), (score_many, many_coords) in zip(captured[2], captured[8]):
        assert score_few == pytest.approx(score_many)
        assert placement_rmsd(few_coords, many_coords) == 0.0


@pytest.mark.rosetta
def test_a_single_trajectory_reports_nan_rmsd_rather_than_zero(pose, lig):
    result = dock_variant(pose, lig, CFG, PROTOCOL, 1)
    assert math.isnan(result.ligand_rmsd)
    assert result.ligand_rmsd != 0.0
    assert len(result.trajectories) == 1 and not math.isnan(result.interface_dg)


@pytest.mark.rosetta
def test_every_trajectory_starts_from_the_input_pose_and_not_from_the_last_result(monkeypatch, pose, lig):
    """Review focus 3: trajectories sharing a pose would collapse the spread between them toward
    zero and make the sampling look converged when it is not."""
    starts = []
    real_sample = docking._sample

    def spy_sample(trial, *args, **kwargs):
        starts.append(_heavy_coords(trial, lig))
        return real_sample(trial, *args, **kwargs)

    monkeypatch.setattr(docking, "_sample", spy_sample)
    result = dock_variant(pose, lig, CFG, PROTOCOL, 4)
    original = _heavy_coords(pose, lig)
    assert len(starts) == 4
    for start in starts:
        assert placement_rmsd(start, original) == 0.0
    # And the trajectories did end somewhere else, so the equality above is not "nothing moved".
    assert result.ligand_rmsd > 0.1


@pytest.mark.rosetta
def test_docking_does_not_modify_the_callers_pose(pose, lig):
    before = _heavy_coords(pose, lig)
    sequence = pose.sequence()
    dock_variant(pose, lig, CFG, PROTOCOL, 2)
    assert placement_rmsd(_heavy_coords(pose, lig), before) == 0.0
    assert pose.sequence() == sequence
    assert not pose.constraint_set().has_constraints()


@pytest.mark.rosetta
def test_the_same_seed_reproduces_the_same_docking(pose, lig):
    first = dock_variant(pose, lig, CFG, PROTOCOL, 3)
    second = dock_variant(pose, lig, CFG, PROTOCOL, 3)
    assert first == second


@pytest.mark.rosetta
def test_a_mode_this_module_does_not_have_is_refused(pose, lig):
    for bad in ("Pore", "blind", ""):
        with pytest.raises(ValueError, match="mode must be one of"):
            dock_variant(pose, lig, CFG, PROTOCOL, 1, mode=bad)


@pytest.mark.rosetta
def test_a_ligand_no_jump_moves_is_refused_rather_than_docked_by_moving_the_protein(pose):
    """Perturbing the wrong jump would move part of the protein and report an interface energy for a
    structure nobody asked about."""
    with pytest.raises(ValueError, match="no fold-tree jump"):
        docking._ligand_jump(pose, 1)


@pytest.mark.rosetta
def test_the_measured_distances_are_the_kept_poses_own(pose, lig):
    """The reported placement must describe the trajectory whose energy was reported, not the input
    pose and not some other trajectory."""
    result = dock_variant(pose, lig, CFG, PROTOCOL, 4, mode="pore")
    assert result.interface_dg == min(result.trajectories)
    assert not math.isnan(result.min_distance_to_pore)
    assert result.min_distance_to_pore >= 0.0
    assert result.contacts >= 0
    start = docking._measure(pose, lig, CFG, docking.pose_pore_frame(pose, CFG, lig))
    assert result.min_distance_to_pore != pytest.approx(start["min_distance_to_pore"])
