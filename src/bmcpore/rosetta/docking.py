"""Dock one ligand into one variant, at the pore, in the funnel, or with no hypothesis imposed.

Stage 09 calls :func:`dock_variant` once per variant per ligand per site. Three things here are
load-bearing, and each has a test that fails if it is removed.

**A restraint is never scored as affinity.** Restraints bias the *search*; they are not part of the
answer. Two independent guards, one each:

* :func:`interface_dg` scores with the constraint terms of the score function set to zero, so an
  attached restraint cannot contribute to a reported interface energy even if one is still there.
* :func:`dock_variant` strips the restraints off the pose before it is scored at all.

Either alone would hide the other's failure, which is why both exist and are tested apart. The bug
they exist to make unrepresentable is the docking analogue of the project's worst one, a stage over:
a restraint left in the score function would make every constrained variant look better by a roughly
constant amount, and the result would be plausible, publishable and entirely artefactual.

**A restraint that is attached must also act.** ref2015 weights the constraint terms at zero, so
attaching a restraint and having it bias the search are two separate facts: without
:func:`sampling_score_function` turning those terms on, every restraint in this module is inert and
the pore and funnel modes degrade silently into the unconstrained mode, with the restraints
correctly attached and correctly stripped throughout. Both facts are tested, separately — that the
sampling score function counts the terms, and that an attached restraint changes where the sampling
ends up.

**The unconstrained mode attaches nothing.** Not a weaker restraint, not the pore restraint with a
wider tolerance: no constraint at all. A blind search that silently inherited the pore restraints
would present as a successful global search while in fact being pinned to the pore. What it does get
is a wider translation range (``_UNCONSTRAINED_TRANSLATION_FACTOR``), because with nothing pulling
the ligand anywhere it has to find a site by sampling.

It does NOT get more trajectories, and that is a decision rather than an omission. The brief notes
that the unconstrained mode needs both. The translation range is a property of the search and
belongs here; the trajectory count is the compute budget, which stage 09's tiers own and size per
tier. A floor applied here would silently multiply the cost of a tier that had already been sized —
a caller asking for 25 and being charged for 100 is the kind of surprise this plan has been paying
for — and it would make the trajectory count depend on the mode, which breaks the prefix property
that ``trajectory_seeds`` and the convergence tests rest on. So the count the caller hands in is the
count that runs, and the mode's need for a larger one is documented for the tier that sets it.

**The trajectories are independent.** Each one re-seeds Rosetta's generators from its own seed and
starts from its own clone of the caller's pose, so trajectory 2 begins where trajectory 1 did and
not where it ended. Sharing the pose would collapse the spread between trajectories toward zero and
make the sampling look converged when it is not. The caller's pose is never modified, exactly as in
:mod:`bmcpore.rosetta.variants`, and the aggregation over trajectories is that module's
(``_run_trials``, ``usable_trials``, ``trial_spread``), not a second implementation of it.

NaN is "no data" and 0.0 is a measured zero, throughout: a trajectory that failed reports NaN and
never 0.0, while a ligand genuinely touching a pore atom reports a real 0.0 distance.

PyRosetta is licensed and is not shipped with bmcpore, so it is imported lazily, inside the
functions that need it; this module imports with no licence present, and everything in it that is
pure numpy is tested without one.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from bmcpore.config import DOCK_MODES
from bmcpore.rosetta.geometry import concave_face, distance_to_axis, in_funnel, pore_axis
from bmcpore.rosetta.protocol import ScoreProtocol
from bmcpore.rosetta.session import init_session
from bmcpore.rosetta.variants import _run_trials, find_equivalent_residues

if TYPE_CHECKING:
    from bmcpore.config import DockingCfg

#: The three questions a docking run can ask; the same set as ``config.DOCK_MODES``.
DockMode = Literal["pore", "funnel", "unconstrained"]

# Rigid-body perturbations per trajectory, and how often the flexible sidechains are repacked inside
# that loop. Both are protocol constants rather than config keys: no regime has asked to vary them,
# and a sampling depth that differed between regimes would make their docking scores incomparable.
# The number of TRAJECTORIES, which is what a stage-09 tier actually buys, is the caller's argument.
_MC_CYCLES = 50
_PACK_INTERVAL = 25

# A protein residue counts as contacting the ligand when any pair of their heavy atoms is within this
# many angstroms. 4.5 A is the usual heavy-atom contact cut-off (a hydrogen bond plus its donor and
# acceptor radii); `contacts` is a descriptive count for reading a pose, never a criterion anything
# downstream decides on.
_CONTACT_DISTANCE = 4.5

# The unconstrained mode's translation range, as a multiple of the configured one. With a restraint,
# 2 A steps explore the restrained neighbourhood; with none, the ligand has to cross the structure to
# find a site at all, and 2 A steps would report "no site" for want of sampling rather than for want
# of a site. It widens the step, not the trajectory count: see the module docstring.
_UNCONSTRAINED_TRANSLATION_FACTOR = 5.0

# The fraction of usable trajectories, best-scoring first, whose placements `ligand_rmsd` averages
# over. Half, rounded up, never fewer than two: the measure is how far apart the best answers of
# independent runs fall, so it has to be a comparison between runs (one run has no spread, which is
# NaN and not 0.0) and it has to be about the answers rather than about the whole sampled cloud.
_CONVERGED_FRACTION = 0.5

# A trajectory's seed is ``protocol.seed * _SEED_STRIDE + index``, reduced modulo _SEED_MODULUS. The
# stride is a different prime from the ddG scan's, so a docking trajectory does not replay the random
# stream of the ddG trial with the same index under the same protocol seed; the modulus keeps the
# result inside the signed 32-bit range Rosetta reads a seed into.
_SEED_STRIDE = 2_000_003
_SEED_MODULUS = 2**31 - 1


@dataclass(frozen=True)
class DockResult:
    """One variant's docking result: the kept trajectory's energy and placement, and every score.

    ``interface_dg`` is the kept (lowest) trajectory's interface energy, in Rosetta energy units,
    scored with no restraint contributing. ``trajectories`` holds every trajectory's interface
    energy, failures included as NaN, so a caller can ask ``usable_trials`` and ``trial_spread``
    about the sampling. The four placement fields describe the kept trajectory's ligand:
    ``min_distance_to_pore`` is the smallest heavy-atom distance between the ligand and the pore
    restraint residues, ``distance_from_axis`` is the ligand centroid's perpendicular distance from
    the pore axis, ``on_concave_face`` says whether that centroid lies past the ring's mid-plane on
    the concave side, and ``contacts`` counts the protein residues of the ring touching the ligand.

    **When no trajectory ran there is no pose to describe, and every placement field says so rather
    than describing one.** The floats are NaN, as everywhere in this project. The two fields that
    cannot hold a NaN are ``None``: an ``int`` 0 would read as a measured zero contacts and a
    ``False`` as a measured convex placement, which is the one reading this project's NaN rule exists
    to forbid.

    **``contacts is None`` is the test for "no pose", not ``interface_dg`` being NaN.** This changed
    when :func:`interface_dg` stopped returning the analyzer's 0.0 sentinel: a NaN energy now means
    "this pose has no interface to score", which is a real placement and not a failed run. Those two
    must not collapse into one signal, because one is a run that produced nothing and the other is a
    measurement -- a ligand 17 A off the axis is an answer about where an unconstrained search goes.
    So the three states are read as:

    =====================  ==================  ===============================================
    ``contacts``           ``interface_dg``    Meaning
    =====================  ==================  ===============================================
    ``None``               NaN                 No trajectory ran. No pose. Nothing is described
    ``0``                  NaN                 A pose, with no protein atom within
                                               ``_CONTACT_DISTANCE``. It left the protein
    ``> 0``                NaN                 A pose, atoms inside the geometric cutoff, and
                                               the analyzer found no interface. The two measures
                                               disagree; a grazing placement
    ``>= 0``               a number            A pose with a scored interface. The ordinary case
    =====================  ==================  ===============================================

    A consumer that reads a placement field must check ``contacts is not None``; one that reads the
    energy must check ``math.isnan(interface_dg)``. They are no longer the same check.
    ``trajectories`` is unaffected and still holds every trajectory's energy with failures as NaN,
    so ``usable_trials`` and ``trial_spread`` answer about the *energies*, which is what they are
    for: a trajectory with no interface contributed no energy and is correctly not counted in a
    spread.
    """

    interface_dg: float
    min_distance_to_pore: float
    distance_from_axis: float
    on_concave_face: bool | None
    ligand_rmsd: float
    contacts: int | None
    trajectories: tuple[float, ...]


# --------------------------------------------------------------------------------------------
# Pure geometry of the measurements and of the funnel restraint. No PyRosetta.
# --------------------------------------------------------------------------------------------

def min_pair_distance(a: np.ndarray, b: np.ndarray) -> float:
    """The smallest distance between any point of ``a`` and any point of ``b``.

    NaN when either side is empty or holds a non-finite coordinate ("no data"); 0.0 when two atoms
    genuinely coincide. A non-finite coordinate is not skipped: this is a minimum over parts of one
    structure, so the missing atom may be the closest one, and dropping it would overstate the gap.
    """
    a = np.asarray(a, dtype=float).reshape(-1, 3)
    b = np.asarray(b, dtype=float).reshape(-1, 3)
    if len(a) == 0 or len(b) == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    return float(np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)).min())


def count_contacts(
    ligand_coords: np.ndarray,
    residue_coords: Sequence[np.ndarray],
    cutoff: float = _CONTACT_DISTANCE,
) -> int:
    """How many entries of ``residue_coords`` have an atom within ``cutoff`` of the ligand.

    Residues, not atom pairs: a count of pairs would rise with the size of the sidechains rather
    than with the number of partners, and would not compare between variants.
    """
    if not cutoff > 0:
        raise ValueError(f"cutoff must be positive to define a contact; got {cutoff}")
    return sum(1 for res in residue_coords if min_pair_distance(ligand_coords, res) <= cutoff)


def placement_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD between two placements of the same ligand, atom by atom, with NO superposition.

    The two placements are compared where they sit in the receptor's frame. Superposing them first
    would erase exactly what is being measured — whether two independent runs put the ligand in the
    same place — and would report the ligand's internal geometry instead, which rigid-body docking
    never changes. Mismatched atom counts are a caller error, not a large RMSD.
    """
    a = np.asarray(a, dtype=float).reshape(-1, 3)
    b = np.asarray(b, dtype=float).reshape(-1, 3)
    if a.shape != b.shape:
        raise ValueError(f"placements have {len(a)} and {len(b)} atoms; they are not the same ligand")
    if len(a) == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    return float(np.sqrt(((a - b) ** 2).sum(axis=1).mean()))


def convergence_rmsd(placements: Sequence[tuple[float, np.ndarray]]) -> float:
    """How far apart the best-scoring trajectories put the ligand: the mean pairwise RMSD among them.

    ``placements`` is ``(score, coords)`` per trajectory, a NaN score marking a trajectory that
    produced no data. The best ``_CONVERGED_FRACTION`` of the usable ones (rounded up, never fewer
    than two) are compared with each other.

    Fewer than two usable trajectories returns NaN, never 0.0: one run cannot disagree with itself,
    and 0.0 would read as a measured perfect convergence. This mirrors
    :func:`bmcpore.rosetta.protocol.trial_spread`, which says the same about a single trial.

    Why the best ones and not all of them: the question is whether independent runs AGREE ON THE
    ANSWER. Averaging over every trajectory would measure the width of the sampled cloud, which gets
    wider with more sampling, so a better-sampled run would score as less converged. It remains a
    statistical claim about one seeded protocol, not a guarantee for every input.
    """
    usable = [(score, coords) for score, coords in placements if not math.isnan(score)]
    if len(usable) < 2:
        return float("nan")
    keep = max(2, math.ceil(_CONVERGED_FRACTION * len(usable)))
    best = [coords for _, coords in sorted(usable, key=lambda p: p[0])[:keep]]
    pairs = [placement_rmsd(best[i], best[j]) for i in range(len(best)) for j in range(i + 1, len(best))]
    return float(np.mean(pairs))


def funnel_ball(
    centroid: np.ndarray, face: np.ndarray, radius: float, offset: float
) -> tuple[np.ndarray, float]:
    """The ``(centre, radius)`` of the ball the funnel restraint holds the ligand inside.

    Centred on the axis, ``offset`` along the concave ``face`` from the ring's mid-plane, with the
    given ``radius``. Both come from the config (``funnel_restraint_radius``,
    ``funnel_restraint_offset``) and neither is derived from ``funnel_radius``.

    What the ball is for: covering the funnel MOUTH above the constriction. It is axis-centred, its
    lowest point clears the ring's mid-plane, and its widest point stays inside the funnel rim.

    It is NOT required to contain the funnel lysine's side-chain tip, and on PduJ it cannot be. An
    axis-centred ball containing 5D6V's K36 NZ (12.08 A out, 4.65 A up, the author's measurement)
    while keeping its lowest point 1.0 A above the mid-plane needs a radius of 21.8 A inside a 20 A
    funnel; even at a bare 0.5 A clearance it needs 19.66 A, which is 98% of the funnel and confines
    the ligand to nothing. The lysine charges the volume the ligand is held in and need not be inside
    the ball; where it falls relative to each regime's ball is a reported property, pinned in
    ``tests/test_config.py``, not a constraint.

    Why configured rather than a fraction of the funnel radius: the mouth's useful extent is a
    property of each structure, and a mechanical fraction gets it wrong in a way that looks fine. Half
    the funnel radius, which this function used to assume, puts a ball of radius 8 centred 8 A up
    PduA's face, which leaves even the near throat point (8.9 out, 5.0 up) 9.39 A away - outside the
    region the funnel mode exists to search.

    **Where each limit is enforced.** This function refuses a non-positive radius and a ball that
    reaches down through the mid-plane (``offset <= radius``). It cannot check the rim: it is never
    given ``funnel_radius``, so it has no rim to check against. That check lives in
    ``add_funnel_constraints``, which has the measured in-funnel extent, and in
    ``config._validate_funnel_ball`` at load time. The previous wording here credited this function
    with both.

    **A sphere is the wrong shape for a funnel, and the configured radius is a managed compromise
    rather than a fit.** A funnel is 13.08 A deep on 3NGK and 14.19 A on 5D6V against 16 and 20 A of
    width, so an axis-centred sphere that reached the rim would stand about twice as tall as the
    funnel is deep and most of it would be solvent above the shell. This code first shipped radius
    11.5 in both regimes, then 12.0 on PduA and 16.0 on PduJ, at which 49% and 63% of the ball's
    volume stood above the shell (at the unrounded depths, as every figure here is) - at which point a "non-binder" verdict could be reporting the
    restraint's geometry rather than the protein, which is a correctness problem and not an
    efficiency one.

    So the radius is sized by criterion: the largest on a 0.5 A grid whose volume above the
    structure's highest in-funnel backbone atom stays under 20%, with the centre as low as the
    mid-plane clearance allows. That gives radius 8.0 at 15.1% on PduA and 9.0 at 17.6% on PduJ (see
    each config's comment for the arithmetic).

    **The residual is real, is not zero, and is a FLOOR rather than the figure itself.** At least
    about 15% of PduA's restraint volume and 18% of PduJ's is solvent - the figures themselves, not a
    fraction, because 15.07% is below a sixth and a tidier bound would be false on the primary regime.
    They are floors because the depth they are measured against is the HIGHEST in-funnel backbone atom
    and the surface dips toward the axis, so the true solvent share is larger than 15.1% and 17.6%.
    Those numbers bound the problem, they do not state it, and the 20% bound should not be tightened
    as though they did. In exchange the ball reaches only half of PduA's
    radial extent and 45% of PduJ's - the outer part of each funnel is outside the free region, so a
    ligand there pays the flat-harmonic penalty rather than being free.

    There is no funnel-depth parameter and should not be: the depth is an input to the derivation
    above, not a control. A cone or a disc would fit the funnel properly; neither can be written with
    point-distance restraints, and the virtual-residue construction that could is rejected below.

    Rejected alternative, and why this is a ball at all: Rosetta's restraints measure the distance
    between two atoms or between an atom and a point, never the distance to a line, so "within R of
    the axis and on the concave side" cannot be written directly. It can be written exactly with a
    virtual residue on the axis plus an atom-pair restraint to it — but inserting a residue shifts
    every pose index, including the ``ligand_resnum`` the caller is holding and the numbering of the
    poses stage 08 cached, so the ball is used instead and its two ends are checked.
    """
    if not radius > 0:
        raise ValueError(f"the funnel restraint's radius must be positive; got {radius}")
    if not offset > radius:
        raise ValueError(
            f"a funnel restraint ball of radius {radius} centred {offset} from the mid-plane reaches "
            f"through it into the constriction; the offset must exceed the radius"
        )
    face = np.asarray(face, dtype=float)
    norm = np.linalg.norm(face)
    if norm == 0:
        raise ValueError("face has zero length, so it names no face of the shell")
    return np.asarray(centroid, dtype=float) + (face / norm) * offset, radius


def trajectory_seeds(protocol: ScoreProtocol, n_trajectories: int) -> tuple[int, ...]:
    """The per-trajectory Rosetta seeds, derived only from ``protocol.seed``.

    Pure, and the whole of the randomness: the same protocol and count reproduce the trajectories,
    a different seed genuinely explores different ones, and no two trajectories of one run share a
    stream.
    """
    if n_trajectories < 1:
        raise ValueError(f"n_trajectories must be at least 1 to dock anything; got {n_trajectories}")
    return tuple(
        (protocol.seed * _SEED_STRIDE + k) % _SEED_MODULUS for k in range(n_trajectories)
    )


# --------------------------------------------------------------------------------------------
# Reading a pose. Needs PyRosetta.
# --------------------------------------------------------------------------------------------

def _residue_coords(pose, resnum: int) -> np.ndarray:
    """The heavy-atom coordinates of one pose residue, ``(N, 3)``.

    Heavy atoms only: hydrogens are placed by the packer and are not what a distance between a
    ligand and a pore is read from.
    """
    residue = pose.residue(resnum)
    return np.array(
        [[residue.xyz(i).x, residue.xyz(i).y, residue.xyz(i).z]
         for i in range(1, residue.natoms() + 1) if not residue.atom_is_hydrogen(i)],
        dtype=float,
    ).reshape(-1, 3)


def _protein_chains(pose, ligand_resnum: int) -> list[str]:
    """The PDB chain letters of the pose's protein residues, in order, excluding the ligand's.

    Read from the pose rather than taken from the config: the axis is a property of the structure in
    hand, and a chain list that disagreed with it would measure a different ring than the one docked.
    """
    info = pose.pdb_info()
    if info is None:
        raise ValueError("the pose carries no PDB numbering, so its chains cannot be identified")
    ligand_chain = info.chain(ligand_resnum)
    seen: list[str] = []
    for i in range(1, pose.total_residue() + 1):
        chain = info.chain(i)
        if pose.residue(i).is_protein() and chain != ligand_chain and chain not in seen:
            seen.append(chain)
    return seen


def _ligand_jump(pose, ligand_resnum: int) -> int:
    """The fold-tree jump that moves the ligand, and only the ligand.

    Found rather than assumed: perturbing the wrong jump would move part of the protein instead and
    report an interface energy for a structure nobody asked about. A ligand that no jump moves is a
    malformed input (the ligand was appended without a new chain, say), and raises.
    """
    tree = pose.fold_tree()
    for jump in range(1, pose.num_jump() + 1):
        if tree.downstream_jump_residue(jump) == ligand_resnum:
            return jump
    raise ValueError(
        f"no fold-tree jump moves residue {ligand_resnum}: the ligand is not a rigid body of its "
        f"own, so rigid-body docking would move something else"
    )


def _backbone_coords(pose, resnum: int) -> np.ndarray:
    """The backbone heavy-atom coordinates of one pose residue, ``(N, 3)``: N, CA, C, O (and OXT).

    What the shell's SURFACE is read from. Sidechains are left out on purpose: see
    :func:`bmcpore.rosetta.geometry.concave_face` — the pore lysine's NZ otherwise sets the near-axis
    surface, and the funnel's geometry would then move with the residue being scanned.
    """
    residue = pose.residue(resnum)
    return np.array(
        [[residue.xyz(i).x, residue.xyz(i).y, residue.xyz(i).z]
         for i in range(1, residue.natoms() + 1)
         if residue.atom_is_backbone(i) and not residue.atom_is_hydrogen(i)],
        dtype=float,
    ).reshape(-1, 3)


def pose_pore_frame(pose, cfg: DockingCfg, ligand_resnum: int):
    """``(centroid, axis, face)`` for this pose: the ring's centre, its axis, and the concave face.

    The axis comes from the chain centroids of every protein chain (:func:`pore_axis` averages the
    rows it is given per chain, so handing it every CA gives it exactly those centroids). The face
    comes from the protein's BACKBONE atoms through :func:`concave_face`, bounded by
    ``cfg.funnel_radius`` so that the surface is measured over the funnel and not over the lateral
    tiling edge. Both choices are that function's requirements, not conveniences; it cannot enforce
    either from coordinates alone, so this is the one place in the pipeline that satisfies them.
    """
    info = pose.pdb_info()
    chains, ca, labels, surface = _protein_chains(pose, ligand_resnum), [], [], []
    for i in range(1, pose.total_residue() + 1):
        if not pose.residue(i).is_protein() or info.chain(i) not in chains:
            continue
        atom = pose.residue(i).xyz("CA")
        ca.append([atom.x, atom.y, atom.z])
        labels.append(info.chain(i))
        surface.append(_backbone_coords(pose, i))
    centroid, axis = pore_axis(np.array(ca, dtype=float), labels)
    return centroid, axis, concave_face(np.vstack(surface), centroid, axis, cfg.funnel_radius)


# --------------------------------------------------------------------------------------------
# Restraints
# --------------------------------------------------------------------------------------------

def _weighted(weight: float, func):
    """``func`` scaled by ``weight``, so a restraint's strength travels with the restraint.

    The alternative is to raise the score function's constraint weight, which would leave the
    strength in an object a scoring path could inherit. Here the sampling score function needs the
    constraint terms at 1.0 and nothing else, and :func:`interface_dg` zeroes them regardless.
    """
    from pyrosetta.rosetta.core.scoring.func import ScalarWeightedFunc  # noqa: PLC0415 - lazy

    return ScalarWeightedFunc(weight, func)


def add_pore_constraints(
    pose,
    ligand_resnum: int,
    residues: Sequence[int],
    distance: float,
    stdev: float,
    weight: float,
) -> None:
    """Restrain the ligand toward ``residues`` (PDB numbering) in every protein chain of ``pose``.

    One harmonic atom-pair restraint per anchor residue per chain, between the residue's CA and the
    ligand's neighbour atom, at ``distance`` with width ``stdev``, the whole set scaled by
    ``weight``. Modifies ``pose`` in place.

    CA and not a sidechain tip, deliberately: the anchors are the scanned positions, so their
    sidechains differ from variant to variant and some substitutions do not have the atom at all
    (K37G has no NZ). A restraint anchored on an atom that exists in some variants and not others
    would silently be a different restraint per variant, and the ddG-style comparison between
    variants would be meaningless. The ligand's neighbour atom for the same reason: every residue
    type has one, so no ligand needs its atoms named here.

    These restraints bias the search only. :func:`dock_variant` strips them before scoring and
    :func:`interface_dg` cannot score them; see the module docstring.
    """
    from pyrosetta.rosetta.core.id import AtomID  # noqa: PLC0415 - lazy: licensed
    from pyrosetta.rosetta.core.scoring.constraints import AtomPairConstraint  # noqa: PLC0415
    from pyrosetta.rosetta.core.scoring.func import HarmonicFunc  # noqa: PLC0415

    if not residues:
        raise ValueError("no anchor residues: a pore restraint with no anchor restrains nothing")
    if not stdev > 0:
        raise ValueError(f"stdev must be positive for a harmonic restraint; got {stdev}")
    ligand_atom = AtomID(pose.residue(ligand_resnum).nbr_atom(), ligand_resnum)
    chains = _protein_chains(pose, ligand_resnum)
    for residue_num in residues:
        for resnum in find_equivalent_residues(pose, residue_num, chains):
            func = _weighted(weight, HarmonicFunc(distance, stdev))
            pose.add_constraint(
                AtomPairConstraint(AtomID(pose.residue(resnum).atom_index("CA"), resnum),
                                   ligand_atom, func)
            )


def add_funnel_constraints(
    pose,
    ligand_resnum: int,
    centroid: np.ndarray,
    axis: np.ndarray,
    face: np.ndarray,
    max_radius: float,
    ball_radius: float,
    ball_offset: float,
    stdev: float,
    weight: float,
) -> None:
    """Hold the ligand inside the funnel on the concave ``face``, and nowhere else.

    One flat-bottomed harmonic coordinate restraint on the ligand's neighbour atom, centred on the
    ball :func:`funnel_ball` returns for ``ball_radius`` and ``ball_offset``: free of charge anywhere
    inside that ball, harmonic at ``stdev`` outside it, the whole thing scaled by ``weight``.
    Modifies ``pose`` in place.

    ``max_radius`` is the funnel's own radius (``funnel_radius``) and restrains nothing: it is what
    the ball is checked against, so a ball that reached outside the funnel is refused here as well as
    at config load. ``ball_radius`` and ``ball_offset`` are the restraint's own region and are
    configured separately — see :func:`funnel_ball` for why they are not a fraction of ``max_radius``.

    ``face`` must be a real direction: a structure with no measurable concave face gives
    :func:`concave_face` NaNs, and docking "into the funnel" of a structure that has none is refused
    here rather than restrained toward an arbitrary side.
    """
    from pyrosetta.rosetta.core.id import AtomID  # noqa: PLC0415 - lazy: licensed
    from pyrosetta.rosetta.core.scoring.constraints import CoordinateConstraint  # noqa: PLC0415
    from pyrosetta.rosetta.core.scoring.func import FlatHarmonicFunc  # noqa: PLC0415
    from pyrosetta.rosetta.numeric import xyzVector_double_t  # noqa: PLC0415

    if not stdev > 0:
        raise ValueError(f"stdev must be positive for a harmonic restraint; got {stdev}")
    centre, radius = funnel_ball(centroid, face, ball_radius, ball_offset)
    if radius > max_radius:
        raise ValueError(
            f"a funnel restraint ball of radius {radius} reaches past the funnel rim at {max_radius}: "
            f"the restraint would be free of charge outside the funnel it claims to search"
        )
    if not in_funnel(centre, centroid, axis, face, max_radius):
        raise ValueError(
            "this structure has no funnel to dock into: the concave face could not be measured "
            "from it (see geometry.concave_face), so there is no face to hold the ligand on"
        )
    func = _weighted(weight, FlatHarmonicFunc(0.0, stdev, radius))
    pose.add_constraint(
        CoordinateConstraint(
            AtomID(pose.residue(ligand_resnum).nbr_atom(), ligand_resnum),
            AtomID(1, 1),  # the reference atom every coordinate restraint is expressed against
            xyzVector_double_t(float(centre[0]), float(centre[1]), float(centre[2])),
            func,
        )
    )


def strip_constraints(pose) -> None:
    """Remove every restraint from ``pose``, so what is scored next is the structure alone."""
    pose.remove_constraints()


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------

def _without_constraints(sfxn):
    """``sfxn`` with every constraint term zeroed, as a copy; the caller's score function is untouched.

    Every score type whose name carries "constraint", not a hand-written list of the two this module
    happens to add: a term added later must not quietly become part of a reported affinity.
    """
    from pyrosetta.rosetta.core.scoring import name_from_score_type  # noqa: PLC0415 - lazy

    free = sfxn.clone()
    for score_type in sfxn.get_nonzero_weighted_scoretypes():
        if "constraint" in name_from_score_type(score_type):
            free.set_weight(score_type, 0.0)
    return free


def interface_dg(pose, ligand_resnum: int, sfxn) -> float:
    """The ligand's interface energy in ``pose``, with no restraint able to contribute to it.

    Scored with ``sfxn``'s constraint terms zeroed (:func:`_without_constraints`), so the number is
    the same whether or not restraints are attached to the pose. That identity is what makes the
    reported affinity an affinity: a restraint left in the score function would make every
    constrained variant look better by roughly the restraint's own energy.

    Reads ``pose``: the interface analysis runs on a copy, so neither the pose's coordinates nor its
    restraints are changed here. Stripping them would be this function hiding a caller's mistake,
    and would make the test that pins this identity vacuous.

    **No interface is NaN, not 0.0.** ``InterfaceAnalyzerMover`` returns an interface energy of
    ``0.0`` when it finds no interface at all, which under this project's rule is "no data" wearing
    the costume of a measurement. Left as 0.0 it is the worst possible value to leave in: an average
    or a selectivity contrast folds "the analyzer found nothing" in as the strongest possible
    non-binding, and the number is plausible, publishable and meaningless. Measured on a real PduA
    hexamer: funnel mode returned ``0.0`` beside a geometric contact count of 2, so the two measures
    disagreed and a reader saw "binds weakly" where nothing had been scored.

    **The criterion is the analyzer's own report, never the returned number.** ``no interface`` is
    ``get_num_interface_residues() == 0`` — what the mover says it found. Testing ``dG == 0.0``
    instead would be the same guess one layer down, and would erase a genuine measured zero if one
    ever occurred; an interface of zero residues cannot have been scored, so there is nothing to
    erase. The two cases are therefore separable at the source, which is the only place they are.

    A NaN here means "this pose has no interface", which is NOT the same as "no pose was found".
    :class:`DockResult` keeps those apart; see its docstring.
    """
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover  # noqa: PLC0415 - lazy

    scored = pose.clone()
    analyzer = InterfaceAnalyzerMover(_ligand_jump(scored, ligand_resnum))
    analyzer.set_scorefunction(_without_constraints(sfxn))
    analyzer.set_compute_packstat(False)
    analyzer.set_compute_interface_sc(False)
    analyzer.set_compute_interface_delta_hbond_unsat(False)
    analyzer.apply(scored)
    if analyzer.get_num_interface_residues() == 0:
        return float("nan")
    return float(analyzer.get_interface_dG())


# --------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------

def _flexible_task(pose, ligand_resnum: int, anchors: Sequence[int], radius: float):
    """Repack-only task for the pore sidechains and the ligand's neighbourhood; nothing else moves.

    Never design: docking a variant must not change its sequence. The ligand is held rigid, which is
    what rigid-body docking assumes of it in the first place.
    """
    from pyrosetta.rosetta.core.pack.task import TaskFactory  # noqa: PLC0415 - lazy: licensed
    from pyrosetta.rosetta.core.pack.task.operation import (  # noqa: PLC0415
        InitializeFromCommandline,
        OperateOnResidueSubset,
        PreventRepackingRLT,
        RestrictToRepackingRLT,
    )
    from pyrosetta.rosetta.core.select.residue_selector import (  # noqa: PLC0415
        NeighborhoodResidueSelector,
        NotResidueSelector,
        OrResidueSelector,
        ResidueIndexSelector,
    )

    pore = ResidueIndexSelector(",".join(str(r) for r in anchors)) if anchors else None
    site = NeighborhoodResidueSelector(ResidueIndexSelector(str(ligand_resnum)), radius, False)
    flexible = OrResidueSelector(pore, site) if pore is not None else site
    tf = TaskFactory()
    tf.push_back(InitializeFromCommandline())
    tf.push_back(OperateOnResidueSubset(RestrictToRepackingRLT(), flexible))
    tf.push_back(OperateOnResidueSubset(PreventRepackingRLT(), NotResidueSelector(flexible)))
    return tf


def _sample(pose, jump: int, translation: float, cfg: DockingCfg, sfxn, packer) -> None:
    """Monte Carlo rigid-body search of the ligand, in place, keeping the lowest-scoring pose found.

    ``sfxn`` is the sampling score function, with the constraint terms on: this is where a restraint
    is allowed to matter. ``translation`` is passed in rather than read from ``cfg`` because the
    unconstrained mode widens it.
    """
    from pyrosetta.rosetta.protocols.moves import MonteCarlo  # noqa: PLC0415 - lazy: licensed
    from pyrosetta.rosetta.protocols.rigid import RigidBodyPerturbMover  # noqa: PLC0415

    perturb = RigidBodyPerturbMover(jump, cfg.rotation_range, translation)
    mc = MonteCarlo(pose, sfxn, cfg.mc_kt)
    for cycle in range(1, _MC_CYCLES + 1):
        perturb.apply(pose)
        if cycle % _PACK_INTERVAL == 0:
            packer.apply(pose)
        mc.boltzmann(pose)
    mc.recover_low(pose)


def _attach_restraints(pose, ligand_resnum: int, cfg: DockingCfg, mode: DockMode, frame) -> None:
    """Attach the restraints ``mode`` calls for, and nothing else.

    The one place the three modes differ in what the pose carries: ``pore`` gets the atom-pair
    restraints toward the anchor residues, ``funnel`` the coordinate restraint into the funnel, and
    ``unconstrained`` gets nothing whatever — no fall-through to the pore case, which is the failure
    this is written to make impossible.
    """
    centroid, axis, face = frame
    if mode == "pore":
        add_pore_constraints(pose, ligand_resnum, cfg.pore_constraint_residues,
                             cfg.constraint_distance, cfg.constraint_stdev, cfg.constraint_weight)
    elif mode == "funnel":
        add_funnel_constraints(pose, ligand_resnum, centroid, axis, face, cfg.funnel_radius,
                               cfg.funnel_restraint_radius, cfg.funnel_restraint_offset,
                               cfg.constraint_stdev, cfg.constraint_weight)


def _measure(pose, ligand_resnum: int, cfg: DockingCfg, frame) -> dict:
    """The placement fields of :class:`DockResult`, read off one scored pose."""
    centroid, axis, face = frame
    ligand = _residue_coords(pose, ligand_resnum)
    chains = _protein_chains(pose, ligand_resnum)
    anchors = [r for num in cfg.pore_constraint_residues
               for r in find_equivalent_residues(pose, num, chains)]
    pore = np.vstack([_residue_coords(pose, r) for r in anchors]) if anchors else np.empty((0, 3))
    info = pose.pdb_info()
    # The ring's own protein residues, by the same rule `_protein_chains` uses: a water or an ion
    # that happens to sit near the ligand is not a contact with the protein, and counting it would
    # make `contacts` depend on how the structure was solvated.
    others = [_residue_coords(pose, i) for i in range(1, pose.total_residue() + 1)
              if i != ligand_resnum and pose.residue(i).is_protein() and info.chain(i) in chains]
    offset = ligand.mean(axis=0) - centroid
    return {
        "min_distance_to_pore": min_pair_distance(ligand, pore),
        "distance_from_axis": distance_to_axis(ligand.mean(axis=0), centroid, axis),
        # The side of the ring the ligand sits on, from the structure-derived face. NaN face (no
        # measurable concave face) is not "on the convex side": it is not on the concave one either.
        "on_concave_face": bool(np.isfinite(face).all() and float(offset @ face) > 0),
        "contacts": count_contacts(ligand, others),
    }


def dock_variant(
    pose,
    ligand_resnum: int,
    cfg: DockingCfg,
    protocol: ScoreProtocol,
    n_trajectories: int,
    mode: DockMode = "pore",
) -> DockResult:
    """Dock the ligand at residue ``ligand_resnum`` into ``pose``, ``n_trajectories`` times.

    ``mode`` chooses the question (see :data:`DockMode` and design 5.3). The lowest interface energy
    found is the result; every trajectory's energy is reported in ``trajectories``, so the caller can
    see how many produced data and how far apart they were.

    ``pose`` is read, never modified: each trajectory works on its own clone of it, which is also
    what makes the trajectories independent of each other. A trajectory that raises is not caught
    here — a failed trajectory is a Rosetta failure worth seeing, not a NaN to average over — but a
    trajectory whose interface energy comes back NaN is carried through as "no data" and leaves the
    rest of the sampling intact.
    """
    import pyrosetta  # noqa: PLC0415 - lazy on purpose: the module must import without a licence

    if mode not in DOCK_MODES:
        raise ValueError(f"mode must be one of {list(DOCK_MODES)}; got {mode!r}")
    init_session(protocol)
    seeds = trajectory_seeds(protocol, n_trajectories)
    frame = pose_pore_frame(pose, cfg, ligand_resnum)
    jump = _ligand_jump(pose, ligand_resnum)
    chains = _protein_chains(pose, ligand_resnum)
    anchors = [r for num in cfg.pore_constraint_residues
               for r in find_equivalent_residues(pose, num, chains)]
    sampling_sfxn = sampling_score_function(protocol)
    packer = _packer(sampling_sfxn, pose, ligand_resnum, anchors, protocol.repack_radius)
    translation = cfg.translation_range * (
        _UNCONSTRAINED_TRANSLATION_FACTOR if mode == "unconstrained" else 1.0
    )
    placements: list[tuple[float, np.ndarray]] = []
    # The FIRST trajectory's pose, and only it: the fallback below reads nothing else, and holding
    # every trajectory's pose would pin 100 copies of a 535-residue hexamer in memory at primary
    # depth, 500 at the `wide` tier's.
    first_pose: list = []
    kept: dict = {}

    def one_trajectory(seed):
        pyrosetta.rosetta.basic.random.init_random_generators(seed, "mt19937")
        trial = pose.clone()
        _attach_restraints(trial, ligand_resnum, cfg, mode, frame)
        _sample(trial, jump, translation, cfg, sampling_sfxn, packer)
        # Before scoring, not after: the restraint biased the search and has no part in the answer.
        strip_constraints(trial)
        # Recorded before the scoring, because a pose that scores no interface is still a pose, and
        # where the search left the ligand is the finding in exactly that case.
        if not first_pose:
            first_pose.append(trial)
        dg = interface_dg(trial, ligand_resnum, sampling_sfxn)
        placements.append((dg, _residue_coords(trial, ligand_resnum)))
        # The middle value is what is kept and compared; the third is the fa_rep slot of the shared
        # aggregation, which docking does not report, so it is "no data" rather than a stand-in zero.
        return trial, dg, float("nan")

    score = _run_trials(seeds, one_trajectory, lambda best: kept.update(_measure(best, ligand_resnum, cfg, frame)))
    if not kept and first_pose:
        # Every trajectory ran and produced a pose, but none produced an interface energy: the
        # ligand ended up somewhere with nothing to score, which is the funnel ball's solvent part
        # or an unconstrained search that found no site. The placement IS the result here -- 17 A
        # off the axis is an answer, and dropping it to describe nothing would lose the only thing
        # the run established. The energy stays NaN; `kept` only ever holds the placement.
        #
        # The FIRST trajectory in seed order, and deliberately not a "best": with no interface
        # energy anywhere there is nothing to rank by, and inventing a ranking -- nearest the pore,
        # lowest total pose energy -- would be this function making up a criterion, the second
        # dominated by the six protein chains rather than the ligand. Seed order is deterministic,
        # so the choice is at least reproducible.
        #
        # **No agreement signal is available in this state, and that is a known absence.**
        # `ligand_rmsd` cannot supply one: `convergence_rmsd` ranks placements by interface energy
        # and drops those without one, so with no trajectory scoring it has fewer than two usable
        # placements and returns NaN by its own rule -- always, here. So a reader cannot tell this
        # one described placement from a consensus of all of them, and must not read it as one. An
        # agreement measure over unscored placements would need `convergence_rmsd` to rank by
        # something other than energy, which is a design change and is parked for the stage 10-11
        # plan rather than taken here. The NaN is pinned by a test so the absence stays visible.
        kept.update(_measure(first_pose[0], ligand_resnum, cfg, frame))
    # No trajectory ran at all: there is no pose, so nothing is described. None, not 0 and not
    # False, for the two fields that cannot carry a NaN; see DockResult.
    #
    # RETIRED IN PLACE, not a live path. `trajectory_seeds` refuses a count below 1, and a
    # trajectory that runs always leaves a pose in `first_pose`, so after the branch above `kept` is
    # never empty and this fallback is unreachable through `dock_variant`. It was already
    # unreachable before `interface_dg` learned to return NaN -- the analyzer's 0.0 meant no
    # trajectory ever reported "no number" -- and only a monkeypatched `interface_dg` ever reached
    # it. It is kept rather than deleted because the no-pose state is part of DockResult's declared
    # contract and the two Optional fields exist for it; a caller constructing a DockResult by hand,
    # as the tests do, still has that state to represent. Written down here so it does not read as a
    # path that can still fire.
    no_data = {"min_distance_to_pore": float("nan"), "distance_from_axis": float("nan"),
               "on_concave_face": None, "contacts": None}
    return DockResult(
        interface_dg=score.total,
        ligand_rmsd=convergence_rmsd(placements),
        trajectories=score.trials,
        **(kept or no_data),
    )


#: The constraint terms the sampling score function must count for a restraint to do anything.
CONSTRAINT_TERMS = ("atom_pair_constraint", "coordinate_constraint")


def sampling_score_function(protocol: ScoreProtocol):
    """The score function the Monte Carlo search is run under: ``protocol``'s, with the constraint
    terms counted at weight 1.0.

    **Without the enabling step a restraint is inert, not weaker.** ref2015 weights
    ``atom_pair_constraint`` and ``coordinate_constraint`` at ZERO, so an attached restraint would
    contribute nothing to the Metropolis criterion and all three modes would sample identically: the
    pore and funnel modes would silently become the unconstrained mode, with every restraint
    correctly attached, correctly stripped, and correctly powerless. Attaching a restraint and
    counting it are two separate facts and are tested separately — that the weights are non-zero
    here, and that an attached restraint changes where the sampling ends up.

    1.0 is "count it", not a knob: a restraint's strength is carried by the restraint itself (see
    :func:`_weighted`), so the weight here never varies.

    This is the SAMPLING score function. :func:`interface_dg` scores with a copy of whatever it is
    handed whose constraint terms are zeroed, so turning them on here cannot reach a reported energy.
    """
    import pyrosetta  # noqa: PLC0415 - lazy on purpose: the module must import without a licence
    from pyrosetta.rosetta.core.scoring import score_type_from_name  # noqa: PLC0415

    sfxn = pyrosetta.create_score_function(protocol.score_function)
    for name in CONSTRAINT_TERMS:
        sfxn.set_weight(score_type_from_name(name), 1.0)
    return sfxn


def _packer(sfxn, pose, ligand_resnum: int, anchors: Sequence[int], radius: float):
    """The repack mover the Monte Carlo loop applies to the flexible sidechains."""
    from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover  # noqa: PLC0415

    packer = PackRotamersMover(sfxn)
    packer.task_factory(_flexible_task(pose, ligand_resnum, anchors, radius))
    return packer
