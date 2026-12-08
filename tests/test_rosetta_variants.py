"""One scoring function for the baseline and the mutant.

Two kinds of test live here. The pure ones need no PyRosetta: ddG's sign convention and its NaN
behaviour, the seed derivation, the residue lookup (which reads PDB numbering and nothing else),
and the fact that the module imports without a licence. The rest are marked ``rosetta``: they run
a real packing protocol and are deselected by default, because PyRosetta is licensed and is not
installed everywhere (see ``docs/testing.md``).

The fixture assembly is built in memory, not read from a committed structure: no PDB file is
committed here, and the real prepared assembly is stage 06's output. It is a six-fold ring of
identical ideal helices with PDB numbering 1..94 in chains A..F, so residue 40 is serine in every
chain exactly as it is in PduA, and residue 999 exists nowhere. It is a substrate for the
machinery, not a model of the hexamer; no number measured from it means anything biologically.
"""
import dataclasses
import importlib
import math
import sys
from types import SimpleNamespace

import pytest

import bmcpore.rosetta.variants as variants
from bmcpore.rosetta.protocol import ScoreProtocol, VariantScore
from bmcpore.rosetta.variants import (
    PositionNotFound,
    ddg,
    find_equivalent_residues,
    score_variant,
)

CHAINS = ["A", "B", "C", "D", "E", "F"]

# PduA's 94 residues: position 37 is K and position 40 is S, as in configs/pdua.yaml's
# pore_positions. Taken from the reference record in inputs/pdua/homologs.fasta.
PDUA = "MQQEALGMVETKGLTAAIEAADAMVKSANVMLVGYEKIGSGLVTVIVRGDVGAVKAATDAGAAAARNVGEVKAVHVIPRPHTDVEKILPKGISQ"

# One protocol for every test that goes through ``score_variant``: ``init_session`` refuses a
# second, unequal protocol in the same process, which is the point of it. ``repack_radius`` is the
# shipped 10.0 (configs/pdua.yaml); fewer trials than the shipped 20, so the file stays quick.
#
# The radius is not a free choice. At 6.0 on this fixture the packing problem is small enough that
# the packer reaches the same optimum from every seed: every trial of every seed comes out
# byte-identical, and the tests for reproducibility and for keeping the minimum trial both pass
# whatever the code does. The protocol has to be run where it has something to explore for its
# tests to mean anything.
#
# ``backbone_minimization`` is False here, the non-default value; the True branch is exercised
# below by calling the relaxation directly, which does not touch the session.
PROTOCOL = ScoreProtocol(
    score_function="ref2015",
    repack_radius=10.0,
    n_trials=4,
    backbone_minimization=False,
    clash_fa_rep_fraction=0.5,
    seed=2026,
)


# --------------------------------------------------------------------------------------------
# Pure: no PyRosetta, no marker.
# --------------------------------------------------------------------------------------------

def test_importing_the_module_does_not_require_pyrosetta(monkeypatch):
    """PyRosetta is licensed and absent on CI, so every import of it must be inside a function."""
    saved = dict(vars(variants))
    monkeypatch.setitem(sys.modules, "pyrosetta", None)  # makes `import pyrosetta` raise
    try:
        importlib.reload(variants)  # must not raise
    finally:
        # reload rebinds this module's names; put the originals back so the imports at the top of
        # this file still refer to what the rest of the tests exercise.
        vars(variants).update(saved)


def test_a_destabilising_mutation_gives_a_positive_ddg():
    """The sign convention, which every downstream reading of a ddG depends on.

    Constructed scores, so this pins the convention itself rather than any protocol's output.
    """
    baseline = VariantScore(total=-120.0, fa_rep=10.0, trials=(-120.0, -119.0))
    worse = VariantScore(total=-112.5, fa_rep=18.0, trials=(-112.5, -111.0))
    better = VariantScore(total=-124.0, fa_rep=9.0, trials=(-124.0, -123.0))
    assert ddg(baseline, worse) == pytest.approx(7.5)
    assert ddg(baseline, worse) > 0
    assert ddg(baseline, better) == pytest.approx(-4.0)
    assert ddg(baseline, better) < 0


def test_ddg_of_a_score_against_itself_is_zero():
    s = VariantScore(total=-120.0, fa_rep=10.0, trials=(-120.0,))
    assert ddg(s, s) == 0.0


@pytest.mark.parametrize("bad_total,good_total", [(float("nan"), -120.0), (-120.0, float("nan"))])
def test_ddg_is_nan_when_either_total_is_no_data(bad_total, good_total):
    """NaN means no data: an unmeasured ddG must not read as a measured neutral substitution."""
    bad = VariantScore(total=bad_total, fa_rep=float("nan"), trials=(bad_total,))
    good = VariantScore(total=good_total, fa_rep=10.0, trials=(good_total,))
    assert math.isnan(ddg(bad, good))
    assert math.isnan(ddg(good, bad))
    assert ddg(bad, good) != 0.0


def test_the_trial_seeds_come_from_the_protocol_seed_and_nothing_else():
    a = variants._trial_seeds(PROTOCOL)
    assert len(a) == PROTOCOL.n_trials
    assert len(set(a)) == PROTOCOL.n_trials  # each trial is an independent stream
    assert a == variants._trial_seeds(dataclasses.replace(PROTOCOL))  # equal, distinct object
    assert a != variants._trial_seeds(dataclasses.replace(PROTOCOL, seed=7))
    assert all(0 <= s < 2**31 - 1 for s in a)  # Rosetta reads the seed into a signed 32-bit int


def test_a_protocol_with_no_trials_is_refused_rather_than_scoring_nothing():
    with pytest.raises(ValueError, match="n_trials"):
        variants._trial_seeds(dataclasses.replace(PROTOCOL, n_trials=0))


def test_an_amino_acid_that_is_not_canonical_is_refused():
    with pytest.raises(ValueError, match="canonical"):
        score_variant(object(), 40, "X", CHAINS, PROTOCOL)


class _NumberedPose:
    """Just enough pose for the pure paths: PDB chain letters and residue numbers, 1..n per chain.

    ``find_equivalent_residues`` reads nothing else off a pose, which is why it can be tested with
    no licence at all. Everything that touches coordinates or energies is marked ``rosetta``.
    """

    def __init__(self, chains, n_residues):
        self._chain = [ch for ch in chains for _ in range(n_residues)]
        self._number = [i for _ in chains for i in range(1, n_residues + 1)]

    def total_residue(self):
        return len(self._chain)

    def pdb_info(self):
        return self

    def chain(self, i):
        return self._chain[i - 1]

    def number(self, i):
        return self._number[i - 1]


def test_the_residues_come_back_in_the_order_the_chains_were_asked_for():
    pose = _NumberedPose("ABC", 10)
    assert find_equivalent_residues(pose, 4, ["A", "B", "C"]) == [4, 14, 24]
    assert find_equivalent_residues(pose, 4, ["C", "A"]) == [24, 4]  # not pose order


def test_a_pose_with_no_pdb_numbering_is_refused_rather_than_guessed_at():
    class Unnumbered:
        def pdb_info(self):
            return None

    with pytest.raises(PositionNotFound, match="40"):
        find_equivalent_residues(Unnumbered(), 40, CHAINS)


def test_an_empty_chain_set_is_refused():
    with pytest.raises(ValueError, match="chains is empty"):
        find_equivalent_residues(_NumberedPose("ABC", 10), 4, [])


def test_scoring_initialises_the_session_with_the_protocol_it_is_about_to_use(monkeypatch):
    """Without this a caller could score against whatever seed some earlier call happened to set."""
    seen = []
    monkeypatch.setattr(variants, "init_session", seen.append)
    monkeypatch.setattr(
        variants, "_run_protocol",
        lambda **kwargs: VariantScore(total=0.0, fa_rep=0.0, trials=(0.0,)),
    )
    score_variant(_NumberedPose("AB", 10), 4, "Q", ["A", "B"], PROTOCOL)
    assert len(seen) == 1 and seen[0] is PROTOCOL


# --------------------------------------------------------------------------------------------
# Needs PyRosetta.
# --------------------------------------------------------------------------------------------

def _xyz_checksum(pose) -> float:
    """A coordinate fingerprint, so "unchanged" means more than "the sequence is unchanged"."""
    total = 0.0
    for i in range(1, pose.total_residue() + 1):
        v = pose.residue(i).xyz("CA")
        total += v.x + 2.0 * v.y + 3.0 * v.z
    return total


@pytest.fixture(scope="module")
def pose():
    """A six-chain ring of identical pre-relaxed ideal helices, numbered 1..94 in chains A..F."""
    import pyrosetta
    from pyrosetta.rosetta.core.id import AtomID
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import RestrictToRepacking
    from pyrosetta.rosetta.core.pose import PDBInfo, append_pose_to_pose
    from pyrosetta.rosetta.numeric import xyzVector_double_t
    from pyrosetta.rosetta.protocols.minimization_packing import MinMover, PackRotamersMover

    from bmcpore.rosetta.session import init_session

    init_session(PROTOCOL)
    sfxn = pyrosetta.create_score_function(PROTOCOL.score_function)

    chain = pyrosetta.pose_from_sequence(PDUA)
    for i in range(1, chain.total_residue() + 1):
        chain.set_phi(i, -57.0)
        chain.set_psi(i, -47.0)
        chain.set_omega(i, 180.0)
    # An ideal helix straight out of pose_from_sequence has every sidechain in a default rotamer
    # and scores in the tens of thousands. Repack and minimise once so the fixture is not pure
    # clash; it is still a made-up structure.
    tf = TaskFactory()
    tf.push_back(RestrictToRepacking())
    packer = PackRotamersMover(sfxn)
    packer.task_factory(tf)
    packer.apply(chain)
    mm = MoveMap()
    mm.set_chi(True)
    MinMover(mm, sfxn, "lbfgs_armijo_nonmonotone", 0.01, True).apply(chain)

    ring_radius = 20.0
    assembly = pyrosetta.Pose()
    for k in range(len(CHAINS)):
        copy = pyrosetta.Pose(chain)
        dx = ring_radius * math.cos(k * math.pi / 3)
        dy = ring_radius * math.sin(k * math.pi / 3)
        for i in range(1, copy.total_residue() + 1):
            for a in range(1, copy.residue(i).natoms() + 1):
                v = copy.residue(i).xyz(a)
                copy.set_xyz(AtomID(a, i), xyzVector_double_t(v.x + dx, v.y + dy, v.z))
        append_pose_to_pose(assembly, copy, True)

    info = PDBInfo(assembly)
    index = 0
    for ch in CHAINS:
        for number in range(1, len(PDUA) + 1):
            index += 1
            info.chain(index, ch)
            info.number(index, number)
    info.obsolete(False)
    assembly.pdb_info(info)
    assert assembly.total_residue() == len(CHAINS) * len(PDUA)
    return assembly


@pytest.mark.rosetta
def test_the_fixture_is_the_assembly_the_tests_assume(pose):
    """Guards every test below: they would be meaningless on a pose numbered differently."""
    resnums = find_equivalent_residues(pose, 40, CHAINS)
    assert len(resnums) == len(CHAINS)
    assert [pose.pdb_info().chain(r) for r in resnums] == CHAINS
    assert [pose.residue(r).name1() for r in resnums] == ["S"] * len(CHAINS)
    assert pose.residue(find_equivalent_residues(pose, 37, CHAINS)[0]).name1() == "K"


@pytest.mark.rosetta
def test_a_variant_scored_against_itself_has_zero_ddg(pose):
    wt = pose.residue(find_equivalent_residues(pose, 40, CHAINS)[0]).name1()
    s = score_variant(pose, 40, wt, CHAINS, PROTOCOL)
    assert ddg(s, s) == 0.0
    assert len(s.trials) == PROTOCOL.n_trials


@pytest.mark.rosetta
def test_the_wild_type_baseline_and_a_mutant_come_from_the_same_call(monkeypatch, pose):
    calls = []

    def recording(**kwargs):
        calls.append(SimpleNamespace(**kwargs))
        return VariantScore(total=0.0, fa_rep=0.0, trials=(0.0,))

    monkeypatch.setattr(variants, "_run_protocol", recording)
    score_variant(pose, 40, "S", CHAINS, PROTOCOL)  # baseline: S is wild type at 40
    score_variant(pose, 40, "Q", CHAINS, PROTOCOL)
    assert len(calls) == 2
    assert calls[0].protocol is calls[1].protocol is PROTOCOL  # the object, not an equal copy
    assert calls[0].radius == calls[1].radius == PROTOCOL.repack_radius
    assert calls[0].chains == calls[1].chains == CHAINS
    assert calls[0].resnums == calls[1].resnums
    assert (calls[0].target_aa, calls[1].target_aa) == ("S", "Q")  # the only difference


@pytest.mark.rosetta
def test_a_position_absent_from_the_structure_raises_naming_it(pose):
    with pytest.raises(PositionNotFound, match="999"):
        score_variant(pose, 999, "A", CHAINS, PROTOCOL)


@pytest.mark.rosetta
def test_a_position_missing_from_only_one_chain_names_that_chain(pose):
    """The failure must name the chain, not just the position: a subset is never scanned."""
    with pytest.raises(PositionNotFound, match="chain\\(s\\) Z") as e:
        find_equivalent_residues(pose, 40, [*CHAINS, "Z"])
    assert "40" in str(e.value)


@pytest.mark.rosetta
def test_all_equivalent_chains_are_mutated_not_only_the_first(monkeypatch, pose):
    """The behaviour the name claims: after the call every equivalent position holds the target.

    Observed through the relaxation seam, because ``score_variant`` works on copies and returns
    only a score. Catches a protocol that mutated ``resnums[:1]`` and repacked the rest.
    """
    real = variants._pack_and_minimize
    seen = []

    def spy(trial, resnums, target_aa, *args, **kwargs):
        real(trial, resnums, target_aa, *args, **kwargs)
        seen.append(([pose.pdb_info().chain(r) for r in resnums],
                     [trial.residue(r).name1() for r in resnums]))

    monkeypatch.setattr(variants, "_pack_and_minimize", spy)
    score_variant(pose, 40, "Q", CHAINS, PROTOCOL)

    assert len(seen) == PROTOCOL.n_trials
    for chains_seen, residues_seen in seen:
        assert chains_seen == CHAINS  # one mutation per equivalent chain, not six in chain A
        assert residues_seen == ["Q"] * len(CHAINS)


@pytest.mark.rosetta
def test_score_variant_leaves_the_callers_pose_untouched(pose):
    """Poses are mutable and packing mutates in place; a stage loops over positions with one pose.

    Sequence and coordinates both, so a repack that left the sequence alone is caught too.
    """
    before_seq, before_xyz = pose.sequence(), _xyz_checksum(pose)
    find_equivalent_residues(pose, 40, CHAINS)  # reads only; asserted here so it stays that way
    score_variant(pose, 40, "W", CHAINS, PROTOCOL)
    assert pose.sequence() == before_seq
    assert _xyz_checksum(pose) == before_xyz
    assert [pose.residue(r).name1() for r in find_equivalent_residues(pose, 40, CHAINS)] == \
        ["S"] * len(CHAINS)


@pytest.mark.rosetta
def test_the_kept_total_is_the_lowest_trial_and_every_trial_is_reported(pose):
    """``trial_spread`` reads the whole tuple and the ddG reads the minimum, so pin both.

    Four substitutions, because a single one could have its lowest trial last by chance and then
    "the kept total" and "the last trial" would be indistinguishable.
    """
    scores = [score_variant(pose, 40, aa, CHAINS, PROTOCOL) for aa in ("Q", "W", "E", "K")]
    assert all(len(s.trials) == PROTOCOL.n_trials for s in scores)
    assert all(s.total == min(s.trials) for s in scores)
    assert any(min(s.trials) < max(s.trials) for s in scores), "no trial varied: nothing is pinned"
    assert any(s.total != s.trials[-1] for s in scores)


@pytest.mark.rosetta
def test_the_same_seed_gives_the_same_score(pose):
    first = score_variant(pose, 40, "Q", CHAINS, PROTOCOL)
    second = score_variant(pose, 40, "Q", CHAINS, PROTOCOL)
    assert first.total == second.total
    assert first.trials == second.trials  # the whole trajectory, not just the kept minimum


@pytest.mark.rosetta
def test_a_different_seed_gives_a_different_trial_sequence(pose):
    """Without this the test above would pass on a protocol whose seed did nothing at all.

    Two facts about this test are findings worth recording rather than hiding.

    First, ``_run_protocol`` is called directly rather than through ``score_variant``, because
    ``init_session`` refuses a second, unequal protocol in one process by design: PyRosetta's seed
    cannot be changed in a live process, so a reseeded protocol cannot reach ``score_variant``.

    Second, several alternative seeds are tried rather than one. The differences a seed makes are
    small (the packing problem is only a shell around six positions) and a single alternative could
    coincide with the base seed on some build without the seed having stopped working.
    """
    resnums = find_equivalent_residues(pose, 40, CHAINS)

    def run(seed):
        p = dataclasses.replace(PROTOCOL, seed=seed)
        return variants._run_protocol(
            pose=pose, resnums=resnums, target_aa="Q", radius=p.repack_radius,
            chains=CHAINS, protocol=p,
        ).trials

    base = run(PROTOCOL.seed)
    assert run(PROTOCOL.seed) == base
    others = {s: run(s) for s in (7, 31337, 99991)}
    assert all(run(s) == trials for s, trials in others.items())  # each reproduces itself
    assert any(trials != base for trials in others.values())


@pytest.mark.rosetta
def test_backbone_minimization_moves_the_backbone_only_when_it_is_asked_to(pose):
    """The flag's non-default value (False) is what this file's protocol uses; pin both branches.

    Checked on the torsions rather than on the total, because freeing the backbone of a shell
    inside a fixed structure can raise the total as easily as lower it: strain accumulates at the
    shell boundary, so "the better score wins" is not a property this flag has.
    """
    import pyrosetta

    resnums = find_equivalent_residues(pose, 40, CHAINS)
    sfxn = pyrosetta.create_score_function(PROTOCOL.score_function)
    inside, outside = resnums[0], 1  # residue 1 of chain A, ~40 residues along the helix

    def run(backbone):
        p = dataclasses.replace(PROTOCOL, backbone_minimization=backbone)
        trial = pose.clone()
        pyrosetta.rosetta.basic.random.init_random_generators(
            variants._trial_seeds(p)[0], "mt19937")
        variants._pack_and_minimize(trial, resnums, "Q", p.repack_radius, p, sfxn)
        return trial

    fixed, free = run(False), run(True)
    assert fixed.phi(inside) == pose.phi(inside)  # packing alone never moves the backbone
    assert fixed.psi(inside) == pose.psi(inside)
    assert free.phi(inside) != pose.phi(inside)
    assert free.phi(outside) == pose.phi(outside)  # and only inside the shell


@pytest.mark.rosetta
def test_a_chain_count_that_disagrees_with_the_residues_is_refused(pose):
    resnums = find_equivalent_residues(pose, 40, CHAINS)
    with pytest.raises(ValueError, match="asymmetrically"):
        variants._run_protocol(
            pose=pose, resnums=resnums, target_aa="Q", radius=PROTOCOL.repack_radius,
            chains=CHAINS[:2], protocol=PROTOCOL,
        )


@pytest.mark.rosetta
def test_fa_rep_is_the_weighted_term_of_the_trial_that_was_kept(pose):
    """``classify_clash`` compares fa_rep with the total, so the two must be on one scale.

    The trials are reproduced here from the protocol's own seeds and scored with the primitives,
    independently of how ``_run_protocol`` picks and reports them.
    """
    import pyrosetta
    from pyrosetta.rosetta.core.scoring import ScoreType

    s = score_variant(pose, 40, "W", CHAINS, PROTOCOL)

    resnums = find_equivalent_residues(pose, 40, CHAINS)
    sfxn = pyrosetta.create_score_function(PROTOCOL.score_function)
    weight = sfxn.get_weight(ScoreType.fa_rep)
    assert weight != 1.0, "with a unit weight this test could not tell weighted from unweighted"
    kept = None
    for seed in variants._trial_seeds(PROTOCOL):
        pyrosetta.rosetta.basic.random.init_random_generators(seed, "mt19937")
        trial = pose.clone()
        variants._pack_and_minimize(trial, resnums, "W", PROTOCOL.repack_radius, PROTOCOL, sfxn)
        total = sfxn(trial)
        if kept is None or total < kept[0]:
            kept = (total, trial.energies().total_energies()[ScoreType.fa_rep])
    assert s.total == pytest.approx(kept[0])
    assert s.fa_rep == pytest.approx(kept[1] * weight)
    assert s.fa_rep != pytest.approx(kept[1])  # the unweighted term would not be comparable
