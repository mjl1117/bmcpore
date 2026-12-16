"""One scoring function for the baseline and the mutant.

Two kinds of test live here, and as much as possible is in the first kind. The pure ones need no
PyRosetta: ddG's sign convention and its NaN behaviour, which trial is kept, the seed derivation,
the residue lookup (which reads PDB numbering and nothing else), and — through a stand-in pose —
the invariant this whole module exists for, that a baseline and a mutant come from one call. Those
run in a default offline run. The rest are marked ``rosetta`` because they need a real pose, a real
packer task or a real score, and PyRosetta is licensed and is not installed everywhere
(see ``docs/testing.md``).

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


# "" and "AC" are substrings of the 20-letter string and once passed the guard.
@pytest.mark.parametrize("bad", ["X", "", "AC", "QQ", "a1"])
def test_an_amino_acid_that_is_not_canonical_is_refused(bad):
    with pytest.raises(ValueError, match="canonical"):
        score_variant(object(), 40, bad, CHAINS, PROTOCOL)


def test_a_lower_case_single_letter_is_accepted_past_the_guard(monkeypatch):
    # the valid single letter must get through the guard (it then needs a session, which we stop here)
    monkeypatch.setattr(variants, "init_session", lambda p: (_ for _ in ()).throw(RuntimeError("past guard")))
    with pytest.raises(RuntimeError, match="past guard"):
        score_variant(object(), 40, "q", CHAINS, PROTOCOL)


class _NumberedPose:
    """Just enough pose for the pure paths: chain letter, author number, insertion code, polymer.

    ``find_equivalent_residues`` reads nothing else off a pose, which is why it can be tested with
    no licence at all — including the cases a real crystal structure supplies and a clean fixture
    does not. ``extra`` appends residues as ``(chain, number, icode, is_protein)``, so a test can
    add an insertion code, a duplicated author number or a water in a scored chain.
    """

    def __init__(self, chains, n_residues, extra=()):
        self._res = [(ch, n, " ", True) for ch in chains for n in range(1, n_residues + 1)]
        self._res.extend(extra)

    def total_residue(self):
        return len(self._res)

    def pdb_info(self):
        return self

    def chain(self, i):
        return self._res[i - 1][0]

    def number(self, i):
        return self._res[i - 1][1]

    def icode(self, i):
        return self._res[i - 1][2]

    def residue(self, i):
        protein = self._res[i - 1][3]
        return SimpleNamespace(is_protein=lambda: protein)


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


def test_an_insertion_code_does_not_answer_to_the_plain_number():
    """``40A`` is a different residue from ``40`` and must not be mistaken for it."""
    pose = _NumberedPose("AB", 10, extra=[("A", 4, "A", True)])
    assert find_equivalent_residues(pose, 4, ["A", "B"]) == [4, 14]


def test_a_pose_that_reports_no_insertion_code_at_all_still_resolves():
    """An absent insertion code means a blank one, as ``_blank_icode``'s docstring says.

    PyRosetta returns a character, so only a stand-in pose reaches this — and a stand-in that
    returned ``None`` was being told every one of its residues carried an insertion code, so the
    lookup found none of them and raised for a position that was plainly there. The lookup is
    deliberately written to need nothing but chain, number, icode and ``is_protein()``, which
    invites exactly this shape of stand-in.
    """

    class NoneIcode(_NumberedPose):
        def icode(self, i):
            return None

    assert find_equivalent_residues(NoneIcode("AB", 10), 4, ["A", "B"]) == [4, 14]


def test_a_duplicated_author_number_is_refused_not_resolved_to_the_first():
    """Author numbering is not a key. Two residues answering to one number is a fixture fault."""
    pose = _NumberedPose("AB", 10, extra=[("A", 4, " ", True)])
    with pytest.raises(PositionNotFound, match="chain A has 2 residues numbered 4") as e:
        find_equivalent_residues(pose, 4, ["A", "B"])
    assert "4, 21" in str(e.value)  # both pose indices, so the fault can be found


def test_a_water_carrying_the_number_is_not_mistaken_for_the_residue():
    pose = _NumberedPose("AB", 10, extra=[("A", 4, " ", False)])
    assert find_equivalent_residues(pose, 4, ["A", "B"]) == [4, 14]


def test_a_chain_whose_only_match_is_a_het_residue_is_refused():
    pose = _NumberedPose("AB", 10, extra=[("C", 4, " ", False)])
    with pytest.raises(PositionNotFound, match=r"chain\(s\) C"):
        find_equivalent_residues(pose, 4, ["A", "C"])


@pytest.mark.parametrize("totals,expected", [
    ((float("nan"), -118.0, -119.0, -117.0), (-119.0, 12.0)),
    ((-120.0, -118.0, -119.0, float("nan")), (-120.0, 10.0)),
])
def test_a_failed_trial_is_skipped_wherever_it_falls(totals, expected):
    """A plain minimum would let a NaN first trial poison the variant and a NaN last trial vanish.

    Same facts, two answers, decided by trial order. The kept total is the lowest trial that
    produced a number, whichever position the failure is in.
    """
    scored = [(x, 10.0 + i) for i, x in enumerate(totals)]
    assert scored[variants._keep_best(scored)] == expected


def test_a_variant_whose_every_trial_failed_has_no_score():
    nan = float("nan")
    assert variants._keep_best([(nan, nan), (nan, 4.0)]) is None


def _drive(totals):
    """``_run_trials`` itself, with fake trials: each trial is its own label, fa_rep is 10 + index."""
    handed = []
    results = {k: (f"trial-{k}", t, 10.0 + k) for k, t in enumerate(totals)}
    return variants._run_trials(range(len(totals)), results.__getitem__, handed.append), handed


@pytest.mark.parametrize("totals,winner", [
    ((-3.0,), 0),                                  # a single trial
    ((-1.0, -9.0, -4.0, -2.0), 1),                 # the winner is neither first nor last
    ((-1.0, -2.0, -9.0), 2),                       # the winner is last
    ((-9.0, -2.0, -1.0), 0),                       # the winner is first
    ((-5.0, -5.0, -4.0), 0),                       # a tie keeps the earliest
    ((float("nan"), -2.0, -1.0), 1),               # a NaN first trial
    ((-2.0, float("nan"), -3.0), 2),               # a NaN in the middle
    ((-3.0, -2.0, float("nan")), 0),               # a NaN last trial
])
def test_the_pose_handed_over_is_the_trial_whose_score_was_reported(totals, winner):
    """Total, fa_rep and pose come from one trial, in a default offline run."""
    score, handed = _drive(totals)
    assert handed == [f"trial-{winner}"]
    assert score.total == totals[winner] and score.fa_rep == 10.0 + winner
    assert len(score.trials) == len(totals)


def test_no_pose_is_handed_over_and_the_score_is_nan_when_every_trial_failed():
    nan = float("nan")
    score, handed = _drive((nan, nan))
    assert handed == []
    assert math.isnan(score.total) and math.isnan(score.fa_rep)
    assert score.total != 0.0


def test_without_a_callback_the_score_is_unchanged():
    score = variants._conclude([(-2.0, 1.0), (-5.0, 2.0)], None, None)
    assert (score.total, score.fa_rep) == (-5.0, 2.0)


def test_a_tie_keeps_the_earliest_trial():
    assert variants._keep_best([(-5.0, 9.0), (-5.0, 1.0), (-4.0, 0.0)]) == 0


def test_the_wild_type_baseline_and_a_mutant_come_from_the_same_call(monkeypatch):
    """The invariant this module exists for, so it runs in a default offline run.

    The stand-in pose is enough: what is being pinned is that both calls reach one function with
    one protocol, one radius and one chain set. That S is the wild type at 40 in the real assembly
    is established by ``test_the_fixture_is_the_assembly_the_tests_assume``.
    """
    calls = []

    def recording(**kwargs):
        calls.append(SimpleNamespace(**kwargs))
        return VariantScore(total=0.0, fa_rep=0.0, trials=(0.0,))

    monkeypatch.setattr(variants, "init_session", lambda protocol: None)
    monkeypatch.setattr(variants, "_run_protocol", recording)
    pose = _NumberedPose(CHAINS, 94)
    score_variant(pose, 40, "S", CHAINS, PROTOCOL)  # the baseline
    score_variant(pose, 40, "Q", CHAINS, PROTOCOL)  # the mutant
    assert len(calls) == 2
    assert calls[0].protocol is calls[1].protocol is PROTOCOL  # the object, not an equal copy
    assert calls[0].radius == calls[1].radius == PROTOCOL.repack_radius
    assert calls[0].chains == calls[1].chains == CHAINS
    assert calls[0].resnums == calls[1].resnums
    assert (calls[0].target_aa, calls[1].target_aa) == ("S", "Q")  # the only difference


def test_a_position_absent_from_the_structure_raises_naming_it(monkeypatch):
    monkeypatch.setattr(variants, "init_session", lambda protocol: None)
    with pytest.raises(PositionNotFound, match="999"):
        score_variant(_NumberedPose(CHAINS, 94), 999, "A", CHAINS, PROTOCOL)


def test_a_position_missing_from_only_one_chain_names_that_chain():
    """The failure must name the chain, not just the position: a subset is never scanned."""
    with pytest.raises(PositionNotFound, match=r"chain\(s\) Z") as e:
        find_equivalent_residues(_NumberedPose(CHAINS, 94), 40, [*CHAINS, "Z"])
    assert "40" in str(e.value)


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


@pytest.mark.parametrize("given", ["q", "Q"])
def test_a_lower_case_code_reaches_the_protocol_upper_cased(monkeypatch, given):
    """The normalisation, observed where it matters: what the protocol is actually asked for.

    ``test_a_lower_case_single_letter_is_accepted_past_the_guard`` above stops at ``init_session``,
    so it says only that the guard admits ``"q"``. It would still pass if ``score_variant`` handed
    the raw value on, and a lower-case code reaching ``_task_factory`` is not a canonical
    ``RestrictAbsentCanonicalAASRLT`` input. Both cases are parametrized so the assertion is on
    the value received and not on the pair being equal.
    """
    monkeypatch.setattr(variants, "init_session", lambda p: None)
    received = {}

    def capture(**kwargs):
        received.update(kwargs)
        return VariantScore(total=0.0, fa_rep=0.0, trials=(0.0,))

    monkeypatch.setattr(variants, "_run_protocol", capture)
    score_variant(_NumberedPose("AB", 10), 4, given, ["A", "B"], PROTOCOL)
    assert received["target_aa"] == "Q"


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
def test_the_command_line_rotamer_flags_reach_the_packer_task(pose):
    """``init_session`` passes ``-ex1 -ex2``, but a TaskFactory ignores the command line unless told.

    Asked of the task rather than of a rotamer count, and for a buried position: extra chi sampling
    is gated on burial (``extrachi_cutoff``, 18 neighbours by default), so on a fixture that buries
    nothing the built rotamer set is the same either way while the protocol is still wrong. The
    task-level sample level is the signal that does not depend on the fixture's geometry.
    """
    from pyrosetta.rosetta.core.pack.task import ExtraRotSample

    resnums = find_equivalent_residues(pose, 40, CHAINS)
    tf, _ = variants._task_factory(resnums, "Q", PROTOCOL.repack_radius)
    task = tf.create_task_and_apply_taskoperations(pose)
    restype = pose.residue(resnums[0]).type()
    level = task.residue_task(resnums[0]).extrachi_sample_level
    assert level(True, 1, restype) == ExtraRotSample.EX_ONE_STDDEV  # -ex1
    assert level(True, 2, restype) == ExtraRotSample.EX_ONE_STDDEV  # -ex2


@pytest.mark.rosetta
def test_reading_the_command_line_does_not_widen_what_the_task_may_change(pose):
    """Reading the command line must not loosen what the three restricting operations set.

    The operation is pushed first by convention, not by requirement: on this Rosetta build pushing
    it last was measured to give the same task, extra chi sampling included. So this test is about
    the task that comes out, not about the order it was built in.
    """
    resnums = find_equivalent_residues(pose, 40, CHAINS)
    tf, shell = variants._task_factory(resnums, "Q", PROTOCOL.repack_radius)
    task = tf.create_task_and_apply_taskoperations(pose)
    every = range(1, pose.total_residue() + 1)
    in_shell = shell.apply(pose)

    assert [i for i in every if task.design_residue(i)] == resnums  # only the target positions
    allowed = [r.name1() for r in task.residue_task(resnums[0]).allowed_residue_types()]
    assert allowed == ["Q"]
    packing = [i for i in every if task.pack_residue(i)]
    assert packing and all(in_shell[i] for i in packing)  # nothing outside the shell moves
    assert set(resnums) <= set(packing)
    neighbours = [i for i in packing if i not in resnums]
    assert neighbours, "no neighbour in the shell: the assertion below would be vacuous"
    assert not any(task.design_residue(i) for i in neighbours)


@pytest.mark.rosetta
def test_sidechains_are_free_inside_the_shell_and_fixed_outside(pose):
    """The chi half of the move map: freezing every sidechain would leave the protocol silent."""
    resnums = find_equivalent_residues(pose, 40, CHAINS)
    _, shell = variants._task_factory(resnums, "Q", PROTOCOL.repack_radius)
    in_shell = shell.apply(pose)
    every = range(1, pose.total_residue() + 1)
    expected = [i for i in every if in_shell[i]]
    assert resnums[0] in expected and 1 not in expected

    fixed_bb = variants._move_map(pose, in_shell, False)
    assert [i for i in every if fixed_bb.get_chi(i)] == expected
    assert not any(fixed_bb.get_bb(i) for i in every)

    free_bb = variants._move_map(pose, in_shell, True)
    assert [i for i in every if free_bb.get_chi(i)] == expected
    assert [i for i in every if free_bb.get_bb(i)] == expected


@pytest.mark.rosetta
def test_the_minimisation_shell_is_evaluated_before_the_pack_not_after(monkeypatch, pose):
    """The shell handed to ``_move_map`` is the one the packer's task was built from.

    The invariant at stake is the module's central one: a baseline and a mutant may not differ in
    anything but ``target_aa``. A ``NeighborhoodResidueSelector`` evaluated after packing is a
    neighbourhood of the *packed* sidechains, and the packed conformation depends on the
    substitution — so re-evaluating it would give the baseline and the mutant different
    minimisation shells, for some substitutions and not others.

    Observed through the selector rather than through a ddG: which residue falls in or out depends
    on the target, so a test that mutated and compared shells would pass vacuously on any
    substitution that happens not to shift one. What is pinned instead is *when* the selector is
    evaluated, which is substitution-independent and cannot pass vacuously: the recorded identity
    of the target residue at evaluation time is the wild-type S only if the evaluation preceded the
    pack, and the post-pack code path recorded G.
    """
    import pyrosetta

    resnums = find_equivalent_residues(pose, 40, CHAINS)
    assert pose.residue(resnums[0]).name1() == "S"  # the discriminator below needs S != G
    sfxn = pyrosetta.create_score_function(PROTOCOL.score_function)

    seen_at_evaluation: list[str] = []
    evaluated: list[list[int]] = []
    real_factory = variants._task_factory

    class _RecordingShell:
        """The real selector, recording what the pose looked like each time it was evaluated."""

        def __init__(self, inner):
            self._inner = inner

        def apply(self, p):
            seen_at_evaluation.append(p.residue(resnums[0]).name1())
            chosen = self._inner.apply(p)
            evaluated.append([i for i in range(1, p.total_residue() + 1) if chosen[i]])
            return chosen

    def recording_factory(*args, **kwargs):
        tf, shell = real_factory(*args, **kwargs)
        return tf, _RecordingShell(shell)

    monkeypatch.setattr(variants, "_task_factory", recording_factory)

    handed_to_move_map: list[list[int]] = []
    real_move_map = variants._move_map

    def recording_move_map(p, in_shell, backbone):
        handed_to_move_map.append([i for i in range(1, p.total_residue() + 1) if in_shell[i]])
        return real_move_map(p, in_shell, backbone)

    monkeypatch.setattr(variants, "_move_map", recording_move_map)

    work = pyrosetta.Pose(pose)
    variants._pack_and_minimize(work, resnums, "G", PROTOCOL.repack_radius, PROTOCOL, sfxn)

    assert seen_at_evaluation == ["S"], (
        "the shell must be evaluated exactly once, on the input conformation; it saw "
        f"{seen_at_evaluation}"
    )
    assert work.residue(resnums[0]).name1() == "G"  # the pack really did run and really did mutate
    assert len(handed_to_move_map) == 1
    assert handed_to_move_map[0] == evaluated[0]
    # Non-vacuity: a shell that was empty, or that held only the target positions, would satisfy
    # the equality above however the shell were computed.
    assert set(resnums) <= set(evaluated[0])
    assert [i for i in evaluated[0] if i not in resnums], "no neighbour in the shell"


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

    **A deliberate independent oracle. Do not "fix" it by comparing against fixed energies.** The
    expectation is rebuilt from the protocol's own seeds and the production primitives rather than
    pinned to numbers measured once, because the claim is a *relationship* -- that the reported
    ``fa_rep`` is the weighted term of the same trial the reported total came from -- and a pair of
    constants cannot express it: they would pass whatever trial the code reported, and would have to
    be re-measured on every Rosetta build. That makes this the test closest to the line against
    reimplementing the code it tests, and the independence is what keeps it on the right side of it:
    it reconstructs the trials from the seeds and the score function, and never calls
    ``_keep_best``, ``_running_best`` or ``_conclude``, which are the decisions under test. The
    assertion that the weight is not 1.0, and the last line asserting the unweighted term would
    *not* match, are what stop it passing on a coincidence.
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


@pytest.mark.rosetta
def test_on_best_hands_over_the_pose_of_the_trial_whose_total_was_kept(pose):
    """A caller that must build the mutant gets the structure the reported score describes."""
    import pyrosetta

    received = []
    before = pose.sequence()
    s = score_variant(pose, 40, "W", CHAINS, PROTOCOL, on_best=received.append)
    assert len(received) == 1
    best = received[0]
    assert pose.sequence() == before  # still the caller's pose that is untouched
    assert [best.residue(r).name1() for r in find_equivalent_residues(best, 40, CHAINS)] == ["W"] * len(CHAINS)
    # The handed-over pose scores what was reported, not some other trial's total. The reported
    # total is that of a pose minimised in place, so a re-score of its coordinates agrees to
    # rounding.
    sfxn = pyrosetta.create_score_function(PROTOCOL.score_function)
    assert sfxn(best) == pytest.approx(s.total, abs=1e-6)
    assert s.total == min(s.trials)


@pytest.mark.rosetta
def test_on_best_is_not_called_when_no_trial_produced_a_score(pose, monkeypatch):
    """With no number there is no best trial; handing over a NaN trial's pose would be a lie."""
    monkeypatch.setattr(variants, "_pack_and_minimize", lambda *a, **k: None)
    monkeypatch.setattr(variants, "_keep_best", lambda scored: None)
    called = []
    s = score_variant(pose, 40, "W", CHAINS, PROTOCOL, on_best=called.append)
    assert called == []
    assert math.isnan(s.total)


@pytest.mark.rosetta
def test_on_best_hands_over_the_trial_that_was_kept_not_the_first_or_the_last(pose, monkeypatch):
    """Which trial wins is made explicit: the second scores lowest, so only the right pose passes."""
    import pyrosetta

    totals = iter([-1.0, -9.0, -4.0, -2.0])

    def sfxn(trial):
        return next(totals)  # one score per trial, in order

    sfxn.get_weight = lambda term: 1.0
    monkeypatch.setattr(pyrosetta, "create_score_function", lambda name: sfxn)
    trials = []
    monkeypatch.setattr(variants, "_pack_and_minimize", lambda trial, *a, **k: trials.append(trial))
    received = []
    s = score_variant(pose, 40, "W", CHAINS, PROTOCOL, on_best=received.append)
    assert len(trials) == PROTOCOL.n_trials == 4
    assert s.total == -9.0
    assert received[0] is trials[1]
