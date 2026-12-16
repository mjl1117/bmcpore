"""One scoring function for the wild-type baseline and for every mutant.

``score_variant`` is called with the wild-type amino acid to produce a position's baseline and with
a substitution to produce a mutant. There is deliberately no second code path for the baseline: a
baseline and a mutant that came from different code could drift apart in repack radius, trial
count, relaxation or chain set, and that is the bug class this module exists to make
unrepresentable.

Two further invariants are load-bearing:

* **The caller's pose is never modified.** Rosetta poses are mutable and packing mutates in place,
  so every trial runs on a fresh copy of the pose it was handed. A stage that loops over positions
  with one loaded pose would otherwise compound mutations silently, and nothing in the output would
  show it.
* **The seed is the only source of randomness.** Each trial reseeds Rosetta's generators from a
  seed derived deterministically from ``protocol.seed``, so a rerun of the same protocol reproduces
  the same trajectories and a different seed genuinely explores different ones.
* **The command-line packer flags reach the packer.** ``init_session`` starts PyRosetta with
  ``-ex1 -ex2``, but a ``TaskFactory`` does not read the command line unless it is told to:
  without ``InitializeFromCommandline`` the task reports ``NO_EXTRA_CHI_SAMPLES`` and the finer
  rotamer sampling the config advertises never happens. Extra sampling is gated on burial, so this
  changes nothing on an exposed position and everything on a buried one — which is where the pore
  residues this project scans are.

PyRosetta is licensed and is not shipped with bmcpore, so it is imported lazily, inside the
functions that need it; this module imports with no licence present.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isnan

from bmcpore.conservation import STANDARD_AAS
from bmcpore.numbering import is_blank_icode
from bmcpore.rosetta.protocol import ScoreProtocol, VariantScore
from bmcpore.rosetta.session import init_session

#: Canonical one-letter codes ``score_variant`` will mutate to. ``target_aa`` is the wild-type
#: residue for a baseline and a substitution for a mutant, so the same set admits both.
CANONICAL_AAS = "".join(STANDARD_AAS)  # one alphabet, defined in conservation

# A trial's seed is ``protocol.seed * _SEED_STRIDE + trial_index``, reduced modulo _SEED_MODULUS.
# The stride is prime and far larger than any plausible trial count, so the per-trial streams of
# two different base seeds do not overlap; the modulus keeps the result inside the signed 32-bit
# range Rosetta's seed is read into.
_SEED_STRIDE = 1_000_003
_SEED_MODULUS = 2**31 - 1


class PositionNotFound(ValueError):
    """A requested residue number has no residue in one or more of the equivalent chains.

    A caller error, not a missing install: the position came from reference numbering (1-based over
    ungapped reference residues) and the structure's author numbering need not agree with it.
    Scoring the wrong residue instead would be worse than failing.
    """


def _trial_seeds(protocol: ScoreProtocol) -> tuple[int, ...]:
    """The per-trial Rosetta seeds for ``protocol``, derived only from ``protocol.seed``.

    Pure, and the whole of the protocol's randomness: equal protocols give an equal tuple and
    unequal seeds give unequal tuples, so a rerun reproduces trajectories and a new seed does not.
    """
    if protocol.n_trials < 1:
        raise ValueError(
            f"n_trials must be at least 1 to score anything; got {protocol.n_trials}"
        )
    return tuple(
        (protocol.seed * _SEED_STRIDE + k) % _SEED_MODULUS for k in range(protocol.n_trials)
    )


def _blank_icode(info, i) -> bool:
    """True when pose residue ``i`` carries no PDB insertion code.

    ``40A`` is a different residue from ``40`` and must not answer to it.
    """
    return is_blank_icode(info.icode(i))


def find_equivalent_residues(
    pose, residue_num: int, chains: Sequence[str]
) -> list[int]:
    """Pose indices of ``residue_num`` in each of ``chains``, in the order ``chains`` gives.

    ``residue_num`` is read against the pose's PDB numbering, so it means the same thing as the
    position printed in a structure viewer. Reads the pose only; nothing here modifies it.

    The position resolves only when **exactly one** residue in each chain answers to it: one
    protein residue carrying that author number with a blank insertion code. Author numbering in a
    real crystal structure is not a key — 3NGK has waters, alternate conformations and het records
    like any other — so taking the first match would quietly score a different residue than the one
    asked for. Anything else raises ``PositionNotFound`` naming the position and what went wrong:
    which chains lack it, and which chains answer to it more than once.
    """
    if not chains:
        raise ValueError("chains is empty: there would be no residue to score")
    info = pose.pdb_info()
    if info is None:
        raise PositionNotFound(
            f"the pose carries no PDB numbering, so residue {residue_num} cannot be located in "
            f"chains {', '.join(chains)}"
        )
    found: dict[str, list[int]] = {c: [] for c in chains}
    for i in range(1, pose.total_residue() + 1):
        if info.number(i) != residue_num:
            continue
        chain = info.chain(i)
        if chain not in found:
            continue
        if not _blank_icode(info, i):
            continue  # an insertion code: 40A is not residue 40
        if not pose.residue(i).is_protein():
            continue  # a water, ion or ligand that happens to carry this number is not it
        found[chain].append(i)

    missing = [c for c in chains if not found[c]]
    ambiguous = {c: v for c, v in found.items() if len(v) > 1}
    if missing or ambiguous:
        faults = []
        if missing:
            faults.append(
                f"no protein residue numbered {residue_num} with a blank insertion code in "
                f"chain(s) {', '.join(missing)}"
            )
        if ambiguous:
            faults.append("; ".join(
                f"chain {c} has {len(v)} residues numbered {residue_num} "
                f"(pose indices {', '.join(str(i) for i in v)})"
                for c, v in sorted(ambiguous.items())
            ))
        raise PositionNotFound(
            f"residue {residue_num} does not resolve to exactly one residue per chain: "
            f"{'; '.join(faults)}. Positions are reference numbering over ungapped reference "
            f"residues and the structure's author numbering need not agree; fix the prepared "
            f"structure rather than scoring a different residue."
        )
    return [found[c][0] for c in chains]


def _task_factory(resnums, target_aa, radius):
    """The packer task for this variant, and the shell selector it was built from.

    ``InitializeFromCommandline`` is what makes the ``-ex1 -ex2`` that ``init_session`` passed to
    PyRosetta reach the task at all: without it the task reports ``NO_EXTRA_CHI_SAMPLES`` and the
    finer rotamer sampling the config advertises never happens. It is pushed first as a matter of
    order — packer operations only ever tighten, so nothing after it can be loosened by it. That
    ordering is a convention rather than a necessity: pushing it last was measured to give the same
    task on this Rosetta build, extra chi sampling included. Either way it widens nothing the
    restrictions set: the target positions are designed to ``target_aa`` alone, the rest of the
    shell is repack-only, and nothing outside the shell moves.
    """
    from pyrosetta.rosetta.core.pack.task import TaskFactory  # noqa: PLC0415 - lazy: licensed
    from pyrosetta.rosetta.core.pack.task.operation import (  # noqa: PLC0415
        InitializeFromCommandline,
        OperateOnResidueSubset,
        PreventRepackingRLT,
        RestrictAbsentCanonicalAASRLT,
        RestrictToRepackingRLT,
    )
    from pyrosetta.rosetta.core.select.residue_selector import (  # noqa: PLC0415
        AndResidueSelector,
        NeighborhoodResidueSelector,
        NotResidueSelector,
        ResidueIndexSelector,
    )

    target = ResidueIndexSelector(",".join(str(r) for r in resnums))
    shell = NeighborhoodResidueSelector(target, radius, True)  # True: keep the focus residues in

    designed = RestrictAbsentCanonicalAASRLT()
    designed.aas_to_keep(target_aa)
    tf = TaskFactory()
    tf.push_back(InitializeFromCommandline())
    # Packer restrictions only ever accumulate, so the repack-only operation must not touch the
    # target positions: restricted to repacking they could never be designed to target_aa, and the
    # "mutation" would silently be a repack of the wild type.
    tf.push_back(
        OperateOnResidueSubset(
            RestrictToRepackingRLT(), AndResidueSelector(shell, NotResidueSelector(target))
        )
    )
    tf.push_back(OperateOnResidueSubset(designed, target))
    tf.push_back(OperateOnResidueSubset(PreventRepackingRLT(), NotResidueSelector(shell)))
    return tf, shell


def _move_map(pose, in_shell, backbone: bool):
    """Sidechains free inside the shell; backbone free there too only when the protocol asks.

    Nothing outside the shell moves either way: the score has to be comparable between a baseline
    and a mutant, and a global relaxation would make it a different measurement each time.
    """
    from pyrosetta.rosetta.core.kinematics import MoveMap  # noqa: PLC0415 - lazy: licensed

    mm = MoveMap()
    for i in range(1, pose.total_residue() + 1):
        inside = bool(in_shell[i])
        mm.set_chi(i, inside)
        mm.set_bb(i, inside and backbone)
    return mm


def _pack_and_minimize(pose, resnums, target_aa, radius, protocol, sfxn) -> None:
    """Mutate every residue in ``resnums`` to ``target_aa`` and relax the shell around them.

    Modifies ``pose`` in place, so callers hand it a copy they own. Every equivalent chain is
    mutated in one packing run: the assembly stays symmetric, and the score is the assembly's.
    """
    from pyrosetta.rosetta.protocols.minimization_packing import (  # noqa: PLC0415 - lazy
        MinMover,
        PackRotamersMover,
    )

    tf, shell = _task_factory(resnums, target_aa, radius)
    # The shell is evaluated once, here, against the conformation the packer's task is built from.
    # Evaluating it again after packing would make it a neighbourhood of the *packed* sidechains,
    # and the packed conformation depends on target_aa -- so the minimisation shell would depend on
    # the substitution. Measured on a real pose: mutating to G at a pore position moved one residue
    # out of the shell and another in, while Y, W and A left it unchanged. That is exactly the
    # difference a baseline and a mutant may not have between them.
    in_shell = shell.apply(pose)

    packer = PackRotamersMover(sfxn)
    packer.task_factory(tf)
    packer.apply(pose)

    mm = _move_map(pose, in_shell, protocol.backbone_minimization)
    MinMover(mm, sfxn, "lbfgs_armijo_nonmonotone", 0.01, True).apply(pose)


def _keep_best(scored: Sequence[tuple[float, float]]) -> int | None:
    """The index into ``scored`` of the lowest-scoring trial that produced a number, else ``None``.

    Returning the index, not the pair, is deliberate: the caller reads the total, the ``fa_rep`` and
    (through ``on_best``) the pose of one trial from this one decision, so tie-breaking can change
    here without any call site re-deciding which trial it meant. Ties keep the earliest trial.

    NaN semantics, chosen so that which trial failed cannot change the answer. A trial whose total
    is NaN produced no data, so it is not a candidate — but it does not destroy the trials that
    did produce data either. Taking the plain minimum would make a NaN in the first trial poison
    the variant and a NaN in the last trial vanish, which is the same protocol reporting two
    different things for the same facts.

    When no trial produced a number the variant has no score at all (``None``; the caller reports
    NaN, never 0.0). The NaN stays in the reported ``trials`` tuple, where ``trial_spread`` and
    ``usable_trials`` leave it out of the spread and the usable count, so a failed trial is visible downstream
    (fewer usable trials than configured) rather than silently dropped.
    """
    usable = [i for i, pair in enumerate(scored) if not isnan(pair[0])]
    if not usable:
        return None
    return min(usable, key=lambda i: scored[i][0])


def _running_best(scored: Sequence[tuple[float, float]], trial, best_pose):
    """The pose to hold after ``trial`` (the last entry of ``scored``) has been scored.

    One running-best pose rather than one per trial, and the decision is ``_keep_best``'s alone:
    ``trial`` replaces ``best_pose`` exactly when it is the trial ``_keep_best`` keeps.
    """
    return trial if _keep_best(scored) == len(scored) - 1 else best_pose


def _conclude(scored: Sequence[tuple[float, float]], best_pose, on_best: Callable | None) -> VariantScore:
    """The ``VariantScore`` for ``scored``, handing ``best_pose`` to ``on_best`` when one trial won.

    Total, ``fa_rep`` and the pose all come from the one index ``_keep_best`` returns. With no
    usable trial the score is NaN (never 0.0) and ``on_best`` is not called.
    """
    kept = _keep_best(scored)
    total, fa_rep = scored[kept] if kept is not None else (float("nan"), float("nan"))
    if on_best is not None and kept is not None:
        on_best(best_pose)
    return VariantScore(total=total, fa_rep=fa_rep, trials=tuple(t for t, _ in scored))


def _run_trials(seeds: Sequence[int], one_trial: Callable, on_best: Callable | None) -> VariantScore:
    """Run ``one_trial(seed) -> (pose, total, fa_rep)`` for each seed and conclude.

    The whole of the loop ``_run_protocol`` runs, with the Rosetta work passed in, so the wiring of
    the running-best pose is exercised by tests without PyRosetta and is not restated there.
    """
    scored: list[tuple[float, float]] = []
    best_pose = None
    for seed in seeds:
        trial, total, fa_rep = one_trial(seed)
        scored.append((total, fa_rep))
        if on_best is not None:
            best_pose = _running_best(scored, trial, best_pose)
    return _conclude(scored, best_pose, on_best)


def _run_protocol(
    pose, resnums, target_aa, radius, chains, protocol, on_best: Callable | None = None
) -> VariantScore:
    """Run ``protocol.n_trials`` independent trials and keep the lowest-scoring one.

    The single seam everything else goes through, so a baseline and a mutant cannot differ in
    anything but ``target_aa``. Each trial starts from its own copy of ``pose``: the trials are
    therefore independent of each other, and ``pose`` itself is never modified.

    ``on_best``, when given, is called once with the pose of the trial whose total was kept, so a
    caller that needs the mutated structure and not only its score gets exactly the one the score
    describes. It is not called when no trial produced a number: there is no best pose to hand
    over, and a NaN trial's pose would not be one.
    """
    import pyrosetta  # noqa: PLC0415 - lazy on purpose: the module must import without a licence
    from pyrosetta.rosetta.core.scoring import ScoreType  # noqa: PLC0415

    if len(resnums) != len(chains):
        raise ValueError(
            f"{len(resnums)} equivalent residues for {len(chains)} chains "
            f"({', '.join(chains)}): the assembly would be mutated asymmetrically"
        )
    sfxn = pyrosetta.create_score_function(protocol.score_function)
    fa_rep_weight = sfxn.get_weight(ScoreType.fa_rep)

    def one_trial(seed):
        pyrosetta.rosetta.basic.random.init_random_generators(seed, "mt19937")
        trial = pose.clone()
        _pack_and_minimize(trial, resnums, target_aa, radius, protocol, sfxn)
        return trial, sfxn(trial), trial.energies().total_energies()[ScoreType.fa_rep] * fa_rep_weight

    return _run_trials(_trial_seeds(protocol), one_trial, on_best)


def score_variant(
    pose,
    residue_num: int,
    target_aa: str,
    chains: Sequence[str],
    protocol: ScoreProtocol,
    on_best: Callable | None = None,
) -> VariantScore:
    """Score the assembly with ``residue_num`` set to ``target_aa`` in every chain of ``chains``.

    Pass the wild-type amino acid for a position's baseline and a substitution for a mutant: both
    go through this one function, so they can never differ in protocol. ``ddg`` takes the
    difference.

    ``pose`` is read, never modified: the trials inside ``_run_protocol`` each work on their own
    copy of it, so a caller may loop over positions with one loaded pose without mutations
    compounding. ``on_best`` is the one way to get a mutated structure out: it is called with the
    pose of the trial whose total was kept (see ``_run_protocol``), which is how a caller that must
    build the mutant, rather than score it, gets the same packing and relaxation a scan applies.
    The pose handed to ``on_best`` is a trial's own working copy that nothing else references: it
    is the caller's to keep, mutate or assign from, and ``apply_back_mutations`` relies on that.

    ``target_aa`` is case-insensitive: it is upper-cased before the canonical-code check and before
    the protocol sees it, so ``"q"`` and ``"Q"`` are the same request. The refusal message names a
    canonical one-letter code and says nothing about case, so this is written down rather than left
    to be discovered by experiment.
    """
    aa = target_aa.upper()
    if aa not in STANDARD_AAS:  # the list: per-residue membership, never a substring of a string
        raise ValueError(
            f"target_aa must be one canonical one-letter code from {CANONICAL_AAS}; got "
            f"{target_aa!r}"
        )
    init_session(protocol)
    resnums = find_equivalent_residues(pose, residue_num, chains)
    return _run_protocol(
        pose=pose,
        resnums=resnums,
        target_aa=aa,
        radius=protocol.repack_radius,
        chains=list(chains),
        protocol=protocol,
        on_best=on_best,
    )


def ddg(baseline: VariantScore, mutant: VariantScore) -> float:
    """``mutant.total - baseline.total``, in Rosetta energy units.

    **Sign convention: positive is destabilising.** A substitution that scores worse (higher total)
    than the wild type at the same position gives a positive ddG; a stabilising one gives a
    negative ddG. Every downstream interpretation in this project reads the sign this way.

    Both arguments come from ``score_variant``, the baseline from the call that passed the
    wild-type residue. If either total is NaN ("no data") the difference is NaN, which is what
    IEEE subtraction gives and what this project's NaN rule requires: never 0.0, which would read
    as a measured neutral substitution.
    """
    return mutant.total - baseline.total
