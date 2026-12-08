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

PyRosetta is licensed and is not shipped with bmcpore, so it is imported lazily, inside the
functions that need it; this module imports with no licence present.
"""
from __future__ import annotations

from collections.abc import Sequence

from bmcpore.rosetta.protocol import ScoreProtocol, VariantScore
from bmcpore.rosetta.session import init_session

#: Canonical one-letter codes ``score_variant`` will mutate to. ``target_aa`` is the wild-type
#: residue for a baseline and a substitution for a mutant, so the same set admits both.
CANONICAL_AAS = "ACDEFGHIKLMNPQRSTVWY"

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


def find_equivalent_residues(
    pose, residue_num: int, chains: Sequence[str]
) -> list[int]:
    """Pose indices of ``residue_num`` in each of ``chains``, in the order ``chains`` gives.

    ``residue_num`` is read against the pose's PDB numbering, so it means the same thing as the
    position printed in a structure viewer. Reads the pose only; nothing here modifies it.

    Raises ``PositionNotFound`` naming the position and every chain that lacks it.
    """
    if not chains:
        raise ValueError("chains is empty: there would be no residue to score")
    info = pose.pdb_info()
    if info is None:
        raise PositionNotFound(
            f"the pose carries no PDB numbering, so residue {residue_num} cannot be located in "
            f"chains {', '.join(chains)}"
        )
    found: dict[str, int] = {}
    for i in range(1, pose.total_residue() + 1):
        if info.number(i) == residue_num:
            chain = info.chain(i)
            if chain in chains and chain not in found:
                found[chain] = i
    missing = [c for c in chains if c not in found]
    if missing:
        raise PositionNotFound(
            f"residue {residue_num} is not in the structure: no residue numbered {residue_num} "
            f"in chain(s) {', '.join(missing)}. Positions are reference numbering over ungapped "
            f"reference residues and the structure's author numbering need not agree; check the "
            f"prepared structure rather than scoring a different residue."
        )
    return [found[c] for c in chains]


def _pack_and_minimize(pose, resnums, target_aa, radius, protocol, sfxn) -> None:
    """Mutate every residue in ``resnums`` to ``target_aa`` and relax the shell around them.

    Modifies ``pose`` in place, so callers hand it a copy they own. Every equivalent chain is
    mutated in one packing run: the assembly stays symmetric, and the score is the assembly's.
    """
    from pyrosetta.rosetta.core.kinematics import MoveMap  # noqa: PLC0415 - lazy: licensed
    from pyrosetta.rosetta.core.pack.task import TaskFactory  # noqa: PLC0415
    from pyrosetta.rosetta.core.pack.task.operation import (  # noqa: PLC0415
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
    from pyrosetta.rosetta.protocols.minimization_packing import (  # noqa: PLC0415
        MinMover,
        PackRotamersMover,
    )

    target = ResidueIndexSelector(",".join(str(r) for r in resnums))
    shell = NeighborhoodResidueSelector(target, radius, True)  # True: keep the focus residues in

    designed = RestrictAbsentCanonicalAASRLT()
    designed.aas_to_keep(target_aa)
    tf = TaskFactory()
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
    packer = PackRotamersMover(sfxn)
    packer.task_factory(tf)
    packer.apply(pose)

    inside = shell.apply(pose)
    mm = MoveMap()
    for i in range(1, pose.total_residue() + 1):
        in_shell = bool(inside[i])
        mm.set_chi(i, in_shell)
        mm.set_bb(i, in_shell and protocol.backbone_minimization)
    MinMover(mm, sfxn, "lbfgs_armijo_nonmonotone", 0.01, True).apply(pose)


def _run_protocol(pose, resnums, target_aa, radius, chains, protocol) -> VariantScore:
    """Run ``protocol.n_trials`` independent trials and keep the lowest-scoring one.

    The single seam everything else goes through, so a baseline and a mutant cannot differ in
    anything but ``target_aa``. Each trial starts from its own copy of ``pose``: the trials are
    therefore independent of each other, and ``pose`` itself is never modified.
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

    totals: list[float] = []
    best: tuple[float, float] | None = None
    for seed in _trial_seeds(protocol):
        pyrosetta.rosetta.basic.random.init_random_generators(seed, "mt19937")
        trial = pose.clone()
        _pack_and_minimize(trial, resnums, target_aa, radius, protocol, sfxn)
        total = sfxn(trial)
        fa_rep = trial.energies().total_energies()[ScoreType.fa_rep] * fa_rep_weight
        totals.append(total)
        if best is None or total < best[0]:
            best = (total, fa_rep)
    assert best is not None  # _trial_seeds refuses n_trials < 1, so the loop ran
    return VariantScore(total=best[0], fa_rep=best[1], trials=tuple(totals))


def score_variant(
    pose,
    residue_num: int,
    target_aa: str,
    chains: Sequence[str],
    protocol: ScoreProtocol,
) -> VariantScore:
    """Score the assembly with ``residue_num`` set to ``target_aa`` in every chain of ``chains``.

    Pass the wild-type amino acid for a position's baseline and a substitution for a mutant: both
    go through this one function, so they can never differ in protocol. ``ddg`` takes the
    difference.

    ``pose`` is read, never modified: the trials inside ``_run_protocol`` each work on their own
    copy of it, so a caller may loop over positions with one loaded pose without mutations
    compounding.
    """
    aa = target_aa.upper()
    if aa not in CANONICAL_AAS:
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
