"""Stage 09: the tiered saturation docking, and the ligand selectivity contrasts.

Outputs: ``docking.csv`` (one row per variant per ligand per site) and ``docking_selectivity.csv``
(the within-site pairwise contrasts).

This is the stage the project's claim rests on. Stage 06 prepares the assembly, 07 builds the
ligands, 08 scans ddG and caches a relaxed pose per variant; here each of those poses gets a ligand
docked into it and the three metabolites are compared against each other.

What a row looks like, measured
-------------------------------
Wild-type 3NGK prepared by stage 06, 12PD from stage 07, all three modes, **2 trajectories each at
50 MC cycles** (author's run). A spot check to show the path runs end to end on a real hexamer, not a
production result — a production row is 100 trajectories and these numbers would move:

===============  ==============  ========  ==============  =================
``site``         ``interface_dg``  contacts  r from axis   ``on_concave_face``
===============  ==============  ========  ==============  =================
``pore``             -4.2939          6        1.166 Å          False
``funnel``          none found         2        6.261 Å          True
``unconstrained``   none found         0       17.462 Å          False
===============  ==============  ========  ==============  =================

Three things to read off it. Pore mode **binds** on the real structure, which is worth saying because
the only ``rosetta``-marked docking run in the test suite is on a synthetic cone fixture where the
ligand drifts off the protein -- that is the fixture having no real binding site, not the protocol.
The unconstrained row is the first state below: no restraint, the ligand 17 Å out, nothing touched.
And the funnel row is the **third** state, contacts without an interface, which is why that state is
documented below at all. "None found" is the analyzer reporting no interface; both of those rows
returned a literal ``0.0`` when the run was made, and that sentinel is what
:func:`bmcpore.rosetta.docking.interface_dg` was since changed to report as NaN.

The prepared assembly's own pore aperture, over the 37-41 lining of all six chains, is 9.0143 Å
(same run); it is the first row of ``docking_geometry.csv``.

Where the plan comes from
-------------------------
``selected`` is read off **stage 08's table for the configured scope**, not off stage 04. Stage 04
selects positions by a quantile (42 of 94 on PduA); stage 08 scans a scope (``selected`` = the five
pore residues). Taking ``selected`` from stage 04 would refill the screen tier with positions that
have no ddG row at all, and the promotion rule would then compare a screened position against
nothing. So the positions here are exactly the ones stage 08 has data for, and the stage **refuses
to run** when ``ddg_scan_<scope>.csv`` is absent rather than docking an empty plan: the output's
name is a template, so the scope asked for has to be the scope on disk.

A clash-dominated variant is not docked. Stage 08 reports those rows rather than dropping them
(they are the most destabilising substitutions), but docking a pose dominated by its own repulsion
measures the clash, not the ligand. Such a variant is **absent** from this table. So is a variant
stage 08 could not score at all, which has no cached pose to dock. Neither is a zero row: 0.0 is a
measured zero here (a ligand genuinely touching a pore atom is a real 0.0 distance), so a row that
exists always describes work that was done.

Tiers, depth and sites
----------------------
``assign_tiers`` turns ``docking.tiers`` into one work order per tier, which is where the compute
budget lives (design 9). Under the shipped configs ``screen`` is ``selected_minus_pore``, and
because stage 08's ``selected`` scope is the pore alone that resolves to **nothing**. An empty tier
is a legitimate, expected state, not an error, and the scope is not widened to fill it.

``site`` is the question a row asked: ``pore``, ``funnel`` or ``unconstrained``. A tier docks at its
own ``site`` when it names one and at ``cfg.docking.mode`` when it does not (:func:`tier_sites`),
and ``assign_tiers`` keys tier ownership on ``(position, site)`` — so one position may be claimed by
two tiers asking two different questions, each with its own trajectory budget, while a genuine
double-claim at one site is still refused. That default is what makes ``docking.mode`` do something:
before this stage existed nothing read it, and a config key that changes nothing is a trap.

**A tier at another site is not a screen of the primary tier**, and :func:`screen_tiers` is where
that is decided: a promotion may only lift out of a tier at the primary tier's own site. Design 5.3's
unconstrained search is a *parallel campaign* over the same residues, not a cheap pass at the same
question, and promoting out of it would redock a variant that looked interesting under no restraint
into the pore-restrained tier and then contrast it against pore-docked ligands — the comparison
across two sites 5.3 forbids, arriving as a plausible number rather than as an error.
:func:`parallel_tiers` names them, ``meta["tiers"][name]["role"]`` reports which each tier is, and a
parallel tier is docked, reported, and never promoted out of.

Promotion
---------
``docking.promote`` is honoured and, like ``mode``, had no reader before this stage. When it is on
and a screen tier has positions, the wild-type assembly is docked once per screen tier per ligand of
that tier, at that tier's own depth (comparing a 25-trajectory variant against a 100-trajectory wild type would be
comparing two sampling depths), and :func:`bmcpore.scan.should_promote` is asked per position
against **that position's own measured spread**: the largest per-variant trial spread at the
position, which is a within-variant noise estimate and conservative. Pooling trajectories across
variants would mix between-variant signal into the noise floor. A position promotes if any of the
screen's ligands promotes it; its variants are then redocked at the primary tier's depth with every
ligand, as rows carrying ``tier = "primary"``, ``promoted = True`` and the site they were screened
at (which, because a screen shares the primary tier's site, is the primary tier's site). The screen rows that earned
the promotion stay in the table at their own depth with ``promoted = False``: ``promoted`` is a
property of the row's provenance (this row exists because of a promotion), not a flag smeared over
every row of a promoted position. The positions promoted are ``df.loc[df.promoted, "residue_num"]``.

**A degenerate spread does not promote.** ``spread_is_degenerate`` was advisory: it said whether
the spread was exactly 0.0 and nothing acted on it. A 0.0 spread means every trajectory of a
stochastic search agreed exactly, which means the search did not explore, so ``should_promote``
would promote on any difference at all and the decision would rest on nothing. Promotion is
therefore refused on a degenerate spread unless ``allow_promotion_on_degenerate_spread=True`` is
passed; the name says exactly what it permits. Either way ``StageResult.meta["promotion"]`` records
the spread, whether it was degenerate, and whether the refusal fired, keyed by
:func:`promotion_key` on ``(position, site)``. The pair is kept for symmetry with ``_KEY``, whose
site field *is* load-bearing, and because :func:`screen_tiers` could be widened; today every screen
it returns is at the primary tier's own site, so a position cannot be screened at two and the pair
cannot collide.

Contacts, and what a zero-contact funnel row means
--------------------------------------------------
``contacts`` is reported for every row and is load-bearing for the funnel mode. The funnel restraint
is a ball, and a ball is the wrong shape for a funnel: **at least about 15% of it on PduA and 18% on
PduJ is bulk solvent above the shell** (floors, not the figures themselves; see
:func:`bmcpore.rosetta.docking.funnel_ball`). A ligand that drifts up there touches no protein,
scores no interface, and reads exactly like a genuine non-binder. So, in this table:

* ``contacts == 0``, ``interface_dg`` **empty** — **the ligand left the protein.** In the funnel mode
  it is in the solvent part of the restraint ball. This is a property of the restraint's geometry, not
  a measurement of the variant, and must not be read as "this variant does not bind".
* ``contacts >= 0``, ``interface_dg`` a number — the energy is a result about the variant, however
  weak. The ordinary row. ``contacts == 0`` beside a real energy is NOT a contradiction: the
  analyzer's interface definition is not the 4.5 Å heavy-atom cutoff, so it can score an interface
  the geometric test does not register. Measured on this project's own cone fixture at
  ``contacts = 0`` with ``interface_dg = 0.019829``.
* ``contacts > 0``, ``interface_dg`` **empty** — **the two measures disagree: a grazing placement.**
  See below; the stage counts these rows and warns.
* ``contacts`` **empty** — no trajectory produced a pose at all, so there is nothing to describe. Not
  ``0``. Unreachable through ``dock_variant`` today, which always runs at least one trajectory; it
  stays in the table because it is ``DockResult``'s declared state.

Note that ``contacts``, not the energy, is what separates the three no-energy rows from each other,
while the *energy* is what separates them from the ordinary row: an empty ``interface_dg`` appears in
three of the four, and ``contacts == 0`` in two.

The third state: contacts without an interface
----------------------------------------------
``contacts`` and ``interface_dg`` answer to different criteria, and on a real hexamer they disagree.
``count_contacts`` is a geometric test — any heavy-atom pair within
``bmcpore.rosetta.docking._CONTACT_DISTANCE`` (4.5 Å). ``interface_dg`` comes from
``InterfaceAnalyzerMover``, which can find **no interface at all** on such a pose. So a pose can have
two residues inside the contact cutoff and no interface energy.

Measured, not hypothetical: on wild-type 3NGK with 12PD, funnel mode found ``contacts = 2`` and no
interface, the ligand 6.26 Å off the axis and on the concave face (author's run; a 2-trajectory spot
check at 50 MC cycles, not a production result).

**The sentinel is gone, fixed where it was produced.** ``InterfaceAnalyzerMover`` returns ``0.0``
when it finds no interface, and :func:`bmcpore.rosetta.docking.interface_dg` used to pass that
through. It now returns NaN instead, decided on the analyzer's own
``get_num_interface_residues()`` report and never on the returned number, so the energy column is
empty here rather than an exact 0.0. That matters beyond presentation: the old 0.0 was the worst
possible value to leave in, since a selectivity contrast or an average folded "the analyzer found
nothing" in as the strongest possible non-binding, and ``docking_selectivity.csv`` fabricated a
contrast from it. Both now correctly report no data, with no arithmetic in this stage changed — NaN
propagates through the subtraction on its own.

**The stage still counts the disagreement, with a changed job.** ``StageResult.meta`` carries
``n_contacts_without_interface`` and the stage logs a warning naming the count.

* What it no longer does: guard a misreading. The empty field does that, at the source.
* What it still does: audit the restraint. Atoms inside the geometric cutoff with no interface to
  score means the restraint put the ligand somewhere grazing — a fact about the restraint's geometry,
  not about the variant, and nothing else in the output says it. A funnel campaign with a high count
  has a restraint problem. Since the funnel ball is partly solvent by construction, that is expected
  often enough to be worth measuring and far too often to be fatal.
* Why the counter is still reachable: its condition moved from "an exact 0.0" to "no energy at all"
  beside a positive contact count, which is precisely the state the real hexamer produced. A counter
  that can no longer fire is worse than no counter, so it was re-aimed rather than left pointing at a
  value that no longer occurs.

NaN, 0.0, and the two fields that cannot hold a NaN
---------------------------------------------------
NaN is "no data" and is written as an **empty field**, exactly as stage 08 writes it; 0.0 is a
measured zero and is written ``0.0``. ``DockResult.contacts`` is ``int | None`` and
``on_concave_face`` is ``bool | None``, ``None`` on an all-failed run because neither type can carry
a NaN. That distinction is preserved: ``None`` is the empty field, never ``0`` and never ``False``.
``n_trajectories`` is the number of trajectories that produced a number, not the configured depth —
the same rule as stage 08's ``n_trials``.

Resumability
------------
Every docked row is appended to ``docking.checkpoint.csv`` the moment it is produced
(:class:`bmcpore.io.RowCheckpoint`, keyed by all five of
``(residue_num, mut_aa, ligand, site, tier)`` -- see ``_KEY``), so a killed campaign resumes at the
next undocked row. The wild-type baseline is checkpointed too, under tier
``wildtype`` at ``residue_num`` 0 — it belongs to the assembly, not to a position — and is filtered
out of the table. The site is in that key: without it a two-site campaign's wild-type
baselines share one key and a resume serves one site's baseline as the other's reference energy,
which looks finished and means nothing. Depth is in the key by way of the tier, which is the only
thing that sets a depth, so a baseline measured at 25 trajectories and one at 500 sit under the two
tier names that asked for them; a baseline is stored under **the tier it baselines** rather than
under a tier of its own, and is identified by ``residue_num`` 0.
The sidecar records the protocol, the docking config, the tiers, the mode, the
scope and the hashes of the structure, the ddG table, the params files and **every cached pose**; a
checkpoint whose sidecar differs is discarded whole, because resuming it would put two protocols, or
two sets of relaxed poses, in one table. ``--force`` discards it too.

PyRosetta is licensed and is not shipped with bmcpore. It is imported lazily, inside the two
functions that need it, so this module imports with no licence present.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.io import RowCheckpoint, is_current, write_manifest
from bmcpore.rosetta.docking import DockResult, dock_variant
from bmcpore.rosetta.protocol import ScoreProtocol, trial_spread, usable_trials
from bmcpore.scan import assign_tiers, should_promote, spread_is_degenerate
from bmcpore.stages import s07_ligand_params as s07
from bmcpore.stages import s08_ddg_scan as s08
from bmcpore.stages.common import StageIO, invalidate
from bmcpore.stages.s06_prepare_structure import OUTPUT as PREPARED
from bmcpore.stages.s06_prepare_structure import STAGE as PREPARED_STAGE

logger = logging.getLogger(__name__)

STAGE = "09_dock_ligands"
OUTPUT = "docking.csv"
SELECTIVITY_OUTPUT = "docking_selectivity.csv"
GEOMETRY_OUTPUT = "docking_geometry.csv"

#: The tier a promotion redocks into. See :func:`screen_tiers` for which tiers may feed it.
PRIMARY_TIER = "primary"
#: ``residue_num`` and ``mut_aa`` of a wild-type baseline row: it is the assembly's, not any
#: position's and not any substitution's. A baseline is stored under the TIER IT BASELINES, not
#: under a tier of its own, because the depth a baseline was measured at is the thing that makes it
#: usable and a tier is the only thing that sets a depth. It is checkpoint state, filtered out of
#: every table by ``residue_num``; no variant row can carry an empty ``mut_aa``, so the marker is
#: unambiguous.
WILDTYPE_POSITION = 0
WILDTYPE_MUT = ""
#: The wild-type row's ``ref_aa`` in ``docking_geometry.csv``. Empty, like ``mut_aa``: the assembly's
#: aperture belongs to no position, so there is no reference residue to name.
WILDTYPE_REF = ""

COLUMNS = [
    "residue_num", "ref_aa", "mut_aa", "ligand", "site", "tier", "promoted", "interface_dg",
    "min_distance_to_pore", "distance_from_axis", "on_concave_face", "ligand_rmsd", "contacts",
    "n_trajectories",
]
SELECTIVITY_COLUMNS = [
    "residue_num", "ref_aa", "mut_aa", "site", "tier", "promoted", "d_12pd_minus_pra",
    "d_12pd_minus_prp",
]
#: ``docking_geometry.csv``: the pore's own aperture, keyed on (residue_num, mut_aa) — one row per
#: docked variant, plus the **wild-type reference** at ``residue_num`` 0, first. The reference is
#: unconditional: a table of variant apertures without the number they are read against cannot say
#: which substitutions open the pore and which close it, which is the whole question it informs. It
#: costs one pose load and one measurement (seconds, measured).
#: Its own table rather than a column on ``docking.csv``, because the aperture is a property of the
#: variant's protein and not of the ligand or the site: as a column it would be one number repeated
#: across the nine rows a variant has, and a repeated number is a number that can disagree with
#: itself. Whether a substitution opens or closes the constriction is the mechanism the project
#: argues about, so it earns a table.
GEOMETRY_COLUMNS = ["residue_num", "ref_aa", "mut_aa", "pore_diameter"]
#: What identifies one unit of docking work. ``site`` is in it because a promoted row carries
#: ``tier = "primary"`` while keeping the site it was screened at, so ``tier`` alone does not fix the
#: site for every row; without it a two-site campaign's wild-type baselines share one key and a
#: resume serves one site's baseline as the other's, which looks finished and means nothing.
#:
#: Trajectory DEPTH is in this key too, by way of ``tier``, which is the only thing that sets a depth:
#: a tier name maps to exactly one ``n_trajectories``, so two baselines measured at 25 and at 500 sit
#: under the two tier names that asked for them. The number itself is deliberately NOT a key field --
#: the ``n_trajectories`` column is the count that produced data, an outcome rather than a plan
#: coordinate, and keying on it would let a row's key disagree with the tier that commissioned it.
_KEY = ("residue_num", "mut_aa", "ligand", "site", "tier")

#: The checkpoint's fields: the table's, plus the screened trial spread and the pore aperture. Both
#: are resumable STATE as well as (for the aperture) a second table's content. The spread is resumable
#: STATE, not output: the promotion rule is gated on it (design 9), so a resumed campaign has to be
#: able to decide a promotion without redocking the screen, and the brief's table schema has no
#: column for it. ``_write_table`` writes ``COLUMNS`` and drops the rest.
_CHECKPOINT_COLUMNS = [*COLUMNS, "trial_spread", "pore_diameter"]

#: The three ligands the selectivity contrast is about, and the order the differences are taken in.
#: A regime whose ligands do not include one of these gets an empty (NaN) contrast for it rather than
#: a contrast against something else.
CONTRAST_LIGANDS = ("12PD", "PRA", "PRP")


class MissingUpstreamOutput(FileNotFoundError):
    """An upstream stage's output this stage needs is not on disk, so there is nothing to dock.

    ``FileNotFoundError``, the same as stage 08 raises for the same condition, so the CLI reduces it
    to its one uniform error line and ``--traceback`` still works: ``cli._STAGE_ERRORS`` catches
    ``OSError``, and a ``SystemExit`` would have slipped past both. The message names the scope and
    the command to run, which is the part that is actually useful at a prompt.
    """


@dataclass(frozen=True)
class DockJob:
    """One unit of work: one variant, one ligand, one site, at one tier's depth."""

    residue_num: int
    ref_aa: str
    mut_aa: str
    ligand: str
    site: str
    tier: str
    promoted: bool
    n_trajectories: int

    @property
    def key(self) -> tuple:
        return (self.residue_num, self.mut_aa, self.ligand, self.site, self.tier)


# ── how a value becomes a CSV field ───────────────────────────────────────────────────────────────

def _cell(x: float) -> str:
    """A float as a CSV field: NaN is the **empty string**, anything else its shortest exact repr.

    The same rule as stage 08's, and for the same reason: "no data" has to look identical in the
    checkpoint and in the table, and visibly different from a measured ``0.0``.
    """
    return "" if math.isnan(x) else repr(float(x))


def _optional(x: int | bool | None) -> str:
    """``None`` as the **empty field**; anything else as itself.

    ``contacts`` and ``on_concave_face`` are the two ``DockResult`` fields that cannot hold a NaN, so
    an all-failed run reports ``None``. Coercing that to ``0`` or ``False`` would turn "no pose was
    found" into "zero contacts" and "on the convex side", which is the one reading this project's NaN
    rule exists to forbid.
    """
    return "" if x is None else str(x)


def _row(job: DockJob, result: DockResult, pore_diameter: float) -> dict:
    """One checkpoint row, every field a string. Pure.

    ``pore_diameter`` is the variant's, not the row's: every row of one variant carries the same
    measurement, and :func:`geometry_rows` refuses a variant whose rows disagree about it.
    """
    return {
        "residue_num": job.residue_num,
        "ref_aa": job.ref_aa,
        "mut_aa": job.mut_aa,
        "ligand": job.ligand,
        "site": job.site,
        "tier": job.tier,
        "promoted": str(job.promoted),
        "interface_dg": _cell(result.interface_dg),
        "min_distance_to_pore": _cell(result.min_distance_to_pore),
        "distance_from_axis": _cell(result.distance_from_axis),
        "on_concave_face": _optional(result.on_concave_face),
        "ligand_rmsd": _cell(result.ligand_rmsd),
        "contacts": _optional(result.contacts),
        # The trajectories that produced an ENERGY, which since round 4 is not the same as the
        # trajectories that produced a pose: a row describing a real placement whose analyzer found
        # no interface carries 0 here. So `n_trajectories == 0` beside a measured `contacts` and a
        # measured `distance_from_axis` is consistent and not a contradiction -- it says the
        # placement is one trajectory's and no energy was obtained from any of them. A zero here
        # with an empty `contacts` is the no-pose row instead.
        "n_trajectories": len(usable_trials(result.trajectories)),
        "trial_spread": _cell(trial_spread(result.trajectories)),
        "pore_diameter": _cell(pore_diameter),
    }


def _float(text: str) -> float:
    """A checkpoint field back as a float; the empty field is NaN, as it was written."""
    return float("nan") if text == "" else float(text)


# ── the plan ──────────────────────────────────────────────────────────────────────────────────────

def tier_sites(cfg: RegimeConfig, tier_name: str) -> list[str]:
    """The site ``tier_name`` docks its positions at, as a one-element list.

    The tier's own ``site`` when it names one, else ``cfg.docking.mode``. That default is where
    ``docking.mode`` is consumed: before this stage existed nothing read it. A list of one, rather
    than a bare string, because the table is one row per variant per ligand per SITE and the caller
    loops over sites; a tier that wanted two sites would be two tiers with two trajectory budgets,
    which is what :func:`bmcpore.scan.assign_tiers` now permits.
    """
    tier = cfg.docking.tiers[tier_name]
    return [tier.site if tier.site is not None else cfg.docking.mode]


def _ligands_of(cfg: RegimeConfig, tier) -> list[str]:
    """A tier's ligand names: ``"all"`` is every configured ligand, a list is checked against them."""
    configured = [lig.name for lig in cfg.ligands]
    if tier.ligands == "all":
        return configured
    unknown = [name for name in tier.ligands if name not in configured]
    if unknown:
        raise ValueError(f"{STAGE}: tier ligand(s) {unknown} are not configured ligands {configured}")
    return list(tier.ligands)


def _pose_path(io: StageIO, ref_aa: str, residue_num: int, mut_aa: str) -> Path:
    return io.out_dir / s08.POSE_DIR / f"{s08.pose_label(ref_aa, residue_num, mut_aa)}.pdb"


def _params_path(io: StageIO, ligand: str) -> Path:
    return io.out_dir / "ligands" / f"{ligand}.params"


def _missing_inputs(io: StageIO, scope: str, ligands: list[str]) -> list[tuple[Path, str]]:
    """``(path, stage)`` for every upstream artifact this stage needs and does not have.

    Named from the config alone -- the structure, stage 08's scoped table, and one params file per
    ligand any tier asks for -- so the answer does not depend on reading any of them. That is what
    lets a dry run report ``blocked_by`` instead of raising, which is the stage contract in
    ``bmcpore.stages`` and the behaviour stage 08 already keeps.
    """
    wanted = [(io.out_dir / PREPARED, PREPARED_STAGE),
              (io.out_dir / s08.output_for(scope), s08.STAGE),
              *((_params_path(io, name), s07.STAGE) for name in ligands)]
    return [(path, stage) for path, stage in wanted if not path.exists()]


def _ddg_table(io: StageIO, scope: str) -> pd.DataFrame:
    """Stage 08's table for ``scope``. Absent is a refusal, never an empty plan."""
    path = io.out_dir / s08.output_for(scope)
    if not path.exists():
        raise MissingUpstreamOutput(
            f"{STAGE}: {path.name} is missing; run {s08.STAGE} at scope {scope!r} first. "
            f"Expected at {path}."
        )
    df = pd.read_csv(path)
    for col in ("residue_num", "ref_aa", "mut_aa", "clash_dominated", "dg_variant_reu"):
        if col not in df.columns:
            raise ValueError(f"{path}: column {col!r} is missing; re-run {s08.STAGE}")
    return df


def _dockable(io: StageIO, df: pd.DataFrame) -> tuple[list[tuple[int, str, str]], dict]:
    """The variants that can be docked, and a count of each reason one could not be.

    Dropped: a clash-dominated variant (docking a pose dominated by its own repulsion measures the
    clash) and a variant stage 08 could not score (no score, no cached pose). Both are **absent**
    from the table, never a zero row.
    """
    clash = df["clash_dominated"].astype(str).str.lower() == "true"
    unscored = df["dg_variant_reu"].isna()
    keep = df[~clash & ~unscored]
    variants = [(int(r.residue_num), str(r.ref_aa), str(r.mut_aa)) for r in keep.itertuples()]
    absent = {"n_clash_dominated_absent": int(clash.sum()),
              "n_unscored_absent": int((~clash & unscored).sum())}
    missing = [v for v in variants if not _pose_path(io, v[1], v[0], v[2]).exists()]
    if missing:
        raise FileNotFoundError(
            f"{STAGE}: stage 08 scored variant(s) {[f'{a}{p}{m}' for p, a, m in missing[:3]]} but their "
            f"cached poses are not under {io.out_dir / s08.POSE_DIR}; re-run {s08.STAGE}"
        )
    return variants, absent


def _jobs(cfg: RegimeConfig, variants: list[tuple[int, str, str]], plans: dict) -> list[DockJob]:
    """Every job the configured tiers call for, before any promotion. Ordered for a readable table."""
    by_position: dict[int, list[tuple[int, str, str]]] = {}
    for pos, ref, mut in variants:
        by_position.setdefault(pos, []).append((pos, ref, mut))
    jobs: list[DockJob] = []
    for name, plan in plans.items():
        ligands = _ligands_of(cfg, cfg.docking.tiers[name])
        # The plan's one site, which assign_tiers already resolved. `tier_sites` is the same
        # resolution exposed for a caller holding only a config, and a test pins the two together.
        # One site per tier, never a list: a per-tier list of sites would make every site on a tier
        # share that tier's trajectory budget, which is the whole reason the unconstrained search is
        # a tier of its own (design 5.3).
        site = plan.site
        for pos in plan.positions:
            for _, ref, mut in by_position.get(pos, []):
                for ligand in ligands:
                    jobs.append(DockJob(pos, ref, mut, ligand, site, name, False,
                                        plan.n_trajectories))
    return jobs


def screen_tiers(plans: dict) -> list[str]:
    """The tiers a promotion may lift out of: not the primary tier, and **at the primary tier's site**.

    A tier at a different site is not a screen of the primary tier. It is a parallel campaign asking a
    different question of the same residues -- design 5.3's unconstrained search is exactly that -- and
    promoting out of it would redock a variant that looked interesting under *no* restraint into the
    *pore*-restrained tier, then contrast it against pore-docked ligands. That is the comparison
    across two sites 5.3 forbids, and it would arrive as a plausible number rather than as an error.

    With no primary tier there is no primary site, so nothing is a screen; :func:`_promote` refuses
    that configuration outright rather than dropping the promotion quietly.
    """
    if PRIMARY_TIER not in plans:
        return []
    site = plans[PRIMARY_TIER].site
    return [name for name, plan in plans.items() if name != PRIMARY_TIER and plan.site == site]


def parallel_tiers(plans: dict) -> list[str]:
    """The non-primary tiers at some OTHER site: asked, reported, and never promoted out of."""
    screens = set(screen_tiers(plans))
    return [name for name in plans if name != PRIMARY_TIER and name not in screens]


# ── currency ──────────────────────────────────────────────────────────────────────────────────────

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _protocol_dict(protocol: ScoreProtocol) -> dict:
    return {k: getattr(protocol, k) for k in protocol.__dataclass_fields__}


def _docking_dict(cfg: RegimeConfig) -> dict:
    """The docking config as plain JSON, tiers included, so a changed tier re-runs the stage."""
    d = cfg.docking
    plain = {k: getattr(d, k) for k in d.__dataclass_fields__ if k != "tiers"}
    plain["tiers"] = {name: {k: getattr(t, k) for k in t.__dataclass_fields__}
                      for name, t in d.tiers.items()}
    return json.loads(json.dumps(plain))


def _inputs(io: StageIO, scope: str, variants: list[tuple[int, str, str]],
            ligands: list[str]) -> list[Path]:
    """Everything this stage read: the structure, stage 08's table, the params, and every pose docked.

    The cached poses are **inputs** here, where stage 08 hashes them as outputs: a pose re-relaxed by
    a later stage-08 run is a different structure, and this stage's table must not be served as fresh
    against it.
    """
    poses = sorted({_pose_path(io, ref, pos, mut) for pos, ref, mut in variants})
    return [io.out_dir / PREPARED, io.out_dir / s08.output_for(scope),
            *(_params_path(io, name) for name in ligands), *poses]


def _params(cfg: RegimeConfig, scope: str, jobs: list[DockJob], promote_allowed: bool) -> dict:
    return {
        "scope": scope,
        "protocol": _protocol_dict(ScoreProtocol.from_config(cfg)),
        "docking": _docking_dict(cfg),
        "equivalent_chains": list(cfg.symmetry.equivalent_chains),
        "ligands": [lig.name for lig in cfg.ligands],
        "plan": sorted((j.residue_num, j.mut_aa, j.ligand, j.site, j.tier) for j in jobs),
        "allow_promotion_on_degenerate_spread": promote_allowed,
    }


def _stale_reason(io: StageIO, params: dict, inputs: list[Path]) -> str | None:
    """``None`` when both tables, every input and the manifest agree, else why not."""
    out = io.out_dir / OUTPUT
    others = [io.out_dir / SELECTIVITY_OUTPUT, io.out_dir / GEOMETRY_OUTPUT]
    if not out.exists() or any(not p.exists() for p in others):
        return "output missing"
    if any(not p.exists() for p in inputs):
        return "an input is missing"
    if not is_current(out, inputs, params, {}, outputs=[out, *others]):
        return "an output, an input or the parameters changed"
    return None


# ── the checkpoint ────────────────────────────────────────────────────────────────────────────────

def _checkpoint_path(io: StageIO) -> Path:
    return io.out_dir / "docking.checkpoint.csv"


def _sidecar_path(io: StageIO) -> Path:
    return io.out_dir / "docking.checkpoint.json"


def _discard(io: StageIO) -> None:
    _checkpoint_path(io).unlink(missing_ok=True)
    _sidecar_path(io).unlink(missing_ok=True)


def _open_checkpoint(io: StageIO, expected: dict) -> RowCheckpoint:
    """The checkpoint, with one that cannot be resumed already thrown away.

    Resumable only when its sidecar equals what this run would write: the protocol, the docking
    config and tiers, the mode, the scope, and the hashes of the structure, stage 08's table, every
    params file and every cached pose. Anything else is discarded whole — a partial reuse would put
    two protocols, or two sets of relaxed poses, in one table.
    """
    ckpt, side = _checkpoint_path(io), _sidecar_path(io)
    if io.force:
        _discard(io)
    elif ckpt.exists():
        try:
            same = json.loads(side.read_text(encoding="utf-8")) == expected
        except (OSError, ValueError):
            same = False
        if not same:
            _discard(io)
    io.out_dir.mkdir(parents=True, exist_ok=True)
    if not ckpt.exists():
        side.write_text(json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return RowCheckpoint(ckpt, _KEY, _CHECKPOINT_COLUMNS)


# ── the thin PyRosetta layer ──────────────────────────────────────────────────────────────────────

def _load_pose(pose_path: Path, params_path: Path, protocol: ScoreProtocol, cfg: RegimeConfig):
    """``(pose, ligand_resnum)``: a cached relaxed pose with the ligand appended at the ring centre.

    The ligand's residue type comes from stage 07's params file through a nonstandard residue type
    set, so no Rosetta init option and no session state has to change: ``init_session`` admits one
    protocol per process and rewriting its options would alter every score in the run.

    The ligand starts at the ring's centroid, on the mid-plane and so on neither face, exactly as the
    docking fixtures do: a mode that ends with the ligand on the concave face put it there itself.
    """
    from bmcpore.rosetta.session import init_session  # noqa: PLC0415

    init_session(protocol)
    import pyrosetta  # noqa: PLC0415 - lazy: licensed, and absent on a machine with no licence
    from pyrosetta.rosetta.core.conformation import ResidueFactory  # noqa: PLC0415
    from pyrosetta.rosetta.core.id import AtomID  # noqa: PLC0415
    from pyrosetta.rosetta.numeric import xyzVector_double_t  # noqa: PLC0415

    from bmcpore.rosetta.docking import pose_pore_frame  # noqa: PLC0415

    pose = pyrosetta.pose_from_file(str(pose_path))
    n_protein = pose.total_residue()
    rts = pyrosetta.generate_nonstandard_residue_set(pose, [str(params_path)])
    residue = ResidueFactory.create_residue(rts.name_map(params_path.stem))
    pose.append_residue_by_jump(residue, 1, "", "", True)
    ligand_resnum = pose.total_residue()

    info = pose.pdb_info()
    info.chain(ligand_resnum, "X")
    info.number(ligand_resnum, 1)
    info.obsolete(False)

    centroid = pose_pore_frame(pose, cfg.docking, ligand_resnum)[0]
    lig = pose.residue(ligand_resnum)
    here = sum((lig.xyz(i) for i in range(1, lig.natoms() + 1)), xyzVector_double_t(0.0, 0.0, 0.0))
    here = [here.x / lig.natoms(), here.y / lig.natoms(), here.z / lig.natoms()]
    shift = [float(centroid[k]) - here[k] for k in range(3)]
    for i in range(1, lig.natoms() + 1):
        v = pose.residue(ligand_resnum).xyz(i)
        pose.set_xyz(AtomID(i, ligand_resnum),
                     xyzVector_double_t(v.x + shift[0], v.y + shift[1], v.z + shift[2]))
    if ligand_resnum != n_protein + 1:
        raise RuntimeError(f"{STAGE}: the ligand was not appended last to {pose_path}")
    return pose, ligand_resnum


def _measure_geometry(pose, ligand_resnum: int, cfg: RegimeConfig) -> float:
    """The pore's aperture in this pose: :func:`bmcpore.rosetta.geometry.pore_diameter` of the lining.

    The lining is every heavy atom of ``docking.pore_constraint_residues`` in every protein chain of
    the ring -- the residues the pore restraint is anchored on, which are the residues that bound the
    constriction. A centre-to-centre aperture with no van der Waals radius subtracted, as that
    function documents: it compares variants with each other and is wider than the space a metabolite
    actually has. An empty lining is NaN, never 0.0, and a 0.0 is a real lining atom on the axis.
    """
    import numpy as np  # noqa: PLC0415 - kept beside the only use, as the pyrosetta helpers are

    from bmcpore.rosetta.docking import _protein_chains, _residue_coords, pose_pore_frame  # noqa: PLC0415
    from bmcpore.rosetta.geometry import pore_diameter  # noqa: PLC0415
    from bmcpore.rosetta.variants import find_equivalent_residues  # noqa: PLC0415

    centroid, axis, _ = pose_pore_frame(pose, cfg.docking, ligand_resnum)
    chains = _protein_chains(pose, ligand_resnum)
    lining = [r for num in cfg.docking.pore_constraint_residues
              for r in find_equivalent_residues(pose, num, chains)]
    coords = (np.vstack([_residue_coords(pose, r) for r in lining]) if lining
              else np.empty((0, 3), dtype=float))
    return pore_diameter(coords, centroid, axis)


def _write_table(path: Path, rows: list[dict], columns: list[str]) -> None:
    """A table, atomically. Checkpoint strings are written as they are, so an empty field stays empty."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n",
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


# ── promotion ─────────────────────────────────────────────────────────────────────────────────────

def contacts_without_interface(rows: list[dict]) -> list[dict]:
    """The rows whose two measures disagree: real contacts and no interface energy at all.

    ``count_contacts`` is a 4.5 Å geometric test; ``interface_dg`` comes from
    ``InterfaceAnalyzerMover``, which reports no interface at all. Atoms inside the cutoff with no
    interface to score is a grazing placement, and counting them is how the funnel ball's geometry
    gets audited over a campaign.

    **Kept, with a changed job, and not redundant.** It was first written to guard a *misreading*:
    the analyzer's 0.0 sentinel read as "binds very weakly". That misreading is now impossible —
    :func:`bmcpore.rosetta.docking.interface_dg` returns NaN, which this table writes as an empty
    field, so no reader can average it into real energies and no contrast can be built from it. What
    survives is the diagnostic: the two measures disagreeing says the restraint put the ligand
    somewhere grazing, which is a fact about the restraint and not about the variant. A funnel
    campaign whose count is high has a restraint problem, and nothing else in the output says so.
    So the condition moved from "an exact 0.0" to "no energy at all" rather than being retired; it
    still fires on exactly the real case it was built from.
    """
    out = []
    for row in rows:
        contacts = row["contacts"]
        # An empty `contacts` would be a run that produced no pose, which is not a disagreement
        # between two measures: there is nothing to disagree about.
        if contacts == "" or int(contacts) <= 0:
            continue
        if row["interface_dg"] == "":
            out.append(row)
    return out


def check_apertures(rows: list[dict]) -> None:
    """Refuse a geometry table in which **nothing** could be measured. Pure.

    A single NaN aperture is "no data" for one variant and is a legitimate row. *Every* aperture being
    NaN is not one variant's missing measurement: it is the lining never having been found, which is a
    structural fault in the run rather than a result, and a sidecar of empty fields is
    formally-correct-but-useless output of exactly the kind this project's NaN rule is meant to stop.
    It is the NaN rule applied at the wrong altitude.

    The realistic cause is a config whose ``docking.pore_constraint_residues`` name residues the pose
    does not contain, so :func:`bmcpore.rosetta.variants.find_equivalent_residues` resolves no lining
    and :func:`bmcpore.rosetta.geometry.pore_diameter` is handed an empty array. Any other cause that
    leaves the whole lining unresolvable lands here too.

    **It is NOT a guard against losing the chains across stage 08's cached-pose round trip.** That was
    the suspicion this check was first proposed for, and it was measured and ruled out: a 3NGK
    assembly prepared by stage 06, repacked and written to ``poses/`` exactly as stage 08 writes it,
    reloaded with the same chains ``['A','B','C','D','E','F']`` and gave the same aperture,
    9.0143 Å, as the direct load (author's run). The round trip is safe; this guard is about other
    causes.
    """
    if rows and all(row["pore_diameter"] == "" for row in rows):
        raise RuntimeError(
            f"{STAGE}: not one of the {len(rows)} rows of {GEOMETRY_OUTPUT} has a measurable pore "
            f"aperture. One NaN is a variant with no data; all of them means the pore lining was "
            f"never resolved, which is a fault in the run and not a result. Check that "
            f"docking.pore_constraint_range names residues present in every chain of {PREPARED}."
        )


def promotion_key(position: int, site: str) -> str:
    """The key a promotion decision is reported under: ``"55@pore"``.

    A pair, because the decision belongs to a position **as screened at one site**. It cannot
    currently collide on the position alone: :func:`screen_tiers` returns only tiers at the primary
    tier's site, so every screen in one run shares one site. The site is kept for symmetry with
    ``_KEY``, where it is load-bearing, and because widening ``screen_tiers`` must not silently turn
    two decisions into one. JSON object keys are strings, so the pair is spelled rather than tupled.
    """
    return f"{position}@{site}"


def position_spread(spreads: list[float]) -> float:
    """A position's measured noise floor: the largest per-variant trial spread, NaN if none measured.

    The largest rather than the mean, because the floor a promotion must clear should be the worst
    convergence seen at the position; and a per-variant spread rather than one pooled over the
    position's variants, because pooling would fold the between-variant differences the promotion is
    testing for into the noise it is tested against. All-identical trials at every variant give 0.0,
    which is what :func:`bmcpore.scan.spread_is_degenerate` is asked about.
    """
    usable = [s for s in spreads if not math.isnan(s)]
    return max(usable) if usable else float("nan")


def _promotion_decision(wt_dg: dict[str, float], per_ligand: dict[str, list[float]],
                        spread: float, allow_degenerate: bool) -> dict:
    """Whether a screened position promotes, and the evidence for the answer.

    A position promotes when any screen ligand's best effect clears the position's own spread. A
    degenerate (exactly 0.0) spread refuses promotion unless ``allow_degenerate``: every trajectory
    agreeing exactly means the search did not explore, so ``should_promote`` would promote on any
    difference at all and the decision would rest on nothing.
    """
    degenerate = spread_is_degenerate(spread)
    votes = {lig: bool(should_promote(wt_dg.get(lig, float("nan")), dgs, spread))
             for lig, dgs in per_ligand.items()}
    refused = degenerate and not allow_degenerate and any(votes.values())
    return {
        "trial_spread": None if math.isnan(spread) else spread,
        "spread_is_degenerate": degenerate,
        "wild_type_interface_dg": {k: (None if math.isnan(v) else v) for k, v in wt_dg.items()},
        "would_promote": any(votes.values()),
        "refused_for_degenerate_spread": refused,
        "promoted": any(votes.values()) and not refused,
    }


# ── the selectivity contrasts ─────────────────────────────────────────────────────────────────────

def selectivity_rows(rows: list[dict]) -> list[dict]:
    """The within-site pairwise contrasts, one per (variant, site, tier, promoted) group. Pure.

    ``d_12pd_minus_pra`` and ``d_12pd_minus_prp`` are differences of interface energies docked at the
    SAME site. The hypothesis is that the funnel steers what the pore then admits, so a variant that
    binds the funnel while failing at the constriction is a result to report, not an inconsistency;
    a contrast taken across two sites would hide exactly that. A ligand that was not docked in a
    group (the screen tier docks 12PD alone) leaves its contrast **empty**, not 0.0.
    """
    groups: dict[tuple, dict[str, float]] = {}
    for row in rows:
        key = (int(row["residue_num"]), row["ref_aa"], row["mut_aa"], row["site"], row["tier"],
               row["promoted"])
        groups.setdefault(key, {})[row["ligand"]] = _float(row["interface_dg"])
    out = []
    for (pos, ref, mut, site, tier, promoted), dgs in groups.items():
        base = dgs.get(CONTRAST_LIGANDS[0], float("nan"))
        out.append({
            "residue_num": pos, "ref_aa": ref, "mut_aa": mut, "site": site, "tier": tier,
            "promoted": promoted,
            "d_12pd_minus_pra": _cell(base - dgs.get(CONTRAST_LIGANDS[1], float("nan"))),
            "d_12pd_minus_prp": _cell(base - dgs.get(CONTRAST_LIGANDS[2], float("nan"))),
        })
    return out


def geometry_rows(rows: list[dict]) -> list[dict]:
    """The aperture table: one row per variant, in table order. Pure.

    Refuses a variant whose rows disagree about the aperture. They cannot, because it is measured
    once per variant and copied; a disagreement would mean two different structures were docked under
    one variant's name, which is the thing the checkpoint's sidecar exists to prevent and worth
    failing on rather than picking a winner.
    """
    seen: dict[tuple[int, str], tuple[str, str]] = {}
    for row in rows:
        # Keyed on (residue_num, mut_aa), the same pair `run`'s measurement cache uses and the pair
        # this table is declared to be keyed on. `ref_aa` is CARRIED, not part of the key: the
        # reference residue at a position is a property of the position, so two values for it under
        # one key is the same kind of fault as two apertures and is reported the same way rather than
        # silently producing two rows for one variant.
        key = (int(row["residue_num"]), row["mut_aa"])
        value = (row["ref_aa"], row["pore_diameter"])
        if key in seen and seen[key] != value:
            raise RuntimeError(
                f"{STAGE}: variant {row['ref_aa']}{row['residue_num']}{row['mut_aa']} has two "
                f"different pore diameters or reference residues ({seen[key]!r} and {value!r}); its "
                f"rows did not come from one structure"
            )
        seen.setdefault(key, value)
    return [{"residue_num": pos, "ref_aa": ref, "mut_aa": mut, "pore_diameter": diameter}
            for (pos, mut), (ref, diameter) in seen.items()]


# ── the stage ─────────────────────────────────────────────────────────────────────────────────────

def run(cfg: RegimeConfig, io: StageIO, scope: str | None = None, *,
        dock: Callable = dock_variant, load_pose: Callable = _load_pose,
        measure_geometry: Callable = _measure_geometry,
        allow_promotion_on_degenerate_spread: bool = False) -> StageResult:
    """Dock the tiered plan; no-op when current. See ``bmcpore.stages`` for ``io``.

    ``scope`` defaults to ``io.scope`` (the CLI's ``--scope``), which has to be the scope stage 08
    scanned: the table this stage reads is named after it. Passing it explicitly still wins.

    ``dock``, ``load_pose`` and ``measure_geometry`` are the PyRosetta seams: production passes
    nothing and gets the real ones, and the stage logic is tested through fakes. ``dock`` is called
    exactly as :func:`bmcpore.rosetta.docking.dock_variant` is.

    ``allow_promotion_on_degenerate_spread`` permits a promotion decided against a spread of exactly
    0.0, i.e. against sampling that did not explore. It is off by default and the name is the whole
    of its documentation: nothing else changes with it.
    """
    scope = io.scope if scope is None else scope
    out = io.out_dir / OUTPUT
    sel_out, geom_out = io.out_dir / SELECTIVITY_OUTPUT, io.out_dir / GEOMETRY_OUTPUT

    # Every upstream artifact is checked BEFORE anything is read, because a dry run has to be able to
    # answer "what would this cost, and could it start?" on a tree where stage 08 has not run. Design
    # 10 makes dry-run costing a requirement rather than a nicety: this stage dominates the runtime,
    # so the question is usually asked before the inputs exist. A real run raises; a dry run reports.
    tier_ligands = {name: _ligands_of(cfg, tier) for name, tier in cfg.docking.tiers.items()}
    every_ligand = sorted({name for names in tier_ligands.values() for name in names})
    if not every_ligand:
        # A config with no tiers, or tiers naming no ligand, configures nothing to dock. Refused
        # here rather than running to a confusing end: there is no ligand to load the prepared
        # assembly with for the reference aperture, so without this the stage died on an IndexError
        # three hundred lines later. Empty output would be worse -- a docking.csv with no rows reads
        # as "nothing passes the pore", which is the project's central claim stated by accident.
        raise ValueError(
            f"{STAGE}: docking.tiers configures no ligand to dock "
            f"({len(cfg.docking.tiers)} tier(s)), so there is nothing for this stage to do. "
            f"Name at least one tier with at least one ligand, or run the pipeline with "
            f"--until 08_ddg_scan."
        )
    missing = _missing_inputs(io, scope, every_ligand)
    if missing:
        text = "; ".join(f"{path} is missing; run {stage} first" for path, stage in missing)
        if io.dry_run:
            return StageResult(STAGE, [], skipped=False,
                               meta={"dry_run": True, "would_run": False, "blocked_by": text})
        path, stage = missing[0]
        raise MissingUpstreamOutput(f"{STAGE}: {path.name} is missing; run {stage} first" + (
            f". Expected at {path}." if path.name.startswith("ddg_scan") else ""))

    df = _ddg_table(io, scope)
    variants, absent = _dockable(io, df)
    selected = sorted({int(n) for n in df["residue_num"]})
    plans = assign_tiers(cfg.docking, cfg.pore_positions, selected)
    jobs = _jobs(cfg, variants, plans)
    inputs = _inputs(io, scope, variants, every_ligand)
    params = _params(cfg, scope, jobs, allow_promotion_on_degenerate_spread)
    protocol = ScoreProtocol.from_config(cfg)

    reason = "forced" if io.force else _stale_reason(io, params, inputs)
    screens, parallel = screen_tiers(plans), parallel_tiers(plans)
    baselines = cfg.docking.promote and PRIMARY_TIER in plans

    def role(name: str) -> str:
        return PRIMARY_TIER if name == PRIMARY_TIER else ("screen" if name in screens else "parallel")

    tier_meta = {
        name: {
            "n_positions": len(plan.positions), "ligands": tier_ligands[name],
            "n_trajectories": plan.n_trajectories, "site": plan.site, "role": role(name),
            # The wild-type baseline this tier pays for: its own ligands at its own depth, and zero
            # for the primary tier and for a parallel-site tier, which is never promoted out of.
            "n_baseline_trajectories": (len(tier_ligands[name]) * plan.n_trajectories
                                        if baselines and name in screens and plan.positions else 0),
        }
        for name, plan in plans.items()
    }
    if reason is None:
        return StageResult(STAGE, [out, sel_out, geom_out], skipped=True,
                           meta={"scope": scope, "tiers": tier_meta, "n_jobs": len(jobs),
                                 "dry_run": io.dry_run, "would_run": False, **absent})
    if io.dry_run:
        return StageResult(STAGE, [], skipped=False,
                           meta={"dry_run": True, "would_run": True, "rerun_reason": reason,
                                 "scope": scope, "tiers": tier_meta, "n_jobs": len(jobs),
                                 "would_write": [str(out), str(sel_out), str(geom_out)], **absent})

    expected = json.loads(json.dumps({
        "scope": scope, "protocol": _protocol_dict(protocol), "docking": _docking_dict(cfg),
        "equivalent_chains": list(cfg.symmetry.equivalent_chains),
        "allow_promotion_on_degenerate_spread": allow_promotion_on_degenerate_spread,
        "inputs": {str(p): _sha256(p) for p in inputs},
    }))
    cp = _open_checkpoint(io, expected)
    invalidate(out)
    out.unlink(missing_ok=True)
    sel_out.unlink(missing_ok=True)
    geom_out.unlink(missing_ok=True)

    # One pose in memory at a time. Each (cached pose, ligand) pair is docked once, and the job order
    # below visits them one after another, so a one-entry cache is the whole of the saving a larger
    # one would give; holding every variant's pose would be hundreds of assemblies in RAM.
    loaded: dict[tuple, tuple] = {}

    def docked(job: DockJob, pose_path: Path) -> dict:
        """Dock one job and checkpoint the result the moment it exists."""
        cache_key = (str(pose_path), job.ligand)
        if cache_key not in loaded:
            loaded.clear()
            loaded[cache_key] = load_pose(pose_path, _params_path(io, job.ligand), protocol, cfg)
        pose, ligand_resnum = loaded[cache_key]
        variant = (job.residue_num, job.mut_aa)
        if variant not in diameters:
            # Once per variant, not once per row: the aperture is the protein's, and the ligand that
            # is about to be docked into this pose cannot change it.
            diameters[variant] = measure_geometry(pose, ligand_resnum, cfg)
        result = dock(pose, ligand_resnum, cfg.docking, protocol, job.n_trajectories, job.site)
        row = _row(job, result, diameters[variant])
        cp.append(row)
        rows[job.key] = row
        return row

    done = cp.done_keys()
    rows = {(int(r["residue_num"]), r["mut_aa"], r["ligand"], r["site"], r["tier"]): r
            for r in cp.rows()}
    # Resumed state: an aperture already recorded is not measured again. What guarantees it is the
    # SAME aperture is the sidecar, which hashes every cached pose and discards the checkpoint when
    # one changes; this line is what keeps a resume from paying for the measurement twice and from
    # writing a second reading of one variant into its row set.
    diameters = {(int(r["residue_num"]), r["mut_aa"]): _float(r["pore_diameter"]) for r in cp.rows()}

    for job in jobs:
        if job.key not in done:
            docked(job, _pose_path(io, job.ref_aa, job.residue_num, job.mut_aa))

    promotion, promoted_jobs = _promote(cfg, io, plans, tier_ligands, variants, done, rows,
                                        docked, allow_promotion_on_degenerate_spread)
    for job in promoted_jobs:
        if job.key not in done:
            docked(job, _pose_path(io, job.ref_aa, job.residue_num, job.mut_aa))

    every_row = list(cp.rows())
    table = [r for r in every_row if int(r["residue_num"]) != WILDTYPE_POSITION]

    # The wild-type reference aperture, unconditionally: the number every variant's aperture is read
    # against. When a screen forced the wild type to be docked it is already measured and cached;
    # otherwise it costs one pose load. The ligand it is loaded with is arbitrary and cannot matter,
    # because the aperture is measured over the pore lining's own protein atoms.
    wt_variant = (WILDTYPE_POSITION, WILDTYPE_MUT)
    if wt_variant not in diameters:
        wt_pose, wt_resnum = load_pose(io.out_dir / PREPARED, _params_path(io, every_ligand[0]),
                                       protocol, cfg)
        diameters[wt_variant] = measure_geometry(wt_pose, wt_resnum, cfg)
    wt_diameter = diameters[wt_variant]
    geometry = geometry_rows([
        {"residue_num": WILDTYPE_POSITION, "ref_aa": WILDTYPE_REF, "mut_aa": WILDTYPE_MUT,
         "pore_diameter": _cell(wt_diameter)},
        *table,
    ])
    check_apertures(geometry)
    disagreeing = contacts_without_interface(table)
    if disagreeing:
        logger.warning(
            "%s: %d of %d rows report contacts with no interface energy at all. The contact count "
            "is geometric (4.5 A) while InterfaceAnalyzerMover found no interface to score, so the "
            "ligand is in a grazing placement -- a fact about the restraint's geometry, not about "
            "the variant. A high count means the restraint needs looking at. "
            "First: %s%s%s %s at %s.",
            STAGE, len(disagreeing), len(table), disagreeing[0]["ref_aa"],
            disagreeing[0]["residue_num"], disagreeing[0]["mut_aa"], disagreeing[0]["ligand"],
            disagreeing[0]["site"])

    _write_table(out, table, COLUMNS)
    _write_table(sel_out, selectivity_rows(table), SELECTIVITY_COLUMNS)
    _write_table(geom_out, geometry, GEOMETRY_COLUMNS)
    write_manifest(out, inputs, params, {}, outputs=[out, sel_out, geom_out])
    _discard(io)
    return StageResult(STAGE, [out, sel_out, geom_out], skipped=False,
                       meta={"scope": scope, "tiers": tier_meta, "n_jobs": len(jobs),
                             "n_rows": len(table), "n_promoted_rows": len(promoted_jobs),
                             "promotion": promotion, "selected": selected,
                             "n_contacts_without_interface": len(disagreeing),
                             # None, not omitted, when the aperture could not be measured: this
                             # project represents "no data" rather than dropping the field, and a
                             # consumer of `meta` could not otherwise tell "not measured" from an
                             # older version of the stage. The same convention
                             # `_promotion_decision` uses for a NaN spread. NaN is not JSON, so the
                             # NaN becomes None here rather than travelling as one.
                             "wild_type_pore_diameter":
                                 None if math.isnan(wt_diameter) else wt_diameter,
                             "dry_run": False, "would_run": True, "rerun_reason": reason, **absent})


def _promote(cfg, io, plans, tier_ligands, variants, done, rows, docked,
             allow_degenerate: bool) -> tuple[dict, list[DockJob]]:
    """Decide promotions and return ``(per-position evidence, the redock jobs they earned)``.

    Returns ``({}, [])`` when ``docking.promote`` is off or every screen tier is empty — the shipped
    case, and not an error. A promotion needs a ``primary`` tier to redock into; a config that asks
    for promotion with a populated tier and no primary tier is refused rather than silently dropping
    the promotion. Only :func:`screen_tiers` may be lifted out of: a tier at another site is a
    parallel campaign, is reported as one, and gets no baseline.

    **Where the baseline's cost is charged.** One wild-type dock per screen tier per ligand of that
    tier, at that tier's own depth — so the cost belongs to the screen that needs it and is
    ``len(screens) x len(screen ligands) x screen depth`` trajectories, reported per tier as
    ``meta["tiers"][name]["n_baseline_trajectories"]``. It has to be the screen's depth: a
    25-trajectory variant compared against a 100-trajectory wild type is a comparison of two
    sampling depths. A parallel-site tier gets **no** baseline at all, which is where an earlier
    unbudgeted dock went: it was paid for outside every tier's budget to support a promotion that is
    now refused on principle, so the cost is removed rather than relocated.
    """
    if not cfg.docking.promote:
        return {}, []
    if PRIMARY_TIER not in plans:
        populated = sorted(n for n, plan in plans.items() if plan.positions)
        if populated:
            raise ValueError(f"{STAGE}: docking.promote is on and tier(s) {populated} have positions, "
                             f"but there is no {PRIMARY_TIER!r} tier to redock them at")
        return {}, []
    screens = {name: plans[name] for name in screen_tiers(plans) if plans[name].positions}
    if not screens:
        return {}, []
    primary = plans[PRIMARY_TIER]
    primary_ligands = tier_ligands[PRIMARY_TIER]
    by_position: dict[int, list[tuple[int, str, str]]] = {}
    for pos, ref, mut in variants:
        by_position.setdefault(pos, []).append((pos, ref, mut))

    promotion: dict[str, dict] = {}
    jobs: list[DockJob] = []
    for name, plan in screens.items():
        ligands = tier_ligands[name]
        for site in tier_sites(cfg, name):
            wt_dg = {}
            for ligand in ligands:
                job = DockJob(WILDTYPE_POSITION, "", WILDTYPE_MUT, ligand, site, name, False,
                              plan.n_trajectories)
                row = rows.get(job.key) if job.key in done else None
                if row is None:
                    row = docked(job, io.out_dir / PREPARED)
                wt_dg[ligand] = _float(row["interface_dg"])
            for pos in plan.positions:
                group = [rows[(p, m, lig, site, name)]
                         for p, _, m in by_position.get(pos, []) for lig in ligands
                         if (p, m, lig, site, name) in rows]
                if not group:
                    continue
                spread = position_spread([_spread_of(r) for r in group])
                per_ligand: dict[str, list[float]] = {lig: [] for lig in ligands}
                for r in group:
                    per_ligand[r["ligand"]].append(_float(r["interface_dg"]))
                decision = _promotion_decision(wt_dg, per_ligand, spread, allow_degenerate)
                decision["tier"] = name
                decision["site"] = site
                # Keyed on (position, site), not on position. The site cannot vary within this
                # loop today -- `screen_tiers` returns only tiers at the primary tier's site -- so the
                # pair is not what makes the key unique; `assign_tiers` keeping positions disjoint
                # within a site is. The site is in the key so that widening `screen_tiers` cannot
                # silently make one decision overwrite another, which for a
                # `refused_for_degenerate_spread: True` would drop the refusal the guard exists to
                # make visible.
                promotion[promotion_key(pos, site)] = decision
                if decision["promoted"]:
                    jobs.extend(
                        DockJob(p, ref, mut, lig, site, PRIMARY_TIER, True, primary.n_trajectories)
                        for p, ref, mut in by_position.get(pos, []) for lig in primary_ligands)
    return promotion, jobs


def _spread_of(row: dict) -> float:
    """A screened row's own trial spread, as the checkpoint recorded it.

    Fewer than two usable trajectories is no spread at all (NaN, never 0.0), which is
    :func:`bmcpore.rosetta.protocol.trial_spread`'s rule and not a second one here.
    """
    return _float(row["trial_spread"])
