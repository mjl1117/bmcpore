# Rosetta and predictor stages — design

**Status:** approved by the author 2026-12-08. Ready for an implementation plan.
**Date:** 2026-12-08
**Scope:** stages 06–11 of the `bmcpore` pipeline — structure preparation,
ligand parameterisation, saturation ddG, saturation ligand docking, a
transfer-learned MPNN predictor, and epistasis.

---

## 1. Goal and the scientific claim

The scientific contribution is **stage 09**: saturation mutagenesis combined
with constrained pore docking, testing whether ligand binding at the central
BMC-H pore depends on the primary sequence at the pore *and upstream of it*. (As scoped, the
scanned and docked set is the five pore residues; the "upstream" half is reachable only by a regime
that populates the screen tier, §5.2.)
Everything else exists to make that claim measurable — stage 08 produces the
relaxed mutant structures stage 09 docks into and the stability term the
result must be read against, and stage 10 learns a cheap surrogate from
stage 08's labels.

The engineering goal is to make this general: config-driven tools for
symmetric multi-chain assemblies rather than scripts bound to one structure
on one machine. No stage hardcodes a PDB id, chain set, residue position,
filesystem path, or environment name.

## 2. Non-goals

* Reproducing the author's existing ddG tables. Explicitly dropped — see §4.
* Binder design (RFdiffusion or otherwise). Out of scope by the project brief.
* Shipping any scored output, prediction set, figure, structure, or weight
  file. The repository ships code and configs.

## 3. What exists today

Surveyed from `~/Desktop/Pdu_PyRosetta`.

### 3.1 The docking work is nine parallel pipelines

The existing campaign covers three proteins (PduA, PduJ, EutM) × two sites
(K37, S40 in PduA numbering) × three ligands (12PD, propanal, propanoate) ×
100 trajectories, spread across separate notebooks and output directories:
`PduA_docking_mutants`, `PduA_propionaldehyde_docking`,
`PduA_propionate_docking`, and the PduJ and EutM equivalents, plus
`Propanediol_Docking.ipynb`, `Propionaldehyde_Docking.ipynb`,
`Propionate_Docking.ipynb`.

These are near-duplicates differing in a ligand and a path. The strongest
single argument for this design is that they collapse into one stage with a
ligand loop and a regime config. `PduA_Mutant_Docking.ipynb` additionally
builds its docking script by string-templating Python source and shelling out
per mutant; the port replaces that with a function.

Protocol parameters, read from the notebook and carried over verbatim as
config defaults:

| Parameter | Value |
|---|---|
| `PORE_RESIDUE_RANGE` | PduA (37, 41), PduJ (36, 40): the YAML key `docking.pore_constraint_range`, an inclusive range that `load_config` expands to the five residues. The notebook's (38, 42) was off by one and was read as two anchor residues; it is a range |
| `TRANSLATION_RANGE` / `ROTATION_RANGE` | 2.0 Å / 45° |
| `CONSTRAINT_DISTANCE` / `STDEV` / `WEIGHT` | 5.0 Å / 1.0 / 10.0 |
| `MC_KT` | 1.0 |
| `N_TRAJECTORIES` | 100 |
| Flexibility | pore sidechains + binding site |
| Interface energy | `InterfaceAnalyzerMover` |

The pore *constraint anchor* and the pore *scanned positions* get
different config keys, although both currently hold the same five residues
(37-41 in PduA, 36-40 in PduJ; a test pins that they agree). The anchor is
written as an inclusive `[start, end]` range and expanded once at config
load, so `docking.pore_constraint_residues` is always the full list and no
consumer reads a raw pair. A range that does not cover `pore_positions` is a
`ConfigError`. Keeping the keys apart lets a regime anchor the restraint
away from what it scans without silently changing the other.

Readouts already implemented and worth preserving: `get_min_distance_to_pore`,
`get_ligand_rmsd`, `get_pore_rmsd`, `count_protein_contacts`,
`identify_binding_site_residues`, and `compute_solvation_dg(pore_diameter,
lining_aa)` — an analytical solvation estimate independent of Rosetta, which
makes it a genuine cross-check rather than a restatement.

### 3.2 The ddG baseline was corrected twice, and the real defect is untouched

Three successive WT baselines appear in the project:

| Vintage | WT baseline | Evidence |
|---|---|---|
| Original notebook | −651.6 REU, raw crystal energy | `fix_wt_baseline.py` header |
| First correction | −1320.5 REU, single globally relaxed WT | `dG_wt_REU` has exactly one distinct value across all 1673 rows |
| Second correction | 88 per-position local baselines, median −1198.4 REU | `dG_WT_local_REU` has 88 distinct values |

`PduA_SSM_ddg_rigorous.csv` and `PduA_SSM_ddg_local_relax.csv` are
numerically identical on `ddG_rigorous_REU` (zero differing rows); the latter
is a trimmed projection. The per-position baseline did what it claimed.

It is still not usable. Distribution of `ddG_rigorous_REU` over 1673 mutants
at 88 positions (residues 4–92):

| min | p05 | p25 | median | p75 | p95 | max |
|---|---|---|---|---|---|---|
| −26.2 | −5.7 | +10.4 | +33.8 | +135.4 | +1177.8 | +5594.3 |

76% of rows exceed +10 REU and 29% exceed +100 REU. Dividing by six for the
simultaneous-chain mutation leaves a median of +5.6 REU and the same tail.
Values in the hundreds-to-thousands of REU are `fa_rep` from sidechains never
successfully placed, not folding free energy: chi-only FastRelax with a frozen
backbone inside a 10 Å shell cannot resolve a bulky substitution at a packed
hexamer interface.

Two provenance notes, recorded because they bear on how much the surrounding
commentary should be trusted:

* `fix_wt_baseline.py` states the raw-crystal baseline made "nearly all
  mutations appear stabilizing". In the stored `_old` table, 0% are
  stabilizing and the mean is +329 REU. Description and data disagree.
* The two baseline corrections differ by ~670 REU; the clash tail spans
  ~5600 REU. A baseline shift moves every value together and is invisible to
  a rank correlation, while the clash tail reorders mutants *within* a
  position. The correction that received attention is an order of magnitude
  smaller than the defect that did not.

This matters for stage 09 directly: docking a ligand into a pore whose
sidechains were never resolved measures the clash, not the binding.

### 3.3 The MPNN predictor is trained on those labels

`BMC_ThermoMPNN.py` fine-tunes an MLP head on `PduA_SSM_ddg_rigorous.csv`,
with ProteinMPNN frozen and embeddings averaged over the six symmetric
copies. The 88-position scan exists to supply these labels — that is its
purpose, not a scientific endpoint.

Its labels are therefore the clash-dominated values above. Per-position
z-scoring, which the docstring describes, removes baseline offsets but not
the clash tail — it rescales exactly the reordering that is wrong.

Consequence: the predictor stage consumes the ddG stage's output rather than
a committed CSV, and runs after it.

### 3.4 Licensing hazards in the working directory

| File | Why it cannot ship |
|---|---|
| `12PD.params`, `PRA.params`, `PRP.params` | Format and atom typing derive from the Rosetta database |
| `molfile_to_params.py` | A Rosetta tool script |
| `*_fixed.pdb`, AlphaFold models | Structures and large binaries (brief constraint 5) |
| `thermoMPNN_default.pt`, `vanilla_model_weights/` | Model weights (brief constraint 5) |

All are regenerable or fetchable; `.gitignore` already covers `*.pdb`,
`*.params`, `*.pt`, `*.pth`. ThermoMPNN is MIT (Kuhlman-Lab, 2023) and
`BMC_ThermoMPNN.py` imports it via `sys.path` rather than vendoring, so there
is no redistribution problem — only an attribution obligation.

### 3.5 Machine-specific values to lift into config

| Location | Value |
|---|---|
| `BMC_ThermoMPNN.py:55` | An absolute path to a ThermoMPNN checkout, `Path("<home>/Desktop/ThermoMPNN")` |
| `ligand_tools.py:23` | An absolute path into a conda environment, `<env>/.../pyrosetta/database` |
| `ligand_tools.py:16` | `molfile_to_params.py` resolved next to the script |
| `per_position_wt_baselines.py:58`, `run_ssm_pduj.py:25` | `CHAINS = ['A'..'F']` |
| `*:WT_PDB` | `"PduA_mutants/WT_3NGK.pdb"` |

Device selection in `BMC_ThermoMPNN.py:80` already follows MPS → CUDA → CPU
and carries over unchanged.

## 4. Central decision: one scoring function

Both prior corrections tried to make the WT baseline comparable to the
mutant. The structural fix is to make them *the same computation*:

```python
def score_variant(
    pose, position, target_aa, chains, protocol,
) -> VariantScore
```

Every score — baseline and mutant alike — comes from this function. The WT
baseline at position *i* is `score_variant(pose, i, wt_aa_at(i), ...)`; the
mutant is the same call with a different `target_aa`. ddG is the difference.

There is then no second code path that could use a different radius,
relaxation, chain set, or a globally rather than locally relaxed pose. The
bug class becomes structurally impossible rather than something to remember,
and it is directly testable (§7).

**The protocol converges, with no fallback.** Replication of the existing
tables is dropped, so no `as_published` branch exists:

1. **N independent packer trials** per variant from different RNG seeds,
   reporting the minimum total score.
2. **Sidechain minimisation after packing**, and backbone minimisation within
   the shell when `rosetta.backbone_minimization` is set.
3. **Per-row diagnostics**: trial spread, the `fa_rep` contribution, and a
   boolean `clash_dominated` read from the `fa_rep` term it claims to inspect.

Rows are never dropped; `clash_dominated` travels downstream the way
`fallback_used` and `low_n` already do in stages 01–03, and **gates stage 09**
— a mutant whose structure never resolved is not a docking target.

**Symmetry.** All equivalent chains are mutated simultaneously, carried from
`run_ssm_pduj.py`, as a config value rather than an assumption. Reported ddG
is for the assembly, with a per-chain value alongside it.

## 5. Stage set

| Stage | Produces | Notes |
|---|---|---|
| `06_prepare_structure` | cleaned, back-mutated assembly | Fetches `structure.pdb_id`; applies `back_mutations` (PduJ's 5D6V is the K25A crystal, reverts to K); asserts `n_chains` |
| `07_ligand_params` | `.params` per ligand | PubChem SDF by CID → OpenBabel → the **user's own** `molfile_to_params.py`, located in their Rosetta install. Actionable failure if absent; never shipped |
| `08_ddg_scan` | per-variant ddG, diagnostics, **relaxed mutant poses** | Dual scope (§5.1). Poses are cached, gitignored, and consumed by stage 09 |
| `09_dock_ligands` | per-variant, per-ligand interface ΔG + geometry | **The centrepiece** (§5.2) |
| `10_mpnn_ddg` | predicted ddG | Optional; needs the user's own ThermoMPNN checkout and weights. Trains on stage 08's full-scope output |
| `11_epistasis` | pairwise interaction terms | Additivity residuals over both stage 08 ddG and stage 09 interface ΔG |

Each follows the existing stage contract unchanged: `run(cfg, io)`, manifest
written last as the commit marker, inputs *and* outputs hashed, fresh output
a no-op, `--dry-run` answering without launching a subprocess.

### 5.1 Stage 08 has two consumers and therefore two scopes

* `scope: all` — every resolvable position (88 in PduA): a standard reference residue present in
  every equivalent chain. This is not `scan.resolve_positions("all")`, which is pore ∪ selected. Exists to supply
  stage 10's training labels.
* `scope: selected` — the pore positions (`pore_positions`: 37-41, KIGSG, in PduA), and
  nothing else. This is the stability term for the epistasis and docking analysis. The name is
  historical: it is **not** the stage-04 quantile selection (42 of 94 at `targets.quantile: 0.55`),
  which governs stage 04's own table and no longer this scope. An earlier draft of this section
  scanned those 42; the pore is five residues, and the 42 was a compute budget, not a measurement.

These are different artifacts, not a default to choose between: outputs are
keyed by scope (`ddg_scan_<scope>.csv`), and `scope` enters the manifest
params so currency is tracked per scope. Resumability is a hard requirement
— a scan that dies at position 60 of 88 must not restart from scratch.

### 5.2 Stage 09, and the compute problem

The scanned and docked positions are the five pore residues, 37-41 (KIGSG, verified against the
committed P0A1C7 reference; PduJ's are 36-40, KIGSG in H9L478). An earlier draft extended
the position set to the 42 stage-04-selected positions, "at and upstream of" the pore, and
costed it at 252,000 trajectories. That figure and that scope are withdrawn: 42 came from the
`targets.quantile` compute budget, not from the biology, and the owner chose the pore alone.

| | positions | variants | ligands | trajectories | total |
|---|---|---|---|---|---|
| Earlier two-position run | 2 | 20 | 3 | 100 | 12,000 |
| Pore scope (this design) | 5 | 20 | 3 | 100 | **30,000** |
| Withdrawn 42-position extension | 42 | 20 | 3 | 100 | 252,000 |

The pore scope is 2.5x the earlier run and about an eighth of the withdrawn extension. Stage 08
costs 5 x 19 = 95 scored variants (plus 5 baselines) at `selected`, against 798 for the withdrawn
scope; `scope: all` is unchanged at 19 x 88 = 1,672. The three ways to spend a docking budget in
§9 are kept below because the tier machinery stays configurable.

**Readouts.** Per variant and ligand: interface ΔG from
`InterfaceAnalyzerMover`, scored with the plain score function (recorded
project decision), plus minimum distance to pore, ligand RMSD across
trajectories as a convergence measure, pore RMSD, and contact count. Harmonic
AtomPair pore constraints, anchored on the five residues the config's
`docking.pore_constraint_range` spans, are applied during docking and removed
before scoring, so the restraint does not enter the reported energy.

**Selectivity is the actual claim.** A mutant that binds all three ligands
more tightly has not changed pore selectivity. So the stage emits per-ligand
ΔG *and* the pairwise contrasts (12PD − propanal, 12PD − propanoate), which
is what a permeability-change hypothesis predicts.

**Pore geometry.** To test the "upstream" part of the hypothesis the analysis
needs each position's distance to the pore axis, which is not the
neighbour-count burial stage 03 already computes. Stage 09 emits it so the
effect can be tested against distance rather than against a pore/non-pore
dichotomy. As scoped, every scanned position is a pore residue, so the
distance varies only within the five pore residues; the test against distance
becomes informative for the "upstream" half only for a regime that populates
the screen tier. The result must be reported at that resolution, not as a
test of upstream positions.

### 5.3 Docking runs in three modes, because the pore is not the only site worth asking about

The pore-constrained mode asks whether a metabolite fits the constriction. That is the headline
question, but it is not the only one the structure poses.

Measured on 3NGK with the pipeline's own geometry module: along the concave axial direction the
protein surface falls from +15.2 Å at the rim to −1.1 Å at the axis, against about 6 Å of recession
on the convex side. The shell is only 5.8 Å thick on the axis and roughly 28 Å at the rim. That
bowl is the funnel, and the constriction sits just below the mid-plane with the funnel opening
above it — so a substrate reaches the pore by descending the funnel first. The funnel is
hypothesised to steer it there.

Two numbers for the funnel's size appear below and they measure different things, so they are
distinguished here once: **+15.2 Å** is the highest *all-atom* surface point in a fixed 15–18 Å
radial bin, while the **depth** used to size the restraint is the highest *backbone* atom within
the funnel radius — 13.08 Å on PduA, 14.19 Å on PduJ. Backbone, because a side chain at the funnel
mouth belongs to a residue the scan mutates, and a funnel whose measured geometry moves with the
residue under test confounds the comparison the stage exists to make.

**The funnel is not the same size in the two regimes, and it does not open the same way.** Its rim
is ~16 Å on PduA (3NGK) and ~20 Å on PduJ (5D6V), taken as the radius at which the concave surface
stops rising; PduJ is therefore wider in proportion to its depth — 25% more radius against 8% more
depth. And the two open on *opposite* sides of their own axes: PduA's concave face is +axis, PduJ's
is −axis. That is not a contradiction, because the axis sign is an arbitrary convention fixed
independently in each structure, and it is the strongest argument for computing the face rather
than assuming it. Two homologous hexamers, opposite answers, and the quantity a shortcut would
have read is meaningless in both.

What charges that funnel is K37 — the first residue of the scanned 37–41 span. Its side-chain tip
sits at 8.87 Å from the axis and +5.02 Å along it, above the constriction and inside the funnel
mouth. PduJ's equivalent, K36, sits markedly further out at 12.08 Å, so the funnel's positive
charge is placed differently in the two proteins — a real difference between them, and one that
bears on the steering hypothesis. Of the seven lysines in the chain, it is the only one in the funnel throat: K12 and K72
point out of the convex face, K26 and K55 sit at the lateral tiling edge, and K86 and K90 line the
funnel's outer rim. So the pore residue and the funnel residue are the same residue, and the
existing scan scope already covers it. No extra positions are needed, which is worth saying plainly
because a reader would otherwise expect a separate funnel residue set.

The three modes:

| Mode | Restraint | Question it answers |
|---|---|---|
| `pore` | ligand held near residues 37–41 | does the metabolite fit the constriction? |
| `funnel` | ligand free inside a sphere on the concave face | does the funnel bind, and so plausibly steer, the metabolite? |
| `unconstrained` | none | where does the metabolite bind if no hypothesis is imposed? |

Two consequences for the implementation. First, "the concave face" is a *directional* claim, and
the pore axis's sign is an arbitrary convention with no physical meaning — so the face must be
derived from the structure (the direction in which the surface recedes further as the in-plane
radius falls), never from the sign of an eigenvector. Second, the unconstrained mode must not
silently inherit the pore restraints. That failure would present as a successful global search that
was in fact pinned to the pore, which is why a test asserts the unconstrained pose carries no
constraints at all.

**The funnel restraint is a sphere, which is the wrong shape for a funnel, and the repo says so.**
Rosetta's restraints measure distance to points, not to a line or a surface, so a cone or a disc
would need a virtual residue on the axis — and that shifts pose numbering, which would break
residue indexing across the whole pipeline, the 37–41 scan included. A sphere spanning the funnel's
radial extent necessarily spans twice that vertically, while the funnel is shallower than it is
wide, so part of the ball is always bulk solvent above the shell. The radii are therefore chosen by
an explicit criterion — the largest on a 0.5 Å grid whose volume above the structure is at most
20% — giving 8.0 Å on PduA and 9.0 Å on PduJ, at which **at least 15.1% and 17.6% of the free
volume is still solvent**. "At least", because the share is measured against the highest backbone
atom while the surface dips toward the axis. The cost of that choice is radial reach: the outer
half of each funnel (beyond 8 Å of 16, and 9 Å of 20) lies outside the free region, so the
restraint biases toward the inner mouth where the pore lysines point and away from the rim.

Two things follow that a reader should not have to discover. Neither regime's funnel lysine is
inside its own ball — containment was once a requirement and is now only a reported measurement,
because on PduJ a ball containing K36 while clearing the constriction would need a 21.8 Å radius
inside a 20 Å funnel. And because a ligand drifting into that solvent scores no interface, stage 09
reports contact counts for funnel-mode runs, so "the ligand left the protein" stays distinguishable
from "this variant does not bind".

Selectivity contrasts are computed within a site and never across two. A variant that binds the
funnel well while failing at the constriction is a real result — the funnel steers what the pore
admits, and the two can disagree.

The unconstrained mode is its own tier in the compute budget rather than a ligand folded into the
pore tiers: with no restraint it needs far more sampling per variant to find any site reliably, so
folding it in would multiply the cost of every tier.

**That required a correction, recorded here because this section asserted something the code could
not do.** As first written, a tier's position sets were owned exclusively — `assign_tiers` refused
any position claimed by two tiers — so "the unconstrained mode is its own tier" over the same pore
positions as the pore tier was unimplementable, and a campaign could only ask one of the three
questions. Ownership is now keyed on `(position, site)`: docking one position twice at the *same*
site is still refused as paid-for duplication, while the pore question and the blind question asked
of one variant are two tiers with two trajectory budgets. A tier carries its own `site`, one of
`DOCK_MODES`, and omitting it takes `docking.mode`; the site is resolved before ownership is
decided, so two site-less tiers over one position still collide exactly as they did before. A
per-tier *list* of sites was rejected: every site on a tier would share that tier's one trajectory
count, which is the whole reason the unconstrained mode is a separate tier.

## 6. Config additions

The block below is the shipped `pdua.yaml` shape (PduJ's numbers are PduA's
less one). `pore_positions` and `hypothesis_pair` are top-level keys.

```yaml
pore_positions: [37, 38, 39, 40, 41]   # the scanned set (five residues, KIGSG)
hypothesis_pair: [37, 40]              # the one coevolution claim stage 05 records
symmetry:
  equivalent_chains: [A, B, C, D, E, F]   # mutated simultaneously
rosetta:
  score_function: ref2015
  repack_radius: 10.0
  n_trials: 20
  backbone_minimization: true
  clash_fa_rep_fraction: 0.5
  seed: 2026
docking:
  pore_constraint_range: [37, 41]   # inclusive range, expanded at load to the five residues;
                                    # a separate key from pore_positions, and a ConfigError if it
                                    # does not cover them
  constraint_distance: 5.0
  constraint_stdev: 1.0
  constraint_weight: 10.0
  translation_range: 2.0
  rotation_range: 45.0
  mc_kt: 1.0
  tiers: {...}                      # see the tier block in the compute-budget section; a tier may
                                    # carry `site: pore|funnel|unconstrained`, and omitting it takes
                                    # `docking.mode`
  mode: pore                        # the question a tier that names no site of its own asks
  promote: true
# Planned for stage 10; not yet in the config schema (load_config rejects unknown keys):
# mpnn:
#   repo_path: null      # else $THERMOMPNN_DIR; stage skips if unset
#   weights: null
```

`pore_constraint_range` is a `[start, end]` pair in YAML only: `load_config`
expands it, so `DockingCfg.pore_constraint_residues` is always the full list
and no consumer reads a raw pair. `hypothesis_pair` is validated (two distinct
positions inside the reference) and is not derived from `pore_positions`.

No config path points inside a Rosetta install; the database is derived from
`pyrosetta.__file__` at runtime.

## 7. Validation strategy

Per the author's standing rule, tests establish that the biology is right —
not that outputs match a notebook. Each fails if the behaviour it names is
deleted.

1. **Null mutation.** A WT→WT variant gives ddG = 0 within trial spread.
   Mutating a residue to itself cannot change free energy.
2. **Baseline identity.** The per-position baseline is produced by the same
   function as the mutant, verified by asserting the call is made with the
   wild-type amino acid and the identical protocol object — not by comparing
   two numbers that happen to agree.
3. **Convergence.** Trial spread at N=20 is smaller than at N=1.
4. **Clash flag fires.** A buried small residue mutated to tryptophan with
   one trial and minimisation disabled sets `clash_dominated`; the full
   protocol sets it less often.
5. **Symmetry consistency.** At a solvent-exposed position with no
   inter-chain contact, assembly ddG ≈ N× the per-chain ddG. This uses a
   non-pore position as its fixture; the shipped scan scope does not include
   one, which is irrelevant to what the test establishes.
6. **Constraints do not leak into the score.** Interface ΔG for a given pose
   is identical with and without the constraint set attached, proving the
   restraint was removed before scoring. This is the docking analogue of the
   baseline bug: a restraint left in the score function would make every
   constrained mutant look better. The constraint set is the five expanded
   anchor residues, not a pair.

   **The identity must be asserted on a pose whose ligand actually contacts
   the protein, and the constrained score must be checked non-zero.** The
   first version of this test used a pose whose ligand touched nothing, where
   interface ΔG is 0.0 either way: the identity held between two zeros, and
   deleting the strip-before-scoring step left the test green. On a contacting
   pose the leak is unmistakable — +881.77 against −297,024,269 — and the sign
   is worth understanding, because it looks wrong. A harmonic restraint
   contributes positive energy, but `InterfaceAnalyzerMover` reports complex
   minus separated and builds the separated state by translating the partners
   about 1000 Å apart. The restraint energy (+297,075,640, i.e. 1000.11 Å per
   restraint) therefore lands in the reference state, and the subtraction is
   what makes the leak negative.

   **Attachment is not action.** Scoring the restraints is one of two ways this
   can go wrong; the other is restraints that are attached and then ignored.
   ref2015 weights the constraint terms at zero, so a sampling score function
   that never enables them leaves every restraint inert and collapses all
   three modes into the unconstrained one — with no test failing, unless a test
   asserts both that the weights are non-zero and that an attached restraint
   changes where the ligand ends up.
7. **Docking convergence.** More trajectories cannot yield a worse optimum,
   and a run with `n_trajectories: 1` reports no convergence measure rather
   than a fake one. Stated as a guarantee rather than as a trend on purpose:
   the obvious test — that RMSD spread shrinks between 2 and 25 trajectories —
   is not reliably true. Measured on the test fixture across five seeds and
   five definitions of spread, it held in only 9 of 25 combinations, because
   on a structure with no real binding site every trajectory scores within
   ~1 REU of zero, so "best-scoring" is noise and no placement measure can
   converge. The guarantee that does hold is deterministic: the seed sequence
   for N trajectories is a literal prefix of the sequence for M > N, and the
   kept result is a minimum over usable trials, so a larger run explores a
   superset and cannot do worse. That is stronger than the trend it replaces,
   because it holds for every seed rather than on average.
8. **Determinism.** Same seed, same result, bit for bit.
9. **Resumability.** An interrupted scan restarted produces the same table as
   an uninterrupted run.

Config pins that guard the five-residue pore: each regime's `pore_positions`
and `hypothesis_pair` are read against that regime's own reference sequence
(KIGSG; the pair is K and S); the restraint range expands to exactly the pore
residues; and the restraint residues equal `pore_positions` today, so a later
divergence of the two keys is a visible decision.

Deliberately **not** asserted: any ddG or ΔG rank, any pore/non-pore
comparison, any correlation with experiment, any agreement with the existing
CSVs, any value of the hypothesis pair's coevolution score, or that binding
varies with distance from the pore. That last one is
the hypothesis under test — a test asserting it would make the pipeline
incapable of returning a negative result.

Stages 07, 09 and 10 need PyRosetta, network access, or external weights.
They use the existing `network` / `slow` markers so the default test run
stays hermetic, and PyRosetta-dependent paths are tested through seams rather
than by requiring a licensed install.

## 8. Licensing restatement

PyRosetta is licensed and not redistributable. No Rosetta database file,
weight set, params file, or tool script is committed. The README states that
users need their own licence — free for academic and non-commercial use from
the Rosetta Commons — and links to it. Stage 07 generates params from public
PubChem records using the user's own Rosetta tooling; stage 10 requires the
user's own ThermoMPNN checkout and credits it as MIT (Kuhlman-Lab, 2023).
PyRosetta is imported lazily, inside functions, never at module scope, and no
structure, weight or large binary is committed.

## 9. Stage 09 compute budget — decided: tiered (A)

The repository needs correct, runnable code; the author does not have to run
the full campaign for the repo to be complete. This sets the pipeline's
documented defaults, not an obligation to spend trajectories.

**Decision: tiered, and for PduA and PduJ the screen is empty.** Full depth and all ligands at
the pore positions, a cheaper screen across any remaining selected positions, with promotion.
Because stage 08's `selected` scope is the pore alone, `selected_minus_pore` resolves to nothing
and only the primary tier runs. An empty tier is a legitimate state, not an error: `assign_tiers`
keeps it, empty; `should_promote` on no variants is False; and no promotion decision is reported
for a position that was never screened. The screen and `promote` stay in the config for a regime
that scans more than its pore.

```yaml
docking:
  tiers:
    primary:                     # the sharpest form of the claim
      positions: pore            # from pore_positions
      ligands: all
      n_trajectories: 100
    screen:                      # the "upstream" extension
      positions: selected_minus_pore
      ligands: [12PD]
      n_trajectories: 25
    wide:                        # the unconstrained search, its own tier
      positions: pore
      site: unconstrained
      ligands: [12PD]
      n_trajectories: 500
    promote: true
```

Two keys there are worth pausing on. `promote` is a plain boolean, not a nested block — an earlier
draft of this document showed `promote: {enabled: true}`, which the schema never accepted. And
`site` is what makes a second tier at the *same positions* legal: tier ownership is keyed on
`(position, site)` rather than on position alone, so `wide` may claim the pore residues that
`primary` already claims because it asks a different question of them. Two tiers at the same
position *and* the same site are still refused, which is the check that catches a genuine
double-claim. Without the site in that key the three modes could not run in one campaign at all,
and `wide`'s whole point — far more sampling, because nothing restrains the ligand — would have had
to collapse into `primary`'s budget.

Approximate cost for the pore scope: 30,000 trajectories primary + 0 screen = 30,000. (With the
withdrawn 42-position scope it would have been ~12,000 + ~19,000 ≈ 31,000 against 252,000 for a
uniform full-depth run.)

**Promotion criterion.** A screened position is promoted to full treatment
when its best variant's interface ΔG differs from wild type by more than the
screen's own convergence spread at that position. Promotion is therefore
gated on exceeding measurement error rather than on a chosen effect size:
there is no threshold constant to defend, and a position with noisy docking
cannot be promoted on noise alone. The spread comes from the per-trajectory
ΔG distribution the screen already records, so no extra computation is
needed, and the criterion is testable — a synthetic position whose variants
all sit inside the spread must not be promoted.

Rejected alternatives: a uniform 25-trajectory run over a wider position set
(weakens convergence at the pore positions, where the claim is strongest), and
a single-ligand full-depth run (defers the selectivity contrast that §5.2
argues is the actual claim).

## 10. Risks

* **Stage 09 runtime** dominates everything. Resumability and `--dry-run`
  runtime estimation are not niceties here.
* **The clash tail may not fully close.** A frozen-backbone assembly has
  limited room regardless of trial count. Diagnostics are the hedge: the
  stage reports what it could not resolve rather than hiding it. Stage 09
  skipping clash-dominated mutants means a position can be partly unscored,
  which the output must represent as absent rather than as zero.
* **Stage 10 may show the predictor was learning artefacts.** If the MLP head
  trained on clash-dominated labels performed well by rank correlation, that
  result does not transfer to clean labels. A finding to report, not a defect.
* **The hypothesis may not survive.** Upstream positions may show no
  distance-dependent effect. The design must let that result through, which
  is why §7 refuses to test for it.

## 11. Remaining author decisions

1. Does EutM become a third regime config? Deferred out of this phase by
   default. The author has EutM docking work and a recorded decision about
   its pore constraints, so a third regime would be real evidence the config
   abstraction generalises beyond two near-identical paralogs — but it is
   additional scope, not a prerequisite.
2. Repository licence: `pyproject.toml` declares MIT; the institutional IP
   position is still unresolved. Does not block implementation.
