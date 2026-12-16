# src/bmcpore/stages/

One module per pipeline stage, named for its position in the order, plus the registry the CLI
reads.

The stage contract lives in `__init__.py` and that docstring is the authority: what `run()`
receives, what `--force` and `--dry-run` mean, when a stage may skip, and the invariant that
`StageResult.outputs` only ever names files that exist. Adding a stage is one import and one
registry entry.
The numeric prefix is the run order and the registry in `__init__.py` is what the CLI reads, so a
stage is reachable only once it is registered. A stage writes its manifest last, which is what
makes the manifest a commit marker rather than a progress note.


| File | Holds |
|---|---|
| `__init__.py` | The `STAGES` registry and the stage contract |
| `common.py` | `StageIO`, atomic CSV and JSON writes, manifest path helpers |
| `s01_fetch_homologs.py` | UniProt reference plus UniRef50 cluster members |
| `s02_align.py` | Alignment, with the pairwise fallback refused unless opted in |
| `s03_conservation.py` | The per-position conservation table |
| `s04_select_targets.py` | Rank-based selection of the positions to scan |
| `s05_coevolution.py` | The MI-APC matrix and the top coevolving pairs |
| `s06_prepare_structure.py` | The RCSB assembly cleaned to six verified chains, with the configured back-mutations applied |
| `s07_ligand_params.py` | The configured ligands as Rosetta params, from PubChem 3D records and the user's own `molfile_to_params.py`; the index (gitignored under `out/`, publishable in principle) holds CIDs and hashes, never a params body |
| `s08_ddg_scan.py` | The saturation ddG scan at two scopes (`selected` = the pore positions only, `all` = every resolvable position): 19 substitutions per position against a wild-type baseline, resumable through a protocol-stamped checkpoint, clash-dominated rows kept, relaxed mutant poses cached under `out/<regime>/poses/` for stage 09. `run()` takes `scope`, which defaults to `io.scope` — the CLI's `--scope`, itself `selected` by default — so the registry entry, called as `run(cfg, io)`, scans whatever the command line asked for. An unknown scope is refused by `output_for`, naming the valid ones |
| `s09_dock_ligands.py` | The tiered saturation docking, the ligand selectivity contrasts and the per-variant pore aperture: `selected` comes from stage 08's table for the scope this stage was given (`io.scope`, the CLI's `--scope`, or an explicit argument; never from stage 04), and the stage refuses to run when that scope's table is absent rather than docking an empty plan, clash-dominated and unscored variants are absent rather than zero, each tier docks at its own `site` with `docking.mode` as the default, and `docking.promote` switches on redocking a screened position at primary depth, refused on a degenerate (exactly 0.0) trial spread. A promotion may only lift out of a tier at the *primary tier's own site*: a tier at another site is a parallel campaign asking a different question, is reported as one, and is never promoted out of. Writes `docking.csv`, `docking_selectivity.csv` (within-site contrasts) and `docking_geometry.csv` (the constriction per variant, its own table rather than a column repeated across a variant's nine rows). Resumable through a checkpoint keyed on `(residue_num, mut_aa, ligand, site, tier)` and stamped with the protocol, the tiers and the hash of every cached pose |

### Reading a zero-contact funnel row of `docking.csv`

The funnel restraint is a ball, and a ball is the wrong shape for a funnel: at least about 15% of it on PduA and 18% on PduJ is bulk solvent above the shell (floors, not the figures themselves — see `bmcpore.rosetta.docking.funnel_ball`). A ligand that drifts up there touches no protein and scores no interface, which reads exactly like a genuine non-binder. So `contacts` is reported on every row, and in the funnel mode it is what separates the two:

| `site` | `contacts` | `interface_dg` | What it means |
|---|---|---|---|
| `funnel` | `0` | empty | **The ligand left the protein** — it is in the solvent part of the restraint ball. A property of the restraint's geometry, not a measurement of the variant, and not evidence that the variant does not bind. The placement fields still describe where it went, because that is the result in this case |
| any | `>= 0` | a number | The energy is a result about the variant, however weak. The ordinary row. `contacts == 0` beside a real energy is **not** a contradiction — the analyzer's interface definition is not the 4.5 Å heavy-atom cutoff, so it can score an interface the geometric test does not register. Measured on this project's own cone fixture at `contacts = 0`, `interface_dg = 0.019829` |
| any | `> 0` | empty | **The two measures disagree: a grazing placement.** `contacts` is a 4.5 Å geometric test, while `InterfaceAnalyzerMover` found no interface to score. Measured on wild-type 3NGK with 12PD in funnel mode: 2 contacts and no interface. The stage counts these rows (`meta["n_contacts_without_interface"]`) and logs a warning — not to guard a misreading, which the empty field now does, but to audit the restraint: a high count means the restraint is putting ligands somewhere grazing |
| any | empty | empty | No trajectory produced a pose, so there is nothing to describe. Not `0`, and not `False` for `on_concave_face`. Unreachable through `dock_variant`, which always runs at least one trajectory; it stays here because it is `DockResult`'s declared state |

`contacts` is what separates the three no-energy rows from each other, and the energy is what
separates them from the ordinary row: an empty `interface_dg` appears in three of the four, and
`contacts == 0` in two. **An empty `interface_dg` is never a measured zero.** `InterfaceAnalyzerMover` returns
`0.0` when it finds no interface, and `bmcpore.rosetta.docking.interface_dg` used to pass that
through; it now returns NaN instead, decided on the analyzer's own `get_num_interface_residues()`
report and never on the returned number. The old `0.0` was the worst possible value to leave in: an
average or a selectivity contrast folded "the analyzer found nothing" in as the strongest possible
non-binding. Fixing it at the source needed no arithmetic change in the stage — NaN propagates
through the subtraction, so `docking_selectivity.csv` now leaves such a contrast empty by itself.

A measured example, so the table is not only a description. Wild-type 3NGK prepared by stage 06, 12PD
from stage 07, all three modes at **2 trajectories and 50 MC cycles** — a spot check, not a
production row (author's run):

| `site` | `interface_dg` | `contacts` | r from axis | `on_concave_face` |
|---|---|---|---|---|
| `pore` | −4.29 | 6 | 1.17 Å | `False` |
| `funnel` | none found | 2 | 6.26 Å | `True` |
| `unconstrained` | none found | 0 | 17.46 Å | `False` |

Pore mode binds on the real hexamer. Worth stating because the only `rosetta`-marked docking run in
the test suite is on a synthetic cone fixture where the ligand drifts off the protein — that is the
fixture having no binding site, not the protocol.

### `docking_geometry.csv`

One row per docked variant, keyed on `(residue_num, mut_aa)`, **plus the wild-type reference aperture
first**, at `residue_num` 0 with an empty `ref_aa` and `mut_aa`. The reference is unconditional: a
table of variant apertures with nothing to read them against cannot say which substitutions open the
pore and which close it. Prepared 3NGK's own aperture over the 37–41 lining of all six chains is
9.01 Å (author's run).

A single empty `pore_diameter` is one variant with no data and is a legitimate row. **Every** aperture
being empty is refused: that is the pore lining never having been resolved — realistically a
`docking.pore_constraint_range` naming residues the pose does not contain — which is a fault in the
run rather than a result. It is explicitly *not* a guard against chains being lost across stage 08's
cached-pose round trip; that was measured and ruled out (same six chains, same 9.01 Å aperture
after a repack-and-`dump_pdb` round trip).

