# src/bmcpore/stages/

One module per pipeline stage, named for its position in the order, plus the registry the CLI
reads.

The stage contract lives in `__init__.py` and that docstring is the authority: what `run()`
receives, what `--force` and `--dry-run` mean, when a stage may skip, and the invariant that
`StageResult.outputs` only ever names files that exist. Adding a stage is one import and one
registry entry.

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
| `s08_ddg_scan.py` | The saturation ddG scan at two scopes (`selected` = the pore positions only, `all` = every resolvable position): 19 substitutions per position against a wild-type baseline, resumable through a protocol-stamped checkpoint, clash-dominated rows kept, relaxed mutant poses cached under `out/<regime>/poses/` for stage 09. `run()` takes `scope`; the registry entry runs the default `selected` |
| `s09_dock_ligands.py` | The tiered saturation docking, the ligand selectivity contrasts and the per-variant pore aperture: `selected` comes from stage 08's table for the configured scope (never from stage 04), clash-dominated and unscored variants are absent rather than zero, each tier docks at its own `site` with `docking.mode` as the default, and `docking.promote` switches on redocking a screened position at primary depth, refused on a degenerate (exactly 0.0) trial spread. A promotion may only lift out of a tier at the *primary tier's own site*: a tier at another site is a parallel campaign asking a different question, is reported as one, and is never promoted out of. Writes `docking.csv`, `docking_selectivity.csv` (within-site contrasts) and `docking_geometry.csv` (the constriction per variant, its own table rather than a column repeated across a variant's nine rows). Resumable through a checkpoint keyed on `(residue_num, mut_aa, ligand, site, tier)` and stamped with the protocol, the tiers and the hash of every cached pose |

### Reading a zero-contact funnel row of `docking.csv`

The funnel restraint is a ball, and a ball is the wrong shape for a funnel: at least about 15% of it on PduA and 18% on PduJ is bulk solvent above the shell (floors, not the figures themselves — see `bmcpore.rosetta.docking.funnel_ball`). A ligand that drifts up there touches no protein and scores no interface, which reads exactly like a genuine non-binder. So `contacts` is reported on every row, and in the funnel mode it is what separates the two:

| `site` | `contacts` | `interface_dg` | What it means |
|---|---|---|---|
| `funnel` | `0` | `0.0` | **The ligand left the protein** — it is in the solvent part of the restraint ball. A property of the restraint's geometry, not a measurement of the variant, and not evidence that the variant does not bind |
| `funnel` | `> 0` | near `0.0` | The ligand is on the protein and the interface is genuinely weak. A result about the variant |
| any | empty | empty | No trajectory produced a number, so there is no pose to describe. Not `0`, and not `False` for `on_concave_face` |

