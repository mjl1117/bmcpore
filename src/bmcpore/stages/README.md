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
| `s09_dock_ligands.py` | The tiered saturation docking, the ligand selectivity contrasts and the per-variant pore aperture: `selected` comes from stage 08's table for the configured scope (never from stage 04), clash-dominated and unscored variants are absent rather than zero, each tier docks at its own `site` with `docking.mode` as the default, and `docking.promote` switches on redocking a screened position at primary depth, refused on a degenerate (exactly 0.0) trial spread. Writes `docking.csv`, `docking_selectivity.csv` (within-site contrasts) and `docking_geometry.csv` (the constriction per variant, its own table rather than a column repeated across a variant's nine rows). Resumable through a checkpoint stamped with the protocol, the tiers and the hash of every cached pose |
