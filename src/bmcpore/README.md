# src/bmcpore/

The package. Modules are split by responsibility; the pipeline stages that compose them are in
`stages/`.
`cli.py` is the only module here that imports from `stages/`. Everything else is imported *by* the
stages, so the dependency runs one way and a stage can be read without reading the CLI.


| Path | Holds |
|---|---|
| `__init__.py` | Package version and public re-exports |
| `cli.py` | The `bmcpore` command: builds a `StageIO` — `--out`, `--force`, `--dry-run`, `--from-file`, `--scope` — and calls a stage's `run()` |
| `config.py` | The regime config schema and `load_config()`. Every YAML key is typed here |
| `fasta.py` | FASTA reading and writing, and locating the reference by header field |
| `uniprot.py` | UniProt and UniRef queries |
| `align.py` | Aligner discovery, invocation and version capture |
| `conservation.py` | Shannon entropy, mutability, conservation and relative entropy |
| `targets.py` | Rank-based target selection and its vacuity guard |
| `coevolution.py` | Mutual information with the average-product correction |
| `validation.py` | Published residue claims and the evidence tag for each |
| `numbering.py` | The one rule for when a residue answers to a plain author number (no insertion code), shared by the pose lookup and the chain-content check |
| `structure.py` | Fetching the RCSB assembly, cleaning it to protein-only chains, verifying them against the config, and reverting crystallised mutations through the scoring primitive |
| `scan.py` | What gets computed, with no PyRosetta: variant enumeration, the primary and screen tiers, and the promotion rule against the screen's measured trial spread |
| `ligands.py` | PubChem 3D record fetch, SDF to molfile, and the seam that runs the user's own `molfile_to_params.py`. Vendors no Rosetta file |
| `io/` | Idempotence and resume helpers |
| `rosetta/` | The Rosetta scoring protocol and the PyRosetta-backed scoring and docking modules |
| `stages/` | One module per pipeline stage, plus the registry |
