# docs/design/

Design documents, each approved before the code it describes was written. One per phase of work.

They record the state of the existing work, the decisions taken, the alternatives rejected and
why, and the questions left open. They are kept after implementation because they hold reasoning
the code does not: why a ddG protocol converges by trial count instead of by a longer relaxation,
or why a measured baseline was discarded.
Every fenced YAML block in this directory is type-converted against the real schema by
`tests/test_repo_docs.py`. Two examples shipped here that could not load, so the blocks are now
checked rather than trusted.


| File | Covers |
|---|---|
| `2026-12-08-rosetta-stages-design.md` | Stages 06–11: structure preparation, ligand parameterisation, saturation ddG, tiered pore docking, the MPNN predictor, epistasis |
