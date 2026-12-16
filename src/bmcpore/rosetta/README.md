# src/bmcpore/rosetta/

The scoring protocol that every Rosetta scoring call is parameterised by, and the modules that
score variants and dock ligands with it. `__init__.py`, `protocol.py` and `geometry.py` are pure.
The rest reach PyRosetta, but **every module here imports with no licence present** -- PyRosetta is
imported lazily, inside the functions that use it -- so each of them loads on a machine without a
licence and fails only when asked to do the work. `tests/test_rosetta_session.py`,
`tests/test_rosetta_variants.py` and `tests/test_rosetta_docking.py` each assert it for their own
module. PyRosetta is licensed and absent from CI, so the tests that need a real install are marked
`rosetta` and deselected from the default run (see `docs/testing.md`).
Nothing in this directory writes to disk -- no module here opens a file, dumps a pose or makes a
directory. Scoring and docking return values; the stage modules own every output, which is what
lets a scoring call be tested without a filesystem.


| File | Holds | Touches PyRosetta |
|---|---|---|
| `__init__.py` | The package docstring only; no re-exports | no |
| `protocol.py` | `ScoreProtocol`, the frozen settings every score depends on; `VariantScore`; `classify_clash` and `trial_spread` | no |
| `session.py` | Install discovery (`rosetta_database()`, `find_molfile_to_params()`) and a once-only `init_session()`. PyRosetta is imported lazily, so the module loads without a licence | yes |
| `variants.py` | `score_variant()` and the mutation primitive, used for both baseline and mutant | yes |
| `geometry.py` | Pore axis, distance to the axis, pore diameter, which face is concave, what is inside the funnel | no |
| `docking.py` | `dock_variant()` in three modes (pore, funnel, unconstrained), with the restraints stripped before scoring and unable to be scored | yes |
