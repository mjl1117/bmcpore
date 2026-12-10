# src/bmcpore/rosetta/

The scoring protocol that every Rosetta scoring call is parameterised by, and the modules that score
variants and dock ligands with it. Only `protocol.py` and `geometry.py` are pure; `session.py` imports PyRosetta lazily, so it loads without it but cannot do its work. The others import
PyRosetta, which is licensed and absent from CI, so the tests that need it cannot run there.

| File | Holds | Touches PyRosetta |
|---|---|---|
| `__init__.py` | The package docstring only; no re-exports | no |
| `protocol.py` | `ScoreProtocol`, the frozen settings every score depends on; `VariantScore`; `classify_clash` and `trial_spread` | no |
| `session.py` | Install discovery (`rosetta_database()`, `find_molfile_to_params()`) and a once-only `init_session()`. PyRosetta is imported lazily, so the module loads without a licence | yes |
| `variants.py` | `score_variant()` and the mutation primitive, used for both baseline and mutant | yes |
| `geometry.py` | Pore axis, distance to the axis, pore diameter, which face is concave, what is inside the funnel | no |
| `docking.py` | `dock_variant()` in three modes (pore, funnel, unconstrained), with the restraints stripped before scoring and unable to be scored | yes |
