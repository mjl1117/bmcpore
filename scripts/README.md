# scripts/

Standalone checks and one-off utilities. Nothing in `src/bmcpore/` imports from here, so a script
can be deleted without touching the pipeline.

They exist so that a claim made in the README or a docstring can be re-derived from the data by
someone who does not trust it. `tests/test_validation_scripts.py` and
`tests/test_verify_conservation.py` run several of them.
Run them as `python scripts/<name>.py`. The package installs one console entry point, `bmcpore`,
and none of these is part of it, so they work from a clone whether or not it has been installed.


| File | Does |
|---|---|
| `check_biology.py` | Re-derives the published residue identities and motifs from the alignment |
| `check_pore_columns.py` | Reports the family-wide residue distribution at the pore columns |
| `verify_conservation.py` | Recomputes the conservation profile independently of the pipeline |
| `validate_alignment.py` | Structural checks on an alignment file |
| `robustness_dedup.py` | Recomputes the profile on clustered representatives to test redundancy sensitivity |
| `build_example_subset.py` | Regenerates the 50-sequence subset the worked example reads |
