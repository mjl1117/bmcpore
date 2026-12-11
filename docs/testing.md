# Running the tests

This is the one `docs/` page that exists before the rest of the documentation. It is here because
"`pytest` is green offline" is a claim anyone should be able to reproduce, and on some machines it
cannot be reproduced without knowing which environment holds what.

## The easy case: one environment

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

`pip install -e '.[dev]'` brings Biopython, pandas, NumPy, SciPy, PyYAML, requests and pytest. It does
**not** bring a multiple-sequence aligner. Install MUSCLE 5 and, optionally, Clustal Omega
(for example `conda install -c bioconda muscle=5 clustalo`). The tests that need an aligner are
skipped when `muscle` / `clustalo` is not on `PATH`; nothing is stubbed.

## The split case: pytest in one environment, everything else in another

The reference development machine has two conda environments, and neither is sufficient alone:

| environment | has | lacks |
|---|---|---|
| `membrane-image` | `pytest` | Biopython, so the suite cannot even be collected (`bmcpore.align` imports Bio) |
| `pyrosetta_env` | Biopython 1.86, pandas, NumPy, PyYAML, requests, `muscle 5.3`, `clustalo 1.2.4` in its `bin/` | `pytest` |

The bridge borrows pytest from the first environment without installing anything into the second:
build a directory of symlinks to pytest and the packages it needs, and put it on `PYTHONPATH` for
the second environment's interpreter.

```
SHIM=/some/writable/dir/pytestpath      # any empty directory you control
SP=<membrane-image env>/lib/python3.11/site-packages
mkdir -p "$SHIM"
for m in _pytest iniconfig packaging pluggy py.py pygments pytest; do ln -s "$SP/$m" "$SHIM/$m"; done
```

then, from the repository root (every `<...>` is a placeholder for a path on your own machine —
no absolute path from a developer's machine belongs in a committed file, and
`tests/test_repo_docs.py` checks that none does):

```
cd <repo> && \
PATH=<pyrosetta_env>/bin:$PATH \
PYTHONPATH=$SHIM \
<pyrosetta_env>/bin/python -m pytest
```

`PATH` puts that environment's `muscle` and `clustalo` in front, so the aligner tests run for real.
`PYTHONPATH` supplies only pytest; the package under test is found through `tests/conftest.py`
(it adds `src/` when `bmcpore` is not installed).

Nothing here is a mock of a missing dependency. If a dependency is missing the suite fails to
collect, which is the correct outcome: a green run produced by stubbing Biopython would say nothing.

## What the default run deselects

`pyproject.toml` sets the default `addopts` to
`-q -m 'not network and not slow and not rosetta'`. Sixty-five tests are deselected:

| marker | count | what | why it is not in the default run |
|---|---|---|---|
| `network` | 11 | five in `tests/test_uniprot.py` and one in `tests/test_stages.py` that query UniProt/UniRef, three in `tests/test_structure.py` that fetch from RCSB, and two in `tests/test_ligands.py` that fetch from PubChem | they need the internet, a UniRef release that still returns what the test expects, RCSB still serving the 3NGK and 5D6V assemblies as six models, and PubChem still holding a 3D record for 1,2-propanediol and none for sodium chloride. A default run must work offline. |
| `slow` | 1 | `test_stage_02_with_the_shipped_config_reproduces_the_committed_alignment_byte_for_byte` in `tests/test_committed_inputs.py` | runs stage 02 (alignment) with real MUSCLE over all 1,082 homologs (`-align`, about four minutes) and compares the result with the committed alignment byte for byte |
| `rosetta` | 53 | Seventeen in `tests/test_rosetta_variants.py`: ten run a real packing protocol, and seven need a real pose, packer task or score function without packing anything. Thirty-two in `tests/test_rosetta_docking.py`, which dock a one-residue ligand into an in-memory cone assembly in all three modes and check that no restraint reaches the reported interface energy, that an interface the analyzer did not find is reported as no data rather than as its 0.0 sentinel, that the restraints the sampling score function does count change where the search ends up, that the unconstrained mode attaches none, that the concave face is read from backbone atoms only, and that the trajectories are independent. Then one in `tests/test_structure.py` and one in `tests/test_stage_06.py`, which revert a crystallised mutation on that same in-memory assembly; one in `tests/test_stage_08.py`, which runs stage 08's real scorer over the 19 substitutions at one position of that assembly; and one in `tests/test_stage_09.py`, which drives the real `dock_variant` through stage 09 on that same assembly. The rest of `tests/test_rosetta_variants.py` — the ddG rules, which trial is kept, the residue lookup, and the one-function invariant itself — and the pure half of `tests/test_rosetta_docking.py` — the measurements, the funnel's geometry, the convergence measure's NaN rule and the trajectory seeds — are pure and run by default | PyRosetta is licensed and is not shipped with bmcpore, so it is absent on CI and on any machine without the user's own licence from [rosettacommons.org](https://www.rosettacommons.org). Nothing is stubbed in its place: without it these tests do not run at all. They take a little over a minute where it is installed. |

The count at the end of a default run reads `N passed, 65 deselected`.

Run them explicitly (a later `-m` overrides the default):

```
pytest -m slow          # needs muscle 5 on PATH; about four minutes
pytest -m network       # needs the internet
pytest -m rosetta       # needs your own PyRosetta install; a little over a minute
```

The byte-for-byte comparison holds only for the MUSCLE build recorded in
`inputs/pdua/PROVENANCE.md` (5.3 on macOS arm64). On another build or platform a mismatch is an
aligner difference, not a corrupt committed file; the conservation figures are the portable check.

The six UniProt network tests passed at commit `fa6fe33`, and again (6 passed in 11 s) on the day the CLI and
worked example were added. They depend on UniProt being reachable and on the cluster still being
roughly what the tests assume; a failure there on a machine with no route to UniProt is an
environment fact, not a regression, and nothing in the offline suite stands in for them.

## What a green default run looks like

The last line reads `N passed, 65 deselected` (no skips when `muscle` and `clustalo` are on
`PATH`). `N` grows with the suite; the deselected count is the stable part, and
`tests/test_docs_testing.py` checks it against what pytest actually collects. As dated snapshots:
commit `7c9406f` (2026-12-08) gave `636 passed, 7 deselected`, and `pytest -m network` gave
`6 passed`. A later snapshot (2026-12-09), once the `rosetta` marker existed, gave
`692 passed, 20 deselected`, and `pytest -m rosetta` gave `13 passed`. A third snapshot
(2026-12-10), with stage 09 in place, gave `1147 passed, 64 deselected`, and
`pytest -m rosetta` gave `52 passed` in 80 s. `--scope` was then wired onto the CLI and the
documentation checks in `tests/test_repo_docs.py` added; a fourth snapshot the same day gave
`1165 passed, 64 deselected`. The review round that followed added the committed-structure
guards in `tests/test_structure.py` and the per-marker path-sweep exemptions; a fifth snapshot gave
`1182 passed, 64 deselected`. Nothing added in either is marked, so `pytest -m rosetta` stayed at
`52 passed` and the deselected count did not move. The final fix wave then added one `rosetta` test
pinning when the minimisation shell is evaluated, taking `pytest -m rosetta` to `53 passed` and the
deselected count to 65.

The `rosetta` tests need no network and no committed structure: the assembly they score is built
in memory from the PduA sequence, because no PDB file is committed here.
