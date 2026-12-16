# tests/

Offline by default and needing no PyRosetta. 65 tests are deselected: 11 marked `network`,
1 marked `slow`, and 53 marked `rosetta`, which need the user's own PyRosetta licence and install.
(Digits rather than words so `test_docs_testing.py` can pin them against what pytest collects —
these counts were wrong by a factor of two for the whole of the previous plan because nothing
checked this file.) `docs/testing.md` has the counts — pinned there against what pytest actually
collects, by `test_docs_testing.py` — how to run them, and how to run the suite when pytest and
Biopython live in different conda environments.

Two kinds of test live here and the difference is load-bearing. A **validation** test asserts
something true independently of the project's hypothesis. A **regression** test asserts the code
still does what it did. Both are legitimate, but calling a reproducibility pin "validation" makes
it look like evidence for the hypothesis it was never testing.
`guards.py` is not a test module -- it defines no tests and pytest collects nothing from it. It
holds the helpers that more than one guard needs, after private copies of them drifted apart.


| File | Covers |
|---|---|
| `__init__.py` | Makes the suite a package so `conftest` is importable |
| `conftest.py` | Shared fixtures and `ROOT` |
| `guards.py` | Not a test module: the helpers for the three claims more than one file makes — whether `.gitignore`'s rules cover a path (asked with `--no-index`, so the answer is about the rules and not about the index), what git tracks, and which developer-machine path markers a file carries. The two marker lists live here, which makes this the one file wholly exempt from the path sweep |
| `test_guards.py` | `guards.py` itself, on repositories built in `tmp_path`: that a path forced into the index with `git add -f` is still reported as gitignored, that a negated pattern is not, that the tracked-file helper refuses an answer it cannot have checked, and that the marker exemption is per marker and per file |
| `test_config.py` | The config schema, its typing, and rejection of malformed YAML |
| `test_fasta.py` | FASTA round trips and reference location |
| `test_uniprot.py` | UniProt and UniRef query handling |
| `test_align.py` | Aligner discovery, invocation, and fallback refusal |
| `test_conservation.py` | Entropy, mutability, and the `H + KL = log2(20)` identity |
| `test_targets.py` | Selection ranking and eligibility guards |
| `test_vacuous_filter.py` | Both branches of `VacuousFilterError` |
| `test_coevolution.py` | Mutual information and the average-product correction |
| `test_manifest.py` | Input and output hashing, staleness, and missing-key behaviour |
| `test_checkpoint.py` | Resume, partial-tail recovery, and malformed-file errors |
| `test_stages.py` | The stage contract, `--force`, and `--dry-run` |
| `test_stages_03_04.py` | Stages 03 and 04 end to end |
| `test_cli.py` | Command parsing and exit codes |
| `test_biology.py` | Published residue claims, and it names what it refuses to assert |
| `test_committed_inputs.py` | Reproducibility pins on the committed alignments |
| `test_worked_example.py` | Runs the example as a subprocess and diffs the locked output |
| `test_validation_scripts.py` | The scripts in `scripts/` |
| `test_verify_conservation.py` | The independent conservation re-derivation |
| `test_docs_testing.py` | That `docs/testing.md` still describes the real suite |
| `test_directory_docs.py` | That every directory has a README naming the files actually in it |
| `test_repo_docs.py` | That the repository's own prose is true of its code: every registered stage has a README row and none is described as unwritten, the README states the PyRosetta licence requirement and what is deliberately absent, and no tracked document carries a path from a developer's machine |
| `test_rosetta_protocol.py` | The scoring protocol, trial spread, and the clash classifier. Pure: needs no PyRosetta |
| `test_geometry.py` | Pore axis, distance to the axis, pore diameter, which face is concave and what lies in the funnel, on constructed geometry with analytic answers. Pure: needs no PyRosetta |
| `test_rosetta_session.py` | PyRosetta install discovery and one-time init, against a faked install; plus the package-wide no-hardcoded-path check |
| `test_rosetta_variants.py` | One scoring function for baseline and mutant. Pure and in the default run: the one-function invariant itself, ddG's sign convention and NaN rule, which trial is kept, the seed derivation, and the residue lookup against a stand-in pose. Marked `rosetta`: the packer task, the move map and the real packing protocol, against an assembly built in memory |
| `test_rosetta_docking.py` | Docking at the pore, in the funnel, and unconstrained. Pure and in the default run: the measurements a result is made of, the funnel ball's geometry, the convergence measure's NaN rule and the trajectory seeds. Marked `rosetta`: that no restraint reaches the score, that the unconstrained mode attaches none, that the trajectories are independent, the three modes' placements, and that an interface the analyzer never found is reported as no data on its own report rather than as its 0.0 sentinel, while a real interface measured at 0.0 is kept, against a cone assembly built in memory |
| `test_scan.py` | Variant enumeration, tier partition, empty and disagreeing inputs, and promotion against the measured spread including the 0.0 and NaN cases. Pure: needs no PyRosetta |
| `test_structure.py` | Cleaning an assembly to protein-only chains (six models of chain A become chains A to F), chain verification, the RCSB fetch against a faked `requests.get`, and back-mutations against a stand-in pose. Every assembly is generated into `tmp_path`: no structure is committed, and `*.pdb` and `*.pdb1` are gitignored on purpose. Also that a structure written anywhere is gitignored, that the rule does not swallow the source tree with it, and that no structure file is tracked — tracked and ignorable being different claims. Marked `network`: the three that really reach RCSB. Marked `rosetta`: one back-mutation on a real pose |
| `test_stage_06.py` | Stage 06 end to end against a locally generated assembly: chain refusals before anything is written, the no-op, `--force` and `--dry-run` contract, and one `rosetta` test that reverts a mutation on a real pose |
| `fixtures/` | Small hand-written inputs |
| `test_ligands.py` | PubChem 3D fetch (404 and flat records refused, naming the CID), SDF to molfile, and params generation against a faked runner: a failure leaves nothing, a missing Rosetta release raises the session's message. Also that generated ligand files are gitignored, that the worked example's own `.sdf` is negated back in, that the rule does not swallow the source tree with it, and that no Rosetta file is tracked — through `guards.py`, so the ignore questions are asked of the rules. Marked `network`: the two that really reach PubChem |
| `test_stage_07.py` | Stage 07 end to end with PubChem and Rosetta's script both faked: the index holds CIDs and hashes and no params body, currency, `--force`, dry run, and no partial output on failure |
| `test_stage_09.py` | Stage 09 end to end with the pose builder and `dock_variant` replaced: `selected` is read off stage 08's table and never off stage 04, clash-dominated and unscored variants are absent rather than zero rows, the tiers' ligands and depths, `docking.mode` reaching both the `site` column and the dock call, promotion against a position's own measured spread with the refusal on a degenerate one and its named override, `docking.promote` off promoting nothing, `None` contacts and face staying empty while a measured 0.0 stays 0.0, the within-site selectivity contrasts, the pore aperture measured once per variant into its own table with the wild-type reference always first and a refusal when not one aperture could be measured, the counting of rows whose contact count and interface energy disagree, a contrast left empty rather than fabricated when a ligand scored no interface, a wild type with no interface refusing promotion for its whole position, one position docked at two sites with two trajectory budgets, and a killed campaign resuming without redocking. Marked `rosetta`: one test drives the real `dock_variant` through the stage on the docking suite's ring assembly |
| `test_stage_08.py` | Stage 08 end to end with the scorer, pose loader and pose writer replaced: scope selects the positions and names the output, `ddg_per_chain_reu` is divided by the configured chain count, NaN and a measured 0.0 stay distinct through the CSV, clash rows are kept, an interrupted scan resumes to the same table, a changed protocol or structure discards the checkpoint, poses are written only under `out/`. Marked `rosetta`: one test scans one position of the in-memory ring assembly with the real scorer |
