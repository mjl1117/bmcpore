# Rosetta and Docking Stages Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add stages 06–09 — structure preparation, ligand parameterisation, saturation ddG, and tiered constrained pore docking — as config-driven tools for symmetric multi-chain assemblies.

**Architecture:** Every ddG and docking score comes from one function, `score_variant()`, called with the wild-type amino acid for a baseline and a substitution for a mutant, so the two can never diverge in protocol. PyRosetta-dependent code is confined to `src/bmcpore/rosetta/` behind thin wrappers; enumeration, tiering, promotion, clash classification and pore geometry are pure functions tested without a licence. Stages follow the existing contract unchanged and reuse `RowCheckpoint` for resume.

**Tech Stack:** Python 3.10+ (corrected after implementation: this line said 3.11+, and nothing
the plan produced needs it — `pyproject.toml`'s `requires-python` is the authority), PyRosetta (user-supplied licence), numpy, pandas, scipy, Biopython, OpenBabel, PyYAML, requests, pytest.

**Spec:** `docs/design/2026-12-08-rosetta-stages-design.md`

Stages 10 (MPNN predictor) and 11 (epistasis) are a separate plan: different tech stack, and they consume only stage 08's CSV.

## Global Constraints

- No PyRosetta code, Rosetta database file, weight set, `.params` file or Rosetta tool script is committed. `molfile_to_params.py` is located in the user's own install and invoked; never vendored.
- No absolute path in any config value or source file. `config.py` already rejects config strings containing `/Users/`; the Rosetta database is derived from `pyrosetta.__file__` at runtime.
- No structure, scored table, prediction set or figure is committed. `.gitignore` already covers `*.pdb`, `*.params`, `*.pt`, `*.pth`, `out/`.
- Device selection order is MPS → CUDA → CPU. Never `device="cpu"`, `gpu=False` or `map_location="cpu"`.
- `symmetry.equivalent_chains` is config, never a hardcoded `['A'..'F']`.
- `docking.pore_constraint_residues` (restraint anchor, the five residues 37-41 for PduA; the YAML spells it as the range `pore_constraint_range: [37, 41]` and `load_config` expands it. The plan as first written said `[38, 42]`, which was off by one and was read as two anchors) and `pore_positions` (scanned positions, now the five residues 37-41; the plan first wrote `[37, 40]`) are distinct keys and must not be conflated.
- Protocol values copied verbatim from the spec: `n_trials: 20`, `repack_radius: 10.0`, `clash_fa_rep_fraction: 0.5`, `seed: 2026`, `constraint_distance: 5.0`, `constraint_stdev: 1.0`, `constraint_weight: 10.0`, `translation_range: 2.0`, `rotation_range: 45.0`, `mc_kt: 1.0`, `n_trajectories: 100` (primary) / `25` (screen).
- No `as_published` protocol branch. Replicating the author's existing ddG tables is a non-goal.
- `clash_dominated` rows are never dropped. They travel downstream like `fallback_used` and gate stage 09.
- NaN means "no data"; 0.0 means a measured zero. A convergence measure that cannot be computed is NaN.
- Every new directory needs a `README.md` naming its files — `tests/test_directory_docs.py` enforces this and will fail the task that creates a directory without one.
- `tests/test_docs_testing.py` pins the deselected test counts in `docs/testing.md`. Any task adding a `network`, `slow` or `rosetta` marked test updates that doc and those pins in the same commit.

**Canonical test command.** Plain `pytest` from the repository root, or, where pytest and Biopython
live in different environments, the bridge `docs/testing.md` describes. Substitute your own paths —
the placeholders below are not defaults, and no path from a developer's machine belongs in a
committed file:

```bash
cd <repo> && \
PATH=<env-with-the-dependencies>/bin:$PATH \
PYTHONPATH=<pytest-shim-dir> \
<env-with-the-dependencies>/bin/python -m pytest
```

Baseline before Task 1: 639 passed, 7 deselected.

## Review Focus

Five conditions the spec implies that no task's primary tests would otherwise exercise. Each has a test assigned to the task owning the code.

1. **`equivalent_chains` disagrees with the structure.** A config naming chains the assembly does not have, or fewer than `n_chains`, must fail at stage 06 with both sets named — never silently scan a subset. (Task 5)
2. **A selected position is absent from the structure.** `residue_num` is 1-based over ungapped reference residues; PDB author numbering need not agree. A position with no corresponding residue must raise naming the position and the chain, not scan the wrong residue. (Task 4)
3. **Degenerate trial counts.** `n_trials: 1` or `n_trajectories: 1` makes spread undefined. It must be reported NaN, never 0.0, which would read as perfect convergence. (Tasks 2 and 10)
4. **A CID with no 3D record.** PubChem may return only a 2D record, or nothing. Stage 07 must fail naming the CID and leave no partial `.params` behind. (Task 6)
5. **A checkpoint from a different protocol.** Resuming a scan after `n_trials` or `repack_radius` changed would mix protocols inside one table. The checkpoint must be invalidated, not silently resumed. (Task 8)

## File Structure

| Path | Responsibility | PyRosetta? |
|---|---|---|
| `src/bmcpore/rosetta/__init__.py` | Namespace; re-exports | no |
| `src/bmcpore/rosetta/protocol.py` | `ScoreProtocol`, `VariantScore`, clash classification, spread | no |
| `src/bmcpore/rosetta/session.py` | Install discovery and `pyrosetta.init()` | lazy |
| `src/bmcpore/rosetta/variants.py` | `score_variant()` and the mutation primitive | yes |
| `src/bmcpore/rosetta/geometry.py` | Pore axis, distance to axis, pore diameter | no |
| `src/bmcpore/rosetta/docking.py` | Constrained docking; constraint stripping before scoring | yes |
| `src/bmcpore/scan.py` | Variant enumeration, tier assignment, promotion | no |
| `src/bmcpore/structure.py` | PDB fetch and assembly cleaning | no |
| `src/bmcpore/ligands.py` | PubChem fetch, format conversion, params generation | no |
| `src/bmcpore/stages/s06_prepare_structure.py` … `s09_dock_ligands.py` | One stage each | via above |

The split is deliberate: the pure modules carry the logic worth testing densely, and CI has no PyRosetta licence.

---

### Task 1: Config schema for the Rosetta and docking stages

**Files:**
- Modify: `src/bmcpore/config.py`, `configs/pdua.yaml`, `configs/pduj.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `SymmetryCfg(equivalent_chains: list[str])`; `RosettaCfg` gains `n_trials: int = 20`, `backbone_minimization: bool = True`, `clash_fa_rep_fraction: float = 0.5`, `seed: int = 2026`; `TierCfg(positions: str, ligands: str | list[str], n_trajectories: int)`; `DockingCfg(pore_constraint_residues: list[int], constraint_distance: float, constraint_stdev: float, constraint_weight: float, translation_range: float, rotation_range: float, mc_kt: float, tiers: dict[str, TierCfg], promote: bool)`; `RegimeConfig` gains `symmetry: SymmetryCfg` and `docking: DockingCfg`.

- [ ] **Step 1: Write the failing tests**

```python
def test_symmetry_and_docking_blocks_load_from_the_shipped_configs():
    cfg = load_config("configs/pdua.yaml")
    assert cfg.symmetry.equivalent_chains == ["A", "B", "C", "D", "E", "F"]
    assert cfg.docking.pore_constraint_residues == [37, 38, 39, 40, 41]   # corrected from [38, 42]: a range, expanded at load
    assert cfg.pore_positions == [37, 38, 39, 40, 41]   # separate key from the anchor (corrected from [37, 40]; equal today)
    assert cfg.rosetta.n_trials == 20 and cfg.rosetta.seed == 2026
    assert cfg.docking.tiers["primary"].n_trajectories == 100
    assert cfg.docking.tiers["screen"].n_trajectories == 25
    assert cfg.docking.tiers["screen"].ligands == ["12PD"]

def test_a_tier_naming_an_unknown_position_set_is_rejected():
    # positions must be one of "pore", "selected", "selected_minus_pore", "all"
    with pytest.raises(ConfigError, match="positions"):
        load_config(tmp_config(tiers={"primary": {"positions": "everything", "ligands": "all", "n_trajectories": 100}}))

def test_equivalent_chains_must_be_non_empty_and_unique():
    with pytest.raises(ConfigError, match="equivalent_chains"):
        load_config(tmp_config(symmetry={"equivalent_chains": ["A", "A"]}))
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_config.py -k "symmetry or docking or tier or equivalent" -v`
Expected: FAIL — `RegimeConfig` has no `symmetry` attribute.

- [ ] **Step 3: Add the dataclasses to `config.py` and the blocks to both configs**

Follow the existing frozen-dataclass and `_build`/`_convert` pattern. Validation for the closed set of `positions` values and for `equivalent_chains` goes in `load_config`'s validation pass alongside the existing `/Users/` check. Comment each new config value with the decision it records, as the surrounding keys do.

- [ ] **Step 4: Run to verify they pass, and the whole suite**

Run: the canonical test command
Expected: PASS, 639 + 3 passed.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/config.py configs/ tests/test_config.py
git commit -m "Add the symmetry and docking config blocks"
```

---

### Task 2: `rosetta/protocol.py` — the pure scoring vocabulary

**Files:**
- Create: `src/bmcpore/rosetta/__init__.py`, `src/bmcpore/rosetta/protocol.py`, `src/bmcpore/rosetta/README.md`
- Test: `tests/test_rosetta_protocol.py`

**Interfaces:**
- Consumes: `RosettaCfg` (Task 1).
- Produces: `ScoreProtocol` frozen dataclass with `score_function: str`, `repack_radius: float`, `n_trials: int`, `backbone_minimization: bool`, `clash_fa_rep_fraction: float`, `seed: int`, and `ScoreProtocol.from_config(cfg: RegimeConfig) -> ScoreProtocol`; `VariantScore` frozen dataclass with `total: float`, `fa_rep: float`, `trials: tuple[float, ...]`; `classify_clash(score: VariantScore, threshold: float) -> bool`; `trial_spread(trials: Sequence[float]) -> float`.

- [ ] **Step 1: Write the failing tests**

```python
def test_trial_spread_of_a_single_trial_is_nan_not_zero():
    assert math.isnan(trial_spread([−1198.4]))      # one trial cannot measure convergence
    assert trial_spread([−1198.4, −1196.0]) == pytest.approx(2.4)

def test_classify_clash_reads_the_fa_rep_fraction_of_the_total():
    # fa_rep 60 of |total| 100 is above a 0.5 threshold; 30 of 100 is below
    assert classify_clash(VariantScore(total=100.0, fa_rep=60.0, trials=(100.0,)), 0.5) is True
    assert classify_clash(VariantScore(total=100.0, fa_rep=30.0, trials=(100.0,)), 0.5) is False

def test_classify_clash_is_false_when_fa_rep_is_absent_rather_than_guessing():
    assert classify_clash(VariantScore(total=100.0, fa_rep=float("nan"), trials=(100.0,)), 0.5) is False

def test_protocol_carries_every_value_that_changes_a_score():
    p = ScoreProtocol.from_config(load_config("configs/pdua.yaml"))
    assert (p.n_trials, p.repack_radius, p.seed) == (20, 10.0, 2026)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_rosetta_protocol.py -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement `protocol.py`**

Both dataclasses frozen. `ScoreProtocol` is the object passed to every scoring call, so equality must be meaningful — it is what Task 4 asserts identity against and Task 8 hashes into the manifest.

- [ ] **Step 4: Write `rosetta/README.md`**

Name every file the directory will hold by the end of this plan (`protocol.py`, `session.py`, `variants.py`, `geometry.py`, `docking.py`, `__init__.py`) and say which touch PyRosetta. `tests/test_directory_docs.py` fails otherwise.

- [ ] **Step 5: Run to verify they pass**

Run: the canonical test command
Expected: PASS, including `test_directory_docs.py`.

- [ ] **Step 6: Commit**

```bash
git add src/bmcpore/rosetta/ tests/test_rosetta_protocol.py
git commit -m "Add the pure scoring protocol and clash classifier"
```

---

### Task 3: `rosetta/session.py` — install discovery

**Files:**
- Create: `src/bmcpore/rosetta/session.py`
- Modify: `src/bmcpore/rosetta/README.md`
- Test: `tests/test_rosetta_session.py`

**Interfaces:**
- Produces: `RosettaUnavailable(RuntimeError)`; `rosetta_database() -> Path` derived from `pyrosetta.__file__`; `find_molfile_to_params() -> Path`; `init_session(protocol: ScoreProtocol) -> None` calling `pyrosetta.init` once with `-mute all -ex1 -ex2` and the protocol's seed.

- [ ] **Step 1: Write the failing tests**

```python
def test_importing_the_module_does_not_require_pyrosetta(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrosetta", None)
    importlib.reload(bmcpore.rosetta.session)      # must not raise

def test_a_missing_install_raises_an_error_naming_what_to_do(monkeypatch):
    monkeypatch.setattr(session, "_import_pyrosetta", _raise_import_error)
    with pytest.raises(RosettaUnavailable, match="rosettacommons.org"):
        session.rosetta_database()

def test_the_database_path_is_derived_from_the_installed_package(tmp_path, monkeypatch):
    fake = tmp_path / "pyrosetta" / "__init__.py"; fake.parent.mkdir(); fake.touch()
    (tmp_path / "pyrosetta" / "database").mkdir()
    monkeypatch.setattr(session, "_pyrosetta_file", lambda: fake)
    assert session.rosetta_database() == tmp_path / "pyrosetta" / "database"

def test_no_module_in_the_package_hardcodes_an_environment_path():
    for p in Path("src/bmcpore").rglob("*.py"):
        text = p.read_text()
        assert "miniforge3" not in text and "/Users/" not in text or p.name == "config.py"
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_rosetta_session.py -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement `session.py`**

Import `pyrosetta` lazily inside `_import_pyrosetta()` so the module imports on a machine with no licence. `find_molfile_to_params()` searches the install tree and `$ROSETTA`; on failure the error says the file is Rosetta's and cannot be shipped, and names where to look.

- [ ] **Step 4: Run to verify they pass**

Run: the canonical test command
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/rosetta/session.py src/bmcpore/rosetta/README.md tests/test_rosetta_session.py
git commit -m "Discover the user's own PyRosetta install rather than hardcoding one"
```

---

### Task 4: `rosetta/variants.py` — one scoring function for baseline and mutant

**Files:**
- Create: `src/bmcpore/rosetta/variants.py`
- Modify: `pyproject.toml` (register the `rosetta` marker), `docs/testing.md`, `tests/test_docs_testing.py`
- Test: `tests/test_rosetta_variants.py`

**Interfaces:**
- Consumes: `ScoreProtocol`, `VariantScore` (Task 2); `init_session` (Task 3).
- Produces: `PositionNotFound(ValueError)`; `find_equivalent_residues(pose, residue_num: int, chains: Sequence[str]) -> list[int]`; `score_variant(pose, residue_num: int, target_aa: str, chains: Sequence[str], protocol: ScoreProtocol) -> VariantScore`; `ddg(baseline: VariantScore, mutant: VariantScore) -> float`.

This is the task the design turns on. `score_variant` is called with the wild-type residue to produce a baseline and with a substitution to produce a mutant; there is no separate baseline code path.

- [ ] **Step 1: Write the failing tests**

All marked `@pytest.mark.rosetta`.

```python
def test_a_variant_scored_against_itself_has_zero_ddg(pose, protocol):
    wt = pose.residue(find_equivalent_residues(pose, 40, CHAINS)[0]).name1()
    s = score_variant(pose, 40, wt, CHAINS, protocol)
    assert ddg(s, s) == 0.0

def test_the_wild_type_baseline_and_a_mutant_come_from_the_same_call(monkeypatch, pose, protocol):
    calls = []
    monkeypatch.setattr(variants, "_run_protocol", recording(calls))
    score_variant(pose, 40, "S", CHAINS, protocol)      # baseline: S is wild type at 40
    score_variant(pose, 40, "Q", CHAINS, protocol)
    assert len(calls) == 2
    assert calls[0].protocol is calls[1].protocol is protocol   # identical object, not an equal copy
    assert calls[0].radius == calls[1].radius == protocol.repack_radius
    assert calls[0].chains == calls[1].chains

def test_a_position_absent_from_the_structure_raises_naming_it(pose, protocol):
    with pytest.raises(PositionNotFound, match="999"):
        score_variant(pose, 999, "A", CHAINS, protocol)   # Review Focus 2

def test_all_equivalent_chains_are_mutated_not_only_the_first(pose, protocol):
    res = find_equivalent_residues(pose, 40, CHAINS)
    assert len(res) == len(CHAINS)

def test_the_same_seed_gives_the_same_score(pose, protocol):
    assert score_variant(pose, 40, "Q", CHAINS, protocol).total == \
           score_variant(pose, 40, "Q", CHAINS, protocol).total
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_rosetta_variants.py -m rosetta -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement `variants.py`**

`_run_protocol(pose, resnums, target_aa, radius, chains, protocol)` does the work and is the single seam the identity test observes: packing with `RestrictAbsentCanonicalAASRLT` over the neighbourhood selector, sidechain minimisation, backbone minimisation inside the shell when the protocol asks, repeated `protocol.n_trials` times from seeds derived deterministically from `protocol.seed`, returning the minimum-total trial with its `fa_rep` and the full trial tuple.

- [ ] **Step 4: Register the `rosetta` marker and update the testing doc**

Add `rosetta` to `pyproject.toml`'s markers and to the default deselection, then update the counts in `docs/testing.md` and the pinned numbers in `tests/test_docs_testing.py` in this same commit.

- [ ] **Step 5: Run to verify they pass**

Run: `pytest tests/test_rosetta_variants.py -m rosetta -v`, then the canonical test command
Expected: the marked tests PASS where PyRosetta is installed; the default run deselects them and stays green.

- [ ] **Step 6: Commit**

```bash
git add src/bmcpore/rosetta/variants.py tests/test_rosetta_variants.py pyproject.toml docs/testing.md tests/test_docs_testing.py
git commit -m "Score a baseline and a mutant through one function"
```

---

### Task 5: `structure.py` and stage 06

**Files:**
- Create: `src/bmcpore/structure.py`, `src/bmcpore/stages/s06_prepare_structure.py`
- Modify: `src/bmcpore/stages/__init__.py`, `src/bmcpore/stages/README.md`
- Test: `tests/test_structure.py`, `tests/test_stage_06.py`

**Interfaces:**
- Consumes: `score_variant`, `find_equivalent_residues` (Task 4); `StructureCfg`, `SymmetryCfg` (Task 1).
- Produces: `STAGE = "06_prepare_structure"`, `OUTPUT = "prepared.pdb"`; `ChainMismatch(ValueError)`; `fetch_pdb(pdb_id: str, dest: Path) -> Path`; `assembly_chains(pdb: Path) -> list[str]`; `apply_back_mutations(pose, mutations, chains, protocol) -> None`.

- [ ] **Step 1: Write the failing tests**

```python
def test_configured_chains_absent_from_the_assembly_are_refused(tmp_path):
    # Review Focus 1: a three-chain PDB against a six-chain config
    with pytest.raises(ChainMismatch, match=r"D.*E.*F"):
        s06.run(cfg_with_chains("ABCDEF"), io_for(three_chain_pdb))

def test_a_chain_count_disagreeing_with_n_chains_is_refused(tmp_path):
    with pytest.raises(ChainMismatch, match="n_chains"):
        s06.run(cfg(n_chains=6, equivalent_chains=["A", "B"]), io_for(six_chain_pdb))

def test_back_mutations_go_through_the_same_mutation_primitive(monkeypatch):
    calls = []
    monkeypatch.setattr(structure, "score_variant", recording(calls))
    apply_back_mutations(pose, [BackMutationCfg(25, "A", "K")], CHAINS, protocol)
    assert [c.target_aa for c in calls] == ["K"]
    assert [c.residue_num for c in calls] == [25]

def test_a_back_mutation_whose_from_aa_does_not_match_the_structure_raises(pose):
    with pytest.raises(ValueError, match="expected A at 25"):
        apply_back_mutations(pose, [BackMutationCfg(25, "A", "K")], CHAINS, protocol)  # already K

@pytest.mark.network
def test_fetching_an_unknown_pdb_id_fails_naming_it(tmp_path):
    with pytest.raises(ValueError, match="XXXX"):
        fetch_pdb("XXXX", tmp_path)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_structure.py tests/test_stage_06.py -v`
Expected: FAIL — modules do not exist.

- [ ] **Step 3: Implement `structure.py` and the stage**

Fetch from RCSB, clean to the biological assembly, verify chains before any mutation, then apply back-mutations through Task 4's primitive so the PduJ K25A revert uses the same packing and relaxation as a scan mutation. Follow `s04_select_targets.py` for stage shape: strict input reading, `invalidate()` before replacing outputs, manifest last, measured outcome into both the sidecar and `StageResult.meta`.

- [ ] **Step 4: Run to verify they pass**

Run: the canonical test command
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/structure.py src/bmcpore/stages/ tests/test_structure.py tests/test_stage_06.py
git commit -m "Prepare the assembly and verify its chains before anything mutates it"
```

---

### Task 6: `ligands.py` and stage 07

**Files:**
- Create: `src/bmcpore/ligands.py`, `src/bmcpore/stages/s07_ligand_params.py`
- Modify: `src/bmcpore/stages/__init__.py`, `src/bmcpore/stages/README.md`
- Test: `tests/test_ligands.py`, `tests/test_stage_07.py`

**Interfaces:**
- Consumes: `LigandCfg` (existing); `find_molfile_to_params` (Task 3).
- Produces: `STAGE = "07_ligand_params"`, `OUTPUT = "ligands/params_index.json"`; `NoThreeDimensionalRecord(ValueError)`; `fetch_pubchem_sdf(cid: int, dest: Path) -> Path`; `sdf_to_molfile(sdf: Path, dest: Path) -> Path`; `generate_params(molfile: Path, name: str, out_dir: Path) -> Path`.

- [ ] **Step 1: Write the failing tests**

```python
def test_a_cid_with_no_3d_record_fails_naming_the_cid(monkeypatch, tmp_path):
    # Review Focus 4
    monkeypatch.setattr(ligands, "_http_get", only_2d_available)
    with pytest.raises(NoThreeDimensionalRecord, match="259994"):
        fetch_pubchem_sdf(259994, tmp_path)

def test_a_failed_params_generation_leaves_no_partial_file(monkeypatch, tmp_path):
    monkeypatch.setattr(ligands, "_run_molfile_to_params", failing)
    with pytest.raises(RuntimeError):
        generate_params(molfile, "12PD", tmp_path)
    assert list(tmp_path.glob("*.params")) == []

def test_the_params_index_records_the_cid_and_hash_not_the_params_body(tmp_path):
    index = json.loads((out / "ligands" / "params_index.json").read_text())
    assert index["12PD"]["cid"] == 259994 and "sha256" in index["12PD"]
    assert "ATOM" not in json.dumps(index)      # the index is committable; the params are not

def test_generated_params_are_gitignored():
    r = subprocess.run(["git", "check-ignore", "-q", "out/pdua/ligands/12PD.params"], cwd=ROOT)
    assert r.returncode == 0
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_ligands.py tests/test_stage_07.py -v`
Expected: FAIL — modules do not exist.

- [ ] **Step 3: Implement `ligands.py` and the stage**

Request the `record_type=3d` SDF first and treat a 2D-only response as `NoThreeDimensionalRecord` rather than converting it, since a 2D record silently produces meaningless geometry. Generate into a temp directory and move into place, so a failure leaves nothing. The stage's committed output is the index, not the `.params`.

- [ ] **Step 4: Run to verify they pass**

Run: the canonical test command
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/ligands.py src/bmcpore/stages/ tests/test_ligands.py tests/test_stage_07.py
git commit -m "Generate ligand params from PubChem using the user's own Rosetta tooling"
```

---

### Task 7: `scan.py` — enumeration, tiers and the promotion rule

**Files:**
- Create: `src/bmcpore/scan.py`
- Test: `tests/test_scan.py`

**Interfaces:**
- Consumes: `DockingCfg`, `TierCfg` (Task 1).
- Produces: `Variant(residue_num: int, ref_aa: str, mut_aa: str)`; `enumerate_variants(positions: Sequence[int], ref_aa: Mapping[int, str]) -> list[Variant]`; `resolve_positions(name: str, pore: Sequence[int], selected: Sequence[int]) -> list[int]`; `assign_tiers(cfg: DockingCfg, pore, selected) -> dict[str, TierPlan]`; `should_promote(wt_dg: float, variant_dgs: Sequence[float], trial_spread: float) -> bool`.

- [ ] **Step 1: Write the failing tests**

```python
def test_enumeration_excludes_the_wild_type_residue():
    vs = enumerate_variants([40], {40: "S"})
    assert len(vs) == 19 and all(v.mut_aa != "S" for v in vs)

def test_selected_minus_pore_removes_the_pore_positions():
    assert resolve_positions("selected_minus_pore", pore=[37, 40], selected=[37, 40, 55]) == [55]

def test_the_two_tiers_partition_the_selected_positions_without_overlap():
    plans = assign_tiers(cfg, pore=[37, 40], selected=[37, 40, 55, 79])
    assert set(plans["primary"].positions) == {37, 40}
    assert set(plans["screen"].positions) == {55, 79}
    assert not set(plans["primary"].positions) & set(plans["screen"].positions)

def test_promotion_requires_exceeding_the_measured_spread_not_a_fixed_threshold():
    # best variant 2.0 below WT, spread 3.0 -> inside noise, not promoted
    assert should_promote(wt_dg=-5.0, variant_dgs=[-7.0, -4.0], trial_spread=3.0) is False
    # same difference, spread 0.5 -> outside noise, promoted
    assert should_promote(wt_dg=-5.0, variant_dgs=[-7.0, -4.0], trial_spread=0.5) is True

def test_promotion_is_refused_when_the_spread_is_unknown():
    assert should_promote(wt_dg=-5.0, variant_dgs=[-99.0], trial_spread=float("nan")) is False
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_scan.py -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement `scan.py`**

`should_promote` compares the largest |variant − wild type| against `trial_spread`; a NaN spread means the measurement cannot support a promotion, so it returns False. This is the whole promotion criterion — there is no effect-size constant anywhere in the module.

- [ ] **Step 4: Run to verify they pass**

Run: the canonical test command
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/scan.py tests/test_scan.py
git commit -m "Enumerate variants and gate promotion on measured spread"
```

---

### Task 8: Stage 08 — the dual-scope ddG scan

**Files:**
- Create: `src/bmcpore/stages/s08_ddg_scan.py`
- Modify: `src/bmcpore/stages/__init__.py`, `src/bmcpore/stages/README.md`
- Test: `tests/test_stage_08.py`

**Interfaces:**
- Consumes: `score_variant`, `ddg` (Task 4); `enumerate_variants`, `resolve_positions` (Task 7); `RowCheckpoint` (existing); `classify_clash`, `trial_spread` (Task 2).
- Produces: `STAGE = "08_ddg_scan"`, `OUTPUT = "ddg_scan_{scope}.csv"`; columns `residue_num, ref_aa, mut_aa, ddg_reu, ddg_per_chain_reu, dg_wt_local_reu, dg_variant_reu, fa_rep, trial_spread, clash_dominated, n_trials, scope`; cached relaxed poses under `out/<regime>/poses/<label>.pdb` for Task 11.

- [ ] **Step 1: Write the failing tests**

```python
def test_scope_selects_the_position_set_and_names_the_output():
    assert s08.run(cfg, io, scope="selected").outputs[0].name == "ddg_scan_selected.csv"
    assert s08.run(cfg, io, scope="all").outputs[0].name == "ddg_scan_all.csv"

def test_scope_is_in_the_manifest_params_so_the_two_scopes_do_not_invalidate_each_other():
    assert json.loads(manifest("ddg_scan_selected.csv").read_text())["params"]["scope"] == "selected"

def test_a_changed_protocol_invalidates_the_checkpoint(tmp_path):
    # Review Focus 5: resuming across a protocol change would mix protocols in one table
    run_partial(cfg_with(n_trials=20)); rows_before = checkpoint_rows()
    s08.run(cfg_with(n_trials=50), io)
    assert checkpoint_rows() != rows_before
    assert {r["n_trials"] for r in final_table()} == {"50"}

def test_an_interrupted_scan_resumes_to_the_same_table(tmp_path):
    full = s08.run(cfg, io_fresh)
    interrupt_after(10); resumed = s08.run(cfg, io_same)
    assert read_csv(resumed) .equals(read_csv(full))

def test_clash_dominated_rows_are_kept_not_dropped():
    df = read_csv(s08.run(cfg, io))
    assert df["clash_dominated"].any()
    assert len(df) == 19 * len(positions)      # nothing removed

def test_a_single_trial_reports_nan_spread_not_zero():
    df = read_csv(s08.run(cfg_with(n_trials=1), io))
    assert df["trial_spread"].isna().all()
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_stage_08.py -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement the stage**

`scope` reaches the stage as a CLI argument defaulting to `selected`, and enters the manifest params so the two scopes are independently current. The checkpoint's path includes the scope, and the stage compares the protocol recorded in the checkpoint's sidecar against the current one, discarding the checkpoint when they differ.

- [ ] **Step 4: Run to verify they pass**

Run: the canonical test command
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/stages/ tests/test_stage_08.py
git commit -m "Scan ddG at two scopes, resumably, keeping clash-dominated rows"
```

---

### Task 9: `rosetta/geometry.py` — pore axis and distance

**Files:**
- Create: `src/bmcpore/rosetta/geometry.py`
- Modify: `src/bmcpore/rosetta/README.md`
- Test: `tests/test_geometry.py`

**Interfaces:**
- Produces: `pore_axis(ca_coords: np.ndarray, chains: Sequence[str]) -> tuple[np.ndarray, np.ndarray]` returning centroid and unit axis; `distance_to_axis(point: np.ndarray, centroid, axis) -> float`; `pore_diameter(lining_coords: np.ndarray, centroid, axis) -> float`.

Pure numpy, so it is tested on constructed geometry rather than on a structure.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_axis_of_a_synthetic_hexamer_is_the_symmetry_axis():
    coords = hexagon_in_xy_plane(radius=10.0)      # six-fold symmetric about z
    centroid, axis = pore_axis(coords, list("ABCDEF"))
    assert np.allclose(np.abs(axis), [0, 0, 1], atol=1e-6)
    assert np.allclose(centroid[:2], [0, 0], atol=1e-6)

def test_distance_to_axis_ignores_displacement_along_the_axis():
    centroid, axis = np.zeros(3), np.array([0.0, 0.0, 1.0])
    assert distance_to_axis(np.array([3.0, 4.0, 0.0]), centroid, axis) == pytest.approx(5.0)
    assert distance_to_axis(np.array([3.0, 4.0, 99.0]), centroid, axis) == pytest.approx(5.0)

def test_pore_diameter_of_a_known_ring_is_twice_its_radius():
    assert pore_diameter(hexagon_in_xy_plane(radius=3.0), np.zeros(3),
                         np.array([0.0, 0.0, 1.0])) == pytest.approx(6.0)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_geometry.py -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement `geometry.py`**

The axis is the principal axis of the chain centroids; sign is normalised so repeated calls on the same structure agree.

- [ ] **Step 4: Run to verify they pass**

Run: the canonical test command
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/rosetta/geometry.py src/bmcpore/rosetta/README.md tests/test_geometry.py
git commit -m "Measure distance from the pore axis"
```

---

### Task 10: `rosetta/docking.py` — three docking modes that do not score their own restraints

**Files:**
- Create: `src/bmcpore/rosetta/docking.py`
- Modify: `src/bmcpore/rosetta/geometry.py` (adds `concave_face`, `in_funnel`), `src/bmcpore/rosetta/README.md`, `configs/pdua.yaml`, `configs/pduj.yaml` (add `docking.mode`, `docking.funnel_radius`)
- Test: `tests/test_rosetta_docking.py`, `tests/test_geometry.py`

**Interfaces:**
- Consumes: `ScoreProtocol` (Task 2); `DockingCfg` (Task 1); `pore_axis`, `distance_to_axis` (Task 9).
- Produces: `DockMode = Literal["pore", "funnel", "unconstrained"]`; `DockResult(interface_dg: float, min_distance_to_pore: float, distance_from_axis: float, on_concave_face: bool, ligand_rmsd: float, contacts: int, trajectories: tuple[float, ...])`; `add_pore_constraints(pose, ligand_resnum, residues, distance, stdev, weight) -> None`; `add_funnel_constraints(pose, ligand_resnum, centroid, axis, face, max_radius, stdev, weight) -> None`; `strip_constraints(pose) -> None`; `dock_variant(pose, ligand_resnum, cfg: DockingCfg, protocol, n_trajectories: int, mode: DockMode = "pore") -> DockResult`.
- Produces in `geometry.py` (pure numpy, tested offline): `concave_face(all_coords: np.ndarray, centroid, axis) -> np.ndarray` returning a unit vector along the axis pointing out of the concave face; `in_funnel(point, centroid, axis, face, max_radius) -> bool`.

**Why a second and third mode:** the pore-constrained mode answers whether a metabolite fits the
constriction. The funnel mode answers a different question the author posed — the concave face
carries a ~16 Å deep funnel, measured on 3NGK, hypothesised to steer substrate into the pore, and
K37's side chain (NZ at r=8.9 Å, t=+5.0 Å, above the constriction) is the lysine that charges it.
So the scanned 37–41 span already contains the funnel residue; no extra positions are needed. The
unconstrained mode exists for a researcher who wants no hypothesis imposed at all.

- [ ] **Step 1: Write the failing tests**

All marked `@pytest.mark.rosetta`.

```python
def test_interface_energy_is_identical_with_and_without_the_constraints_attached(pose, sf):
    # Review Focus / spec section 7.6: a restraint left in the score function would make every
    # constrained mutant look better by a roughly constant amount - the baseline bug, one stage over
    add_pore_constraints(pose, lig, [37, 38, 39, 40, 41], 5.0, 1.0, 10.0)
    with_cst = interface_dg(pose, lig, sf)
    strip_constraints(pose)
    assert interface_dg(pose, lig, sf) == pytest.approx(with_cst, abs=1e-9)

def test_a_nonzero_constraint_weight_actually_changes_the_total_score(pose, sf):
    # proves the constraints were applied at all, so the test above is not vacuous
    before = sf(pose)
    add_pore_constraints(pose, lig, [37, 38, 39, 40, 41], 5.0, 1.0, 10.0)
    assert sf(pose) != pytest.approx(before)

def test_more_trajectories_reduce_the_ligand_rmsd_spread(pose, protocol):
    assert dock_variant(pose, lig, cfg, protocol, 25).ligand_rmsd < \
           dock_variant(pose, lig, cfg, protocol, 2).ligand_rmsd

def test_a_single_trajectory_reports_nan_rmsd_rather_than_zero(pose, protocol):
    # Review Focus 3
    assert math.isnan(dock_variant(pose, lig, cfg, protocol, 1).ligand_rmsd)

def test_unconstrained_mode_attaches_no_constraints_at_all(pose, protocol):
    # the failure this pins: a blind dock that silently inherited the pore restraints would look
    # like a successful global search while actually being pinned to the pore
    dock_variant(pose, lig, cfg, protocol, 2, mode="unconstrained")
    assert not pose.constraint_set().has_constraints()

def test_funnel_mode_puts_the_ligand_on_the_concave_face_not_the_convex_one(pose, protocol):
    result = dock_variant(pose, lig, cfg, protocol, 8, mode="funnel")
    assert result.on_concave_face
    assert result.distance_from_axis < cfg.funnel_radius
```

These two are pure numpy and go in `tests/test_geometry.py`, unmarked:

```python
def test_the_concave_face_of_a_synthetic_bowl_is_the_side_it_opens_towards():
    # deliberate independent oracle: the bowl is built opening along +z, so the answer is known
    # by construction rather than recomputed from the code under test
    coords = bowl_opening_along_z(depth=16.0, rim_radius=18.0)
    centroid, axis = pore_axis(hexagon_in_xy_plane(radius=10.0), list("ABCDEF"))
    assert np.dot(concave_face(coords, centroid, axis), [0, 0, 1]) > 0.99

def test_the_concave_face_does_not_depend_on_the_sign_of_the_axis():
    # the Task 9 contract: the axis sign is an arbitrary convention, so direction must come from
    # the structure. Flipping the axis must not flip which face is concave.
    coords, centroid = bowl_opening_along_z(depth=16.0, rim_radius=18.0), np.zeros(3)
    up = np.array([0.0, 0.0, 1.0])
    assert np.allclose(concave_face(coords, centroid, up), concave_face(coords, centroid, -up))
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_rosetta_docking.py -m rosetta -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement `docking.py`**

Monte Carlo over `RigidBodyPerturbMover` at the configured translation and rotation ranges with `mc_kt`, pore sidechains and binding site flexible, `n_trajectories` independent runs. Constraints are added before sampling and stripped before `InterfaceAnalyzerMover` scores, which the first test pins — and that strip-before-scoring rule applies to all three modes, not only the pore one.

`concave_face` takes the direction in which the surface recedes further as the in-plane radius
falls: on 3NGK the surface drops 16.0 Å from rim to axis on the concave side against 6.2 Å on the
convex side, so the measure is unambiguous on real input. It must read the structure only, never
the sign `pore_axis` happened to return.

Mode dispatch adds no restraints in `unconstrained`, so its sampling needs a wider translation
range and more trajectories than either restrained mode to find any site reliably.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/test_rosetta_docking.py -m rosetta -v`, then the canonical test command
Expected: marked tests PASS where PyRosetta is installed; default run green.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/rosetta/docking.py src/bmcpore/rosetta/geometry.py src/bmcpore/rosetta/README.md configs/ tests/test_rosetta_docking.py tests/test_geometry.py
git commit -m "Dock at the pore, in the funnel, or unconstrained, and score without the restraints"
```

---

### Task 11: Stage 09 — tiered saturation docking with selectivity contrasts

**Files:**
- Create: `src/bmcpore/stages/s09_dock_ligands.py`
- Modify: `src/bmcpore/stages/__init__.py`, `src/bmcpore/stages/README.md`
- Test: `tests/test_stage_09.py`

**Interfaces:**
- Consumes: `dock_variant` (Task 10); `assign_tiers`, `should_promote` (Task 7); stage 08's table and cached poses (Task 8); `pore_diameter` (Task 9).
- Produces: `STAGE = "09_dock_ligands"`, `OUTPUT = "docking.csv"`; columns `residue_num, ref_aa, mut_aa, ligand, site, tier, promoted, interface_dg, min_distance_to_pore, distance_from_axis, on_concave_face, ligand_rmsd, contacts, n_trajectories` and the contrast table `docking_selectivity.csv` with `site, d_12pd_minus_pra, d_12pd_minus_prp`.
- `site` is `pore`, `funnel` or `unconstrained`, one row per variant per ligand per site, so the
  selectivity contrasts are computed within a site and never across two. The hypothesis is that the
  funnel steers what the pore then admits, so a variant that binds the funnel well while failing at
  the constriction is a real result to report, not an inconsistency to reconcile.
- `unconstrained` is its own tier in the compute budget rather than a ligand added to the pore
  tiers: it needs far more sampling per variant, so folding it in would silently multiply the cost
  of every tier.

- [ ] **Step 1: Write the failing tests**

```python
def test_clash_dominated_variants_from_stage_08_are_not_docked():
    df = read_csv(s09.run(cfg, io))
    clashed = ddg_table().query("clash_dominated")[["residue_num", "mut_aa"]]
    assert not df.merge(clashed, on=["residue_num", "mut_aa"]).shape[0]

def test_a_variant_skipped_for_clash_is_absent_not_zero():
    df = read_csv(s09.run(cfg, io))
    row = df.query("residue_num == @clashed_pos and mut_aa == @clashed_aa")
    assert row.empty                            # NaN-vs-0.0 rule: absent, never a measured zero

def test_the_screen_tier_docks_one_ligand_and_the_primary_tier_docks_three():
    df = read_csv(s09.run(cfg, io))
    assert set(df.query("tier == 'screen'")["ligand"]) == {"12PD"}
    assert set(df.query("tier == 'primary'")["ligand"]) == {"12PD", "PRA", "PRP"}

def test_a_promoted_position_is_redocked_at_primary_depth_with_all_ligands():
    df = read_csv(s09.run(cfg_promoting(55), io))
    assert set(df.query("residue_num == 55 and promoted")["ligand"]) == {"12PD", "PRA", "PRP"}
    assert (df.query("residue_num == 55 and promoted")["n_trajectories"] == 100).all()

def test_selectivity_contrasts_are_absent_where_a_ligand_was_not_docked():
    sel = read_csv(out / "docking_selectivity.csv")
    assert sel.query("tier == 'screen' and not promoted")["d_12pd_minus_pra"].isna().all()

def test_stage_09_refuses_to_run_before_stage_08():
    with pytest.raises(SystemExit, match="ddg_scan_selected.csv is missing"):
        s09.run(cfg, io_fresh)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_stage_09.py -v`
Expected: FAIL — module does not exist.

- [ ] **Step 3: Implement the stage**

Read stage 08's selected-scope table, drop `clash_dominated` variants, dock the primary tier at full depth with every ligand and the screen tier at `25` with `12PD` only, evaluate `should_promote` per screened position against that position's own trial spread, redock promoted positions at primary depth, then write the contrast table. Resume through `RowCheckpoint` keyed by `(residue_num, mut_aa, ligand, tier)`.

- [ ] **Step 4: Run to verify they pass**

Run: the canonical test command
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/stages/ tests/test_stage_09.py
git commit -m "Dock the tiered saturation scan and report ligand selectivity"
```

---

### Task 12: Wire the stages up and make the docs true

**Files:**
- Modify: `src/bmcpore/stages/__init__.py`, `README.md`, `docs/testing.md`, `tests/test_docs_testing.py`, `configs/pdua.yaml`, `configs/pduj.yaml`, `docs/plans/README.md`
- Test: `tests/test_cli.py`, `tests/test_stages.py`

**Interfaces:**
- Consumes: every stage above.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_registry_lists_nine_stages_in_pipeline_order():
    assert list(STAGES) == ["01_fetch_homologs", "02_align", "03_conservation",
                            "04_select_targets", "05_coevolution", "06_prepare_structure",
                            "07_ligand_params", "08_ddg_scan", "09_dock_ligands"]

def test_every_stage_in_the_readme_table_exists_and_vice_versa():
    documented = set(re.findall(r"^\| `(\d\d_\w+)`", README, re.M))
    assert documented == set(STAGES)

def test_the_readme_no_longer_says_stages_06_onward_do_not_exist():
    assert "Stages 06 onward do not exist" not in README

def test_dry_run_on_every_stage_writes_nothing_and_starts_no_subprocess(tmp_path):
    for name in STAGES:
        r = STAGES[name](cfg, StageIO(out_dir=tmp_path, dry_run=True))
        assert r.outputs == [] and r.meta["dry_run"] is True
    assert list(tmp_path.iterdir()) == []
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/test_cli.py tests/test_stages.py -k "registry or readme or dry_run" -v`
Expected: FAIL — registry has five entries.

- [ ] **Step 3: Register the four stages and update the prose**

Append the four imports and registry entries. In `README.md`: extend the stage table, move the ddG and docking items out of *What is not here yet*, and state that stages 06–09 need a PyRosetta licence while 01–05 do not. Update the reserved-block wording in both configs, since `rosetta:` and `ligands:` are now read. Add `docs/plans/README.md` naming this plan.

- [ ] **Step 4: Run the whole suite plus each marker**

Run: the canonical test command, then `-m network`, `-m slow`, `-m rosetta`
Expected: default run green with the new counts pinned in `docs/testing.md`.

- [ ] **Step 5: Commit**

```bash
git add src/bmcpore/stages/__init__.py README.md docs/ configs/ tests/
git commit -m "Register stages 06 to 09 and retire the not-yet-written section"
```

---

## Self-Review

**1. Spec coverage.** §4's one-scoring-function decision is Task 4 and its identity test. §5.1's dual scope is Task 8. §5.2's tiering, selectivity contrasts and pore geometry are Tasks 7, 11 and 9. §6's config keys are Task 1. §7's nine validation tests map to Tasks 4 (1, 2, 8), 2 (3), 8 (3, 9), 10 (6, 7) and 11. §8's licensing is Tasks 3 and 6. §9's promotion criterion is Task 7. Stages 10–11 (§5, §3.3) are deferred to the second plan, as stated in the header. No gap found.

**2. Step scan.** Removed three steps that decided nothing ("handle errors", "add validation", "write tests for the stage"). `_run_protocol`'s behaviour is described in one step because the signature and tests do not determine the trial loop; no other step carries a function body.

**3. Type consistency.** `ScoreProtocol` and `VariantScore` are defined in Task 2 and used under those names in Tasks 4, 8 and 10. `trial_spread` is one function, used by Tasks 2, 8 and 7's `should_promote`. `find_equivalent_residues` keeps its name in Tasks 4 and 5. `DockResult.ligand_rmsd` is the convergence measure in both Task 10 and Task 11's column list.

**4. Review Focus.** All five have an owning task and a named test: chain mismatch (Task 5), absent position (Task 4), degenerate trial counts (Tasks 2 and 10), no 3D record (Task 6), stale checkpoint (Task 8).

**5. Proportion.** 12 tasks against a 405-line spec, with assertions rather than implementations in the code blocks. Task 4 is the largest because it carries the decision the whole design rests on.
