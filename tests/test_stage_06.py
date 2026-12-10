"""Stage 06: the prepared assembly, its chain verification, and its back-mutations.

Offline: RCSB is replaced by a function that copies a locally generated assembly (see
``tests/test_structure.py``; nothing is committed, ``*.pdb1`` is gitignored on purpose) into the
place the stage asked for. Every assembly lives in ``tmp_path``.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import sys
from types import SimpleNamespace

import pytest

from bmcpore.config import BackMutationCfg, RosettaCfg, SymmetryCfg, load_config
from bmcpore.stages import STAGES, StageIO, manifest_path_for
from bmcpore.stages import s06_prepare_structure as s06
from bmcpore.structure import ChainMismatch, assembly_chains

from .conftest import CONFIGS
from .test_structure import CHAINS, SEQ, _records, write_assembly


def make_cfg(chains=CHAINS, n_chains=6, back_mutations=(), pdb_id="3NGK"):
    base = load_config(CONFIGS / "pdua.yaml")
    return dataclasses.replace(
        base,
        structure=dataclasses.replace(base.structure, pdb_id=pdb_id, n_chains=n_chains,
                                      back_mutations=list(back_mutations)),
        symmetry=SymmetryCfg(equivalent_chains=list(chains)),
    )


@pytest.fixture
def rcsb(monkeypatch):
    """Stand in for RCSB: ``rcsb.serve(path)`` picks the file fetches deliver; ``rcsb.calls`` lists them."""
    state = SimpleNamespace(path=None, calls=[])

    def fetch(pdb_id, dest):
        state.calls.append(pdb_id)
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / f"{pdb_id.upper()}.pdb1"
        shutil.copy(state.path, target)
        return target

    state.serve = lambda path: setattr(state, "path", path)
    monkeypatch.setattr(s06, "fetch_pdb", fetch)
    return state


def hexamer(tmp_path, **kw):
    return write_assembly(tmp_path / "served_hexamer.pdb1", CHAINS, layout="models", **kw)


def run(cfg, tmp_path, **kw):
    return s06.run(cfg, StageIO(out_dir=tmp_path / "out", **kw))


# --------------------------------------------------------------------------------------------
# Chain verification: the refusals, and that they happen before anything is written or mutated
# --------------------------------------------------------------------------------------------

def test_configured_chains_absent_from_the_assembly_are_refused(rcsb, tmp_path):
    rcsb.serve(write_assembly(tmp_path / "three.pdb1", "ABC", layout="models"))
    with pytest.raises(ChainMismatch, match=r"D, E, F"):
        run(make_cfg("ABCDEF"), tmp_path)


def test_a_chain_count_disagreeing_with_n_chains_is_refused(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    with pytest.raises(ChainMismatch, match="n_chains"):
        run(make_cfg(["A", "B"], n_chains=6), tmp_path)


def test_a_truncated_chain_is_refused_before_anything_is_written(rcsb, tmp_path):
    """Six chains A-F are all present, so identity passes; chain F has four residues, so content must not."""
    rcsb.serve(write_assembly(tmp_path / "ragged.pdb1", CHAINS, layout="models", last_chain_residues=4))
    with pytest.raises(ChainMismatch, match=rf"A: {len(SEQ)}.*F: 4"):
        run(make_cfg(), tmp_path)
    assert not (tmp_path / "out" / s06.OUTPUT).exists() and not (tmp_path / "out" / s06.META).exists()


def test_a_truncated_chain_is_refused_before_a_pose_is_loaded(rcsb, tmp_path, monkeypatch):
    rcsb.serve(write_assembly(tmp_path / "ragged.pdb1", CHAINS, layout="models", last_chain_residues=4))
    monkeypatch.setattr(s06, "_load_pose", lambda *a, **k: pytest.fail("a pose was loaded for a ragged assembly"))
    with pytest.raises(ChainMismatch):
        run(make_cfg(back_mutations=[BackMutationCfg(3, "A", "K")]), tmp_path)


def test_a_refused_run_writes_no_output_and_no_manifest(rcsb, tmp_path):
    rcsb.serve(write_assembly(tmp_path / "three.pdb1", "ABC", layout="models"))
    with pytest.raises(ChainMismatch):
        run(make_cfg("ABCDEF"), tmp_path)
    out = tmp_path / "out"
    assert not (out / s06.OUTPUT).exists() and not (out / s06.META).exists()
    assert not manifest_path_for(out / s06.OUTPUT).exists()
    assert not (out / (s06.OUTPUT + ".tmp")).exists()


def test_a_refused_rerun_leaves_the_previous_good_output_byte_for_byte(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    run(make_cfg(), tmp_path)
    out = tmp_path / "out" / s06.OUTPUT
    good = out.read_bytes()
    with pytest.raises(ChainMismatch):
        run(make_cfg("ABCDEFG", n_chains=7), tmp_path)
    assert out.read_bytes() == good
    still, _ = s06._stale_reason(out, tmp_path / "out" / s06.META, s06._raw_path(make_cfg(), StageIO(out_dir=tmp_path / "out")),
                                 s06._params(make_cfg()))
    assert still is None  # and the manifest still vouches for exactly those bytes


def test_chains_are_verified_before_a_pose_is_loaded(rcsb, tmp_path, monkeypatch):
    """With a back-mutation configured, a chain mismatch must stop the run before PyRosetta is used."""
    rcsb.serve(write_assembly(tmp_path / "three.pdb1", "ABC", layout="models"))

    def forbidden(*a, **k):
        raise AssertionError("a pose was loaded for a structure whose chains were never verified")

    monkeypatch.setattr(s06, "_load_pose", forbidden)
    with pytest.raises(ChainMismatch):
        run(make_cfg("ABCDEF", back_mutations=[BackMutationCfg(3, "A", "K")]), tmp_path)


# --------------------------------------------------------------------------------------------
# The run itself
# --------------------------------------------------------------------------------------------

def test_the_prepared_assembly_has_the_six_chains_and_none_of_the_clutter(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    r = run(make_cfg(), tmp_path)
    prepared = tmp_path / "out" / s06.OUTPUT
    assert r.outputs == [prepared, tmp_path / "out" / s06.META]
    assert assembly_chains(prepared) == CHAINS
    assert _records(prepared, "HETATM") == []
    assert r.meta["chains"] == CHAINS and r.meta["n_models"] == 6
    assert r.meta["n_residues"] == 6 * len(SEQ)
    assert r.meta["n_residues_per_chain"] == {c: len(SEQ) for c in CHAINS}
    assert r.meta["dropped_het_residues"] == {"HOH": 12, "PGO": 6}
    assert r.meta["n_alt_conformer_atoms_dropped"] == 6
    assert r.meta["back_mutations_applied"] == []
    assert json.loads((tmp_path / "out" / s06.META).read_text()) == {
        k: v for k, v in r.meta.items() if k not in ("dry_run", "would_run", "rerun_reason")}
    assert r.skipped is False and rcsb.calls == ["3NGK"]


def test_the_stage_is_registered_in_pipeline_order_after_coevolution():
    assert STAGES[s06.STAGE] is s06.run and s06.STAGE == "06_prepare_structure"
    assert list(STAGES)[list(STAGES).index(s06.STAGE) - 1] == "05_coevolution"


def test_a_second_run_is_a_no_op_and_does_not_fetch(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    first = run(make_cfg(), tmp_path)
    second = run(make_cfg(), tmp_path)
    assert second.skipped is True and second.outputs == first.outputs
    assert second.meta["chains"] == CHAINS and second.meta["would_run"] is False
    assert rcsb.calls == ["3NGK"]


def test_force_fetches_again(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    run(make_cfg(), tmp_path)
    r = run(make_cfg(), tmp_path, force=True)
    assert r.skipped is False and r.meta["rerun_reason"] == "forced"
    assert rcsb.calls == ["3NGK", "3NGK"]


def test_an_edit_to_the_prepared_structure_forces_a_rerun(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    run(make_cfg(), tmp_path)
    prepared = tmp_path / "out" / s06.OUTPUT
    prepared.write_text(prepared.read_text() + "REMARK edited\n")
    r = run(make_cfg(), tmp_path)
    assert r.skipped is False
    assert "REMARK edited" not in prepared.read_text()
    assert rcsb.calls == ["3NGK"]  # the download was still there; no network for a rebuild


def test_a_sidecar_that_disagrees_with_the_structure_is_rebuilt(rcsb, tmp_path):
    from bmcpore.stages.common import write_json

    rcsb.serve(hexamer(tmp_path))
    run(make_cfg(), tmp_path)
    meta = tmp_path / "out" / s06.META
    side = json.loads(meta.read_text())
    side["n_residues_per_chain"] = {**side["n_residues_per_chain"], "F": 4}
    write_json(meta, side)
    # Re-vouch for the doctored pair, so only the chain cross-check can notice.
    from bmcpore.io import write_manifest

    out = tmp_path / "out" / s06.OUTPUT
    write_manifest(out, [tmp_path / "out" / "rcsb" / "3NGK.pdb1"],
                   {**s06._params(make_cfg()), "sidecar_sha256": s06._sha256(meta)}, {}, outputs=[out, meta])
    reason, _ = s06._stale_reason(out, meta, tmp_path / "out" / "rcsb" / "3NGK.pdb1", s06._params(make_cfg()))
    assert reason == "sidecar and prepared.pdb disagree"


@pytest.mark.parametrize("changed", [
    dataclasses.replace(make_cfg(), pore_positions=[37, 43]),  # 43 is outside the restraint residues 37-41, so the required set grows
    make_cfg(n_chains=6, chains="ABCDEF", pdb_id="5D6V"),
    make_cfg(back_mutations=[BackMutationCfg(3, "A", "K")]),
])
def test_a_changed_structure_parameter_makes_the_output_stale(rcsb, tmp_path, changed):
    rcsb.serve(hexamer(tmp_path))
    run(make_cfg(), tmp_path)
    out = tmp_path / "out"
    reason, _ = s06._stale_reason(out / s06.OUTPUT, out / s06.META, s06._raw_path(changed, StageIO(out_dir=out)),
                                  s06._params(changed))
    assert reason is not None


def test_the_protocol_is_a_parameter_only_when_there_is_a_back_mutation():
    """PduA's output does not depend on the Rosetta protocol and must not go stale when it changes."""
    plain = make_cfg()
    other = dataclasses.replace(plain, rosetta=dataclasses.replace(plain.rosetta, n_trials=3))
    assert s06._params(plain) == s06._params(other)
    with_mut = make_cfg(back_mutations=[BackMutationCfg(3, "A", "K")])
    other_mut = dataclasses.replace(with_mut, rosetta=dataclasses.replace(with_mut.rosetta, n_trials=3))
    assert s06._params(with_mut) != s06._params(other_mut)


def test_a_run_with_no_back_mutations_needs_no_pyrosetta(rcsb, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyrosetta", None)  # `import pyrosetta` now raises
    rcsb.serve(hexamer(tmp_path))
    assert run(make_cfg(), tmp_path).skipped is False


def test_a_crash_while_replacing_outputs_leaves_no_manifest_vouching_for_them(rcsb, tmp_path, monkeypatch):
    rcsb.serve(hexamer(tmp_path))
    run(make_cfg(), tmp_path)
    out = tmp_path / "out" / s06.OUTPUT

    def crash(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(s06, "write_json", crash)
    with pytest.raises(OSError):
        run(make_cfg(), tmp_path, force=True)
    assert not manifest_path_for(out).exists()


def _guarded_run(rcsb, tmp_path, monkeypatch, rewrite):
    """Run stage 06 with a back-mutation whose pose is faked and whose dump is rewritten by ``rewrite``.

    No PyRosetta: the pose is a placeholder, ``apply_back_mutations`` does nothing, and
    ``_dump_pose`` writes the staged cleaned file back out after ``rewrite`` has altered its text,
    which is what a dump that renumbered or relabelled would do.
    """
    rcsb.serve(hexamer(tmp_path))
    monkeypatch.setattr(s06, "_load_pose", lambda path, protocol: object())
    monkeypatch.setattr(s06, "apply_back_mutations", lambda *a, **k: None)
    monkeypatch.setattr(s06, "_dump_pose", lambda pose, path: path.write_text(rewrite(path.read_text())))
    return run(make_cfg(back_mutations=[BackMutationCfg(3, "A", "K")]), tmp_path)


def _renumber_chain_f(text):
    return "\n".join(ln[:22] + f"{int(ln[22:26]) + 1:4d}" + ln[26:] if ln.startswith("ATOM") and ln[21] == "F" else ln
                     for ln in text.splitlines()) + "\n"


def _relabel_chain_f(text):
    return "\n".join(ln[:21] + "G" + ln[22:] if ln.startswith("ATOM") and ln[21] == "F" else ln
                     for ln in text.splitlines()) + "\n"


def _drop_a_residue(text):
    return "\n".join(ln for ln in text.splitlines() if not (ln.startswith("ATOM") and ln[21] == "F" and ln[22:26] == "   9")) + "\n"


def _add_an_insertion_code(text):
    done = []

    def fix(ln):
        if ln.startswith("ATOM") and ln[21] == "F" and ln[22:26] == "  12":
            done.append(1)
            return ln[:26] + "A" + ln[27:]
        return ln

    out = "\n".join(fix(ln) for ln in text.splitlines()) + "\n"
    assert done, "the fake dump must actually have set an insertion code"
    return out


@pytest.mark.parametrize("rewrite", [_renumber_chain_f, _relabel_chain_f, _drop_a_residue, _add_an_insertion_code],
                         ids=["renumbered", "relabelled", "residue lost", "insertion code added"])
def test_a_dump_that_changes_chains_or_numbering_is_refused_and_commits_nothing(rcsb, tmp_path, monkeypatch, rewrite):
    """The guard that stands between a Rosetta dump and every downstream stage's residue addressing."""
    with pytest.raises(RuntimeError, match="changed the chains or their residue numbering"):
        _guarded_run(rcsb, tmp_path, monkeypatch, rewrite)
    out = tmp_path / "out"
    assert sorted(p.name for p in out.iterdir()) == ["rcsb"]  # no prepared.pdb, sidecar, manifest or temp file


def test_a_dump_that_preserves_chains_and_numbering_is_committed(rcsb, tmp_path, monkeypatch):
    """The other half: the same fakes with an identity rewrite succeed, so the refusals above are the guard's."""
    r = _guarded_run(rcsb, tmp_path, monkeypatch, lambda text: text)
    assert r.skipped is False and (tmp_path / "out" / s06.OUTPUT).exists()


def test_every_source_of_a_position_the_config_addresses_is_required():
    base = dataclasses.replace(make_cfg(), pore_positions=[],
                               docking=dataclasses.replace(make_cfg().docking, pore_constraint_residues=[]))
    assert s06._required_positions(base) == []
    assert s06._required_positions(dataclasses.replace(base, pore_positions=[37, 40])) == [37, 40]
    with_anchor = dataclasses.replace(base, docking=dataclasses.replace(base.docking, pore_constraint_residues=[38, 39, 40, 41, 42]))
    assert s06._required_positions(with_anchor) == [38, 39, 40, 41, 42]
    with_mut = dataclasses.replace(base, structure=dataclasses.replace(
        base.structure, back_mutations=[BackMutationCfg(25, "A", "K")]))
    assert s06._required_positions(with_mut) == [25]
    both = dataclasses.replace(with_anchor, pore_positions=[40, 42], structure=with_mut.structure)
    assert s06._required_positions(both) == [25, 38, 39, 40, 41, 42]  # unioned, sorted, no duplicate


def test_the_stage_refuses_a_structure_lacking_a_position_only_the_anchors_name(rcsb, tmp_path):
    """Position 42 is a docking anchor, not a pore position: a chain set stopping at 41 must still be refused."""
    rcsb.serve(write_assembly(tmp_path / "short.pdb1", CHAINS, layout="models", all_chains_residues=41))
    base = make_cfg()
    wide = dataclasses.replace(base, docking=dataclasses.replace(base.docking, pore_constraint_residues=[37, 38, 39, 40, 41, 42]))
    with pytest.raises(ChainMismatch, match="position 42"):
        run(wide, tmp_path)


def test_a_dry_run_writes_nothing_and_does_not_fetch(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    r = run(make_cfg(), tmp_path, dry_run=True)
    assert r.skipped is False and r.outputs == []
    assert r.meta["would_run"] is True and r.meta["would_write"]
    assert rcsb.calls == [] and not (tmp_path / "out").exists()


def test_a_dry_run_of_a_current_stage_reports_it_current(rcsb, tmp_path):
    rcsb.serve(hexamer(tmp_path))
    run(make_cfg(), tmp_path)
    r = run(make_cfg(), tmp_path, dry_run=True)
    assert r.skipped is True and r.meta["would_run"] is False and rcsb.calls == ["3NGK"]


# --------------------------------------------------------------------------------------------
# Back-mutation on a real pose
# --------------------------------------------------------------------------------------------

from .test_rosetta_variants import CHAINS as RING_CHAINS  # noqa: E402
from .test_rosetta_variants import PROTOCOL as RING_PROTOCOL  # noqa: E402
from .test_rosetta_variants import pose  # noqa: E402,F401 - the module-scoped fixture, reused


@pytest.mark.rosetta
def test_the_stage_reverts_a_crystallised_mutation_in_every_chain(rcsb, tmp_path, pose):  # noqa: F811
    """The ring fixture stands in for a crystal: dumped as one model of chains A-F, S at 40, and
    reverted S -> Q the way the stage reverts K25A in 5D6V."""
    served = tmp_path / "ring.pdb1"
    pose.dump_pdb(str(served))
    rcsb.serve(served)
    rosetta = RosettaCfg(score_function=RING_PROTOCOL.score_function, repack_radius=RING_PROTOCOL.repack_radius,
                         n_trials=RING_PROTOCOL.n_trials,
                         backbone_minimization=RING_PROTOCOL.backbone_minimization,
                         clash_fa_rep_fraction=RING_PROTOCOL.clash_fa_rep_fraction, seed=RING_PROTOCOL.seed)
    cfg = dataclasses.replace(make_cfg(RING_CHAINS, back_mutations=[BackMutationCfg(40, "S", "Q")]), rosetta=rosetta)
    r = run(cfg, tmp_path)

    import pyrosetta

    result = pyrosetta.pose_from_file(str(tmp_path / "out" / s06.OUTPUT))
    from bmcpore.rosetta.variants import find_equivalent_residues

    names = [result.residue(i).name1() for i in find_equivalent_residues(result, 40, RING_CHAINS)]
    assert names == ["Q"] * 6
    assert r.meta["back_mutations_applied"] == [{"position": 40, "from": "S", "to": "Q", "chains": RING_CHAINS}]
    assert assembly_chains(tmp_path / "out" / s06.OUTPUT) == RING_CHAINS
