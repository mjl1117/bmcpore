import hashlib
import json
import os

import numpy as np
import pytest

from bmcpore.io.manifest import is_current, write_manifest

PARAMS = {"q": 0.55}
TOOLS = {"muscle": "5.3"}


@pytest.fixture
def files(tmp_path):
    out, inp = tmp_path / "o.csv", tmp_path / "i.fasta"
    inp.write_text("x")
    out.write_text("y")
    return out, inp


def _fresh(files, params=PARAMS, tools=TOOLS):
    """Write a manifest and assert it is current, so staleness tests are not vacuous."""
    out, inp = files
    write_manifest(out, [inp], params, tools)
    assert is_current(out, [inp], params, tools)


def test_manifest_is_current_after_write(files):
    out, inp = files
    path = write_manifest(out, [inp], PARAMS, TOOLS)
    assert path == out.with_name("o.csv.manifest.json")
    assert path.exists()
    assert is_current(out, [inp], PARAMS, TOOLS)


def test_manifest_records_sha256_params_tools_and_time(files):
    out, inp = files
    data = json.loads(write_manifest(out, [inp], PARAMS, TOOLS).read_text())
    assert data["inputs"] == {str(inp): hashlib.sha256(b"x").hexdigest()}
    assert data["params"] == PARAMS
    assert data["tools"] == TOOLS
    assert isinstance(data["written_at"], str) and data["written_at"]


def test_manifest_stale_when_input_content_changes(files):
    out, inp = files
    _fresh(files)
    inp.write_text("z")
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_manifest_ignores_mtime_only_change(files):
    out, inp = files
    _fresh(files)
    os.utime(inp, (1_000_000, 1_000_000))
    assert is_current(out, [inp], PARAMS, TOOLS)


def test_manifest_stale_when_param_changes(files):
    out, inp = files
    _fresh(files)
    assert not is_current(out, [inp], {"q": 0.60}, TOOLS)


def test_manifest_stale_when_tool_version_changes(files):
    out, inp = files
    _fresh(files)
    assert not is_current(out, [inp], PARAMS, {"muscle": "5.2"})


def test_manifest_stale_when_output_deleted(files):
    out, inp = files
    _fresh(files)
    out.unlink()
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_manifest_stale_when_input_set_differs(files, tmp_path):
    out, inp = files
    extra = tmp_path / "extra.fasta"
    extra.write_text("e")
    _fresh(files)
    assert not is_current(out, [inp, extra], PARAMS, TOOLS)
    assert not is_current(out, [], PARAMS, TOOLS)


def test_manifest_stale_when_input_missing(files):
    out, inp = files
    _fresh(files)
    inp.unlink()
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_write_manifest_raises_on_missing_input(files, tmp_path):
    out, _ = files
    with pytest.raises(FileNotFoundError):
        write_manifest(out, [tmp_path / "nope.fasta"], PARAMS, TOOLS)


def test_manifest_params_order_independent(files):
    out, inp = files
    _fresh(files, params={"a": 1, "b": 2})
    assert is_current(out, [inp], {"b": 2, "a": 1}, TOOLS)
    assert not is_current(out, [inp], {"a": 1, "b": 3}, TOOLS)


def test_manifest_input_order_independent(files, tmp_path):
    out, inp = files
    other = tmp_path / "j.fasta"
    other.write_text("j")
    write_manifest(out, [inp, other], PARAMS, TOOLS)
    assert is_current(out, [other, inp], PARAMS, TOOLS)


def test_is_current_false_when_manifest_missing(files):
    out, inp = files
    assert not is_current(out, [inp], PARAMS, TOOLS)


@pytest.mark.parametrize("garbage", ["", "{not json", '{"inputs": {}', "[1, 2]", '"str"', "null", '{"inputs": 3}'])
def test_is_current_false_when_manifest_corrupt(files, garbage):
    out, inp = files
    manifest = write_manifest(out, [inp], PARAMS, TOOLS)
    assert is_current(out, [inp], PARAMS, TOOLS)
    manifest.write_text(garbage)
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_is_current_false_when_manifest_is_binary_garbage(files):
    out, inp = files
    manifest = write_manifest(out, [inp], PARAMS, TOOLS)
    manifest.write_bytes(b"\xff\xfe\x00\x80")
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_numpy_scalar_params_are_normalised_to_native(files):
    out, inp = files
    params = {"n": np.int64(3), "f": np.float32(0.5), "flag": np.bool_(True)}
    path = write_manifest(out, [inp], params, TOOLS)
    stored = json.loads(path.read_text())["params"]  # must be re-readable
    assert stored == {"n": 3, "f": 0.5, "flag": True}
    assert type(stored["n"]) is int
    assert is_current(out, [inp], {"n": 3, "f": 0.5, "flag": True}, TOOLS)
    assert is_current(out, [inp], params, TOOLS)


def test_unserialisable_param_raises_clear_error_and_writes_nothing(files):
    out, inp = files
    with pytest.raises(TypeError, match="params"):
        write_manifest(out, [inp], {"p": object()}, TOOLS)
    assert not out.with_name("o.csv.manifest.json").exists()


def test_is_current_false_for_unserialisable_param(files):
    out, inp = files
    _fresh(files)
    assert not is_current(out, [inp], {"p": object()}, TOOLS)


def test_failed_write_leaves_no_tmp_file(files, monkeypatch):
    out, inp = files

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("bmcpore.io.manifest.os.replace", boom)
    with pytest.raises(OSError, match="disk full"):
        write_manifest(out, [inp], PARAMS, TOOLS)
    assert sorted(p.name for p in out.parent.iterdir()) == ["i.fasta", "o.csv"]


# ── output hashing (Ruling 53) ───────────────────────────────────────────────
#
# A manifest vouches for the output it sits beside, so it hashes that output as
# well as the inputs. Every test below edits an OUTPUT and nothing else.


def test_manifest_records_output_sha256(files):
    out, inp = files
    data = json.loads(write_manifest(out, [inp], PARAMS, TOOLS).read_text())
    assert data["outputs"] == {str(out): hashlib.sha256(b"y").hexdigest()}


def test_manifest_stale_when_the_output_changes_by_one_byte(files):
    out, inp = files
    _fresh(files)
    out.write_text("z")  # same length, one byte different
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_manifest_stale_when_the_output_is_truncated_to_empty(files):
    out, inp = files
    _fresh(files)
    out.write_text("")
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_manifest_current_when_the_output_is_rewritten_byte_identically(files):
    """Positive control: re-writing the same bytes must NOT invalidate, or every stage re-runs always."""
    out, inp = files
    _fresh(files)
    out.write_text("y")
    os.utime(out, (1_000_000, 1_000_000))
    assert is_current(out, [inp], PARAMS, TOOLS)


def test_a_manifest_written_before_output_hashing_is_not_current(files):
    """A pre-existing manifest has no 'outputs' key. Fail stale, never fail fresh: re-run."""
    out, inp = files
    manifest = write_manifest(out, [inp], PARAMS, TOOLS)
    data = json.loads(manifest.read_text())
    del data["outputs"]
    manifest.write_text(json.dumps(data))
    assert not is_current(out, [inp], PARAMS, TOOLS)


def test_manifest_stale_when_a_secondary_output_is_edited(files, tmp_path):
    out, inp = files
    side = tmp_path / "meta.json"
    side.write_text("{}")
    write_manifest(out, [inp], PARAMS, TOOLS, outputs=[out, side])
    assert is_current(out, [inp], PARAMS, TOOLS, outputs=[out, side])
    side.write_text('{"edited": true}')
    assert not is_current(out, [inp], PARAMS, TOOLS, outputs=[out, side])


def test_manifest_stale_when_the_output_set_differs(files, tmp_path):
    out, inp = files
    side = tmp_path / "meta.json"
    side.write_text("{}")
    write_manifest(out, [inp], PARAMS, TOOLS, outputs=[out, side])
    assert not is_current(out, [inp], PARAMS, TOOLS)
    assert not is_current(out, [inp], PARAMS, TOOLS, outputs=[out])


def test_manifest_stale_when_a_secondary_output_is_deleted(files, tmp_path):
    out, inp = files
    side = tmp_path / "meta.json"
    side.write_text("{}")
    write_manifest(out, [inp], PARAMS, TOOLS, outputs=[out, side])
    side.unlink()
    assert not is_current(out, [inp], PARAMS, TOOLS, outputs=[out, side])


def test_write_manifest_raises_on_missing_output_and_writes_nothing(files, tmp_path):
    out, inp = files
    with pytest.raises(FileNotFoundError):
        write_manifest(out, [inp], PARAMS, TOOLS, outputs=[out, tmp_path / "nope.json"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["i.fasta", "o.csv"]
