import csv

import pytest

from bmcpore.io.checkpoint import RowCheckpoint

FIELDS = ["residue_num", "wt_aa", "mut_aa", "ddg", "chain"]
KEYS = ("residue_num", "mut_aa")


def _row(num, mut, ddg=1.5, wt="G", chain="A"):
    return {"residue_num": num, "wt_aa": wt, "mut_aa": mut, "ddg": ddg, "chain": chain}


def _read(path):
    return path.read_bytes()


def test_checkpoint_resume_skips_done_and_appends_no_duplicates(tmp_path):
    p = tmp_path / "c.csv"
    RowCheckpoint(p, KEYS, FIELDS).append(_row(37, "A"))
    cp2 = RowCheckpoint(p, KEYS, FIELDS)
    assert cp2.done_keys() == {(37, "A")}
    cp2.append(_row(37, "C"))
    rows = list(cp2.rows())
    assert len(rows) == 2
    assert [r["mut_aa"] for r in rows] == ["A", "C"]


def test_append_of_already_done_key_raises_and_does_not_write(tmp_path):
    p = tmp_path / "c.csv"
    cp = RowCheckpoint(p, KEYS, FIELDS)
    cp.append(_row(37, "A"))
    before = _read(p)
    with pytest.raises(ValueError, match="duplicate"):
        cp.append(_row(37, "A", ddg=9.9))
    # a fresh instance (a resumed run) must also refuse, even given a str key
    with pytest.raises(ValueError, match="duplicate"):
        RowCheckpoint(p, KEYS, FIELDS).append(_row("37", "A"))
    assert _read(p) == before


def test_done_keys_coerces_int_and_keeps_strings(tmp_path):
    p = tmp_path / "c.csv"
    RowCheckpoint(p, KEYS, FIELDS).append(_row(37, "A"))
    (key,) = RowCheckpoint(p, KEYS, FIELDS).done_keys()
    assert key == (37, "A")
    assert type(key[0]) is int
    assert type(key[1]) is str


def test_done_keys_empty_for_missing_file_and_does_not_create_it(tmp_path):
    p = tmp_path / "c.csv"
    cp = RowCheckpoint(p, KEYS, FIELDS)
    assert cp.done_keys() == set()
    assert list(cp.rows()) == []
    assert not p.exists()


def test_header_written_exactly_once(tmp_path):
    p = tmp_path / "c.csv"
    RowCheckpoint(p, KEYS, FIELDS).append(_row(1, "A"))
    RowCheckpoint(p, KEYS, FIELDS).append(_row(2, "A"))
    lines = p.read_text().splitlines()
    assert lines[0] == ",".join(FIELDS)
    assert sum(1 for ln in lines if ln.startswith("residue_num")) == 1
    assert len(lines) == 3


def test_header_mismatch_raises(tmp_path):
    p = tmp_path / "c.csv"
    RowCheckpoint(p, KEYS, FIELDS).append(_row(1, "A"))
    other = RowCheckpoint(p, KEYS, ["residue_num", "mut_aa", "ddg"])
    with pytest.raises(ValueError, match="header"):
        other.done_keys()


def test_key_fields_must_be_subset_of_fieldnames(tmp_path):
    with pytest.raises(ValueError, match="key_fields"):
        RowCheckpoint(tmp_path / "c.csv", ("nope",), FIELDS)


def test_row_missing_key_or_with_extra_field_raises(tmp_path):
    cp = RowCheckpoint(tmp_path / "c.csv", KEYS, FIELDS)
    bad = _row(1, "A")
    del bad["mut_aa"]
    with pytest.raises(ValueError):
        cp.append(bad)
    with pytest.raises(ValueError):
        cp.append({**_row(1, "A"), "extra": 1})
    assert not (tmp_path / "c.csv").exists()


def test_checkpoint_interrupted_run_equals_uninterrupted(tmp_path):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    rows = [_row(1, "A"), _row(2, "C", ddg=-0.25), _row(3, "D", ddg=3.0)]
    cp = RowCheckpoint(a, KEYS, FIELDS)
    cp.append(rows[0])
    cp = RowCheckpoint(a, KEYS, FIELDS)  # "killed" and restarted
    for r in rows[1:]:
        cp.append(r)
    cp = RowCheckpoint(b, KEYS, FIELDS)
    for r in rows:
        cp.append(r)
    assert len(list(RowCheckpoint(a, KEYS, FIELDS).rows())) == 3
    assert _read(a) == _read(b)


def test_checkpoint_tolerates_truncated_final_line(tmp_path):
    p = tmp_path / "c.csv"
    cp = RowCheckpoint(p, KEYS, FIELDS)
    cp.append(_row(37, "A"))
    with open(p, "a", newline="") as fh:
        fh.write("38,G,")  # killed mid-row: too few fields, no newline
    cp2 = RowCheckpoint(p, KEYS, FIELDS)
    assert cp2.done_keys() == {(37, "A")}
    assert [r["residue_num"] for r in cp2.rows()] == ["37"]


def test_truncated_final_line_with_full_field_count_is_dropped(tmp_path):
    """A cut inside the last field still has 5 fields but is unterminated: not trusted."""
    p = tmp_path / "c.csv"
    RowCheckpoint(p, KEYS, FIELDS).append(_row(37, "A"))
    with open(p, "a", newline="") as fh:
        fh.write("38,G,C,-1.2,")  # chain cut off entirely; 5 fields, no newline
    cp2 = RowCheckpoint(p, KEYS, FIELDS)
    assert cp2.done_keys() == {(37, "A")}


def test_append_after_truncated_tail_repairs_file(tmp_path):
    p = tmp_path / "c.csv"
    RowCheckpoint(p, KEYS, FIELDS).append(_row(37, "A"))
    with open(p, "a", newline="") as fh:
        fh.write("38,G,")
    cp = RowCheckpoint(p, KEYS, FIELDS)
    cp.append(_row(38, "C"))
    with open(p, newline="") as fh:
        parsed = list(csv.DictReader(fh))
    assert [(r["residue_num"], r["mut_aa"]) for r in parsed] == [("37", "A"), ("38", "C")]
    assert all(None not in r and None not in r.values() for r in parsed)


def test_truncated_header_is_rewritten_on_first_append(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("residue_num,wt_")
    cp = RowCheckpoint(p, KEYS, FIELDS)
    assert cp.done_keys() == set()
    cp.append(_row(1, "A"))
    assert p.read_text().splitlines()[0] == ",".join(FIELDS)
    assert cp.done_keys() == {(1, "A")}


def test_values_with_commas_and_quotes_round_trip(tmp_path):
    p = tmp_path / "c.csv"
    cp = RowCheckpoint(p, KEYS, FIELDS)
    cp.append(_row(5, "A", wt='a,"b"'))
    assert next(RowCheckpoint(p, KEYS, FIELDS).rows())["wt_aa"] == 'a,"b"'
