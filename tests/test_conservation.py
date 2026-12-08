import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bmcpore.conservation import (
    column_frequencies,
    conservation_table,
    gap_fraction,
    relative_entropy,
    shannon_entropy,
)

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_alignment.fasta"

EXPECTED_COLUMNS = [
    "ref_aa", "msa_col", "n_sequences", "gap_fraction", "n_aa_types", "shannon_H",
    "mutability", "conservation", "rel_entropy", "observed", "ref_standard",
] + [f"freq_{aa}" for aa in "ACDEFGHIKLMNPQRSTVWY"]


def test_uniform_column_has_mutability_one():
    freqs = column_frequencies("ACDEFGHIKLMNPQRSTVWY")
    assert shannon_entropy(freqs) == pytest.approx(np.log2(20))
    assert shannon_entropy(freqs) / np.log2(20) == pytest.approx(1.0)


def test_single_residue_column_has_mutability_zero():
    assert shannon_entropy(column_frequencies("AAAA")) == pytest.approx(0.0)


def test_two_residues_equal_split_is_one_bit():
    assert shannon_entropy(column_frequencies("AACC")) == pytest.approx(1.0)


def test_gap_fraction_counts_dash_dot_and_X():
    assert gap_fraction("A-.XA") == pytest.approx(0.6)


def test_frequencies_exclude_gaps_from_denominator():
    f = column_frequencies("AA--")
    assert f["A"] == pytest.approx(1.0)


def test_relative_entropy_is_zero_for_uniform_column():
    """KL from a uniform background is 0 when the column IS uniform."""
    assert relative_entropy(column_frequencies("ACDEFGHIKLMNPQRSTVWY")) == pytest.approx(0.0)


def test_relative_entropy_is_log2_20_for_single_residue_column():
    assert relative_entropy(column_frequencies("AAAA")) == pytest.approx(np.log2(20))


# ── fixtures and helpers ─────────────────────────────────────────────────────
# tiny_alignment.fasta: REF + 7 homologs, 60 columns. REF carries '-' at 0-based
# columns 10 and 11 (insertions in the homologs), so it has 58 residues and
# residue numbers diverge from column numbers after column 9.
_REF_GAP_COLS = (10, 11)


def _read_fasta(path):
    records, name, buf = [], None, []
    for line in path.read_text().splitlines():
        if line.startswith(";") or not line.strip():
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(buf)))
            name, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    records.append((name, "".join(buf)))
    return records


def _tiny():
    """The seeded fixture as (id, aligned_seq) records, unmodified."""
    return _read_fasta(FIXTURE)


_ref_length = sum(1 for c in _tiny()[0][1] if c != "-")


def _set_column(records, col, chars):
    """Copy of records with column ``col`` replaced by ``chars`` (one per record)."""
    assert len(chars) == len(records)
    return [(n, s[:col] + c + s[col + 1:]) for (n, s), c in zip(records, chars)]


def _resnum_of_col(records, col):
    return sum(1 for c in records[0][1][: col + 1] if c != "-")


_GAP_COL = 20
_the_gap_position = _resnum_of_col(_tiny(), _GAP_COL)


def _aln_with_all_gap_column():
    """Fixture with column 20 = 'X' in REF and '-' in every homolog.

    REF must hold a non-'-' character there to keep a residue number; 'X' is
    non-standard, so the column has zero standard residues (n_sequences == 0).
    """
    recs = _tiny()
    return _set_column(recs, _GAP_COL, "X" + "-" * (len(recs) - 1))


def _aln_with_ref_X_at_position_3():
    """Fixture with REF = 'X' at residue 3 (column 2) and no standard residue
    anywhere in that column: homologs alternate 'X' and '-'."""
    recs = _tiny()
    chars = "X" + "".join("X" if i % 2 else "-" for i in range(len(recs) - 1))
    return _set_column(recs, 2, chars)


def _aln_with_ref_X_but_observed_homologs():
    """REF = 'X' at residue 3 but the homologs keep their random residues."""
    recs = _tiny()
    return [(recs[0][0], recs[0][1][:2] + "X" + recs[0][1][3:])] + recs[1:]


# ── conservation_table: unobserved and non-standard positions ────────────────
# Review Focus 3
def test_all_gap_column_is_marked_unobserved_not_invariant():
    df = conservation_table(_aln_with_all_gap_column(), "REF")
    row = df.loc[_the_gap_position]
    assert row["n_sequences"] == 0
    assert row["observed"] is False
    assert pd.isna(row["mutability"])      # NOT 0.0
    assert pd.isna(row["conservation"])    # 1 - NaN, not "perfectly conserved"
    # H == 0.0 is the signature of a perfectly conserved column: must be NaN too
    assert pd.isna(row["shannon_H"])
    assert pd.isna(row["rel_entropy"])
    assert row["n_aa_types"] == 0          # counts stay numeric
    assert row["gap_fraction"] == pytest.approx(1.0)


# Review Focus 4
def test_nonstandard_reference_residue_keeps_its_residue_number():
    df = conservation_table(_aln_with_ref_X_at_position_3(), "REF")
    assert 3 in df.index
    assert df.loc[3, "observed"] is False       # no standard residue anywhere in the column
    assert df.loc[3, "ref_standard"] is False   # and the reference residue is not standard
    assert df.loc[3, "ref_aa"] == "X"
    assert df.index.max() == _ref_length      # numbering not shifted


def test_observed_means_homologs_supply_standard_residues_not_ref_is_standard():
    """Pins the definition: observed == (n_sequences > 0). A non-standard REF
    residue whose column is populated by homologs is still observed."""
    df = conservation_table(_aln_with_ref_X_but_observed_homologs(), "REF")
    assert df.loc[3, "ref_aa"] == "X"
    assert df.loc[3, "n_sequences"] > 0
    assert df.loc[3, "observed"] is True
    assert df.loc[3, "ref_standard"] is False   # independent of observed
    for col in ("mutability", "conservation", "shannon_H", "rel_entropy"):
        assert not pd.isna(df.loc[3, col])


def test_ref_standard_true_for_standard_residues_and_independent_of_observed():
    df = conservation_table(_aln_with_all_gap_column(), "REF")
    assert df.loc[1, "ref_standard"] is True
    assert df.loc[1, "observed"] is True
    # all-gap column: REF is X there -> neither flag
    assert df.loc[_the_gap_position, "ref_standard"] is False
    assert df.loc[_the_gap_position, "observed"] is False
    # standard reference residue over an otherwise empty column: ref_standard
    # True while the column holds only the reference's own residue (observed
    # via the reference itself, n_sequences == 1)
    recs = _tiny()
    aln = _set_column(recs, _GAP_COL, recs[0][1][_GAP_COL] + "-" * (len(recs) - 1))
    row = conservation_table(aln, "REF").loc[_the_gap_position]
    assert row["ref_standard"] is True and row["observed"] is True and row["n_sequences"] == 1
    # every row's flag matches its ref_aa
    full = conservation_table(_tiny(), "REF")
    assert all(r is (a in "ACDEFGHIKLMNPQRSTVWY") for r, a in zip(full["ref_standard"], full["ref_aa"]))
    assert full["ref_standard"].all()


def test_single_standard_residue_makes_a_position_observed_and_invariant():
    """The boundary: one standard residue is enough to be observed (n_sequences == 1),
    and that position is genuinely invariant: mutability 0.0, not NaN."""
    recs = _tiny()
    aln = _set_column(recs, _GAP_COL, "X" + "A" + "-" * (len(recs) - 2))
    row = conservation_table(aln, "REF").loc[_the_gap_position]
    assert row["n_sequences"] == 1
    assert row["observed"] is True
    assert row["mutability"] == pytest.approx(0.0)
    assert row["conservation"] == pytest.approx(1.0)


def test_observed_is_true_exactly_where_n_sequences_positive():
    df = conservation_table(_aln_with_all_gap_column(), "REF")
    assert (~df["observed"].astype(bool)).sum() == 1  # exactly the one planted column
    for resnum, row in df.iterrows():
        assert row["observed"] is (row["n_sequences"] > 0)


# ── conservation_table: types ────────────────────────────────────────────────
def test_table_survives_a_json_dumps_round_trip_including_nan():
    """Guards only that the table (NaN rows included) can be json-dumped at all.
    It does NOT detect numpy.int64 leakage: pandas to_dict(orient="records")
    already converts int64 to int, so that claim belongs to
    test_cells_are_python_bool_and_int_not_numpy."""
    rec_nan = conservation_table(_aln_with_all_gap_column(), "REF").reset_index().to_dict(orient="records")
    assert any(pd.isna(r["mutability"]) for r in rec_nan)  # NaN really present
    back = json.loads(json.dumps(rec_nan))
    assert len(back) == len(rec_nan)
    df = conservation_table(_tiny(), "REF")
    assert json.loads(json.dumps(df.reset_index().to_dict(orient="records")))


def test_records_hold_only_native_python_scalars():
    for recs in (_tiny(), _aln_with_all_gap_column()):
        out = conservation_table(recs, "REF").reset_index().to_dict(orient="records")
        assert out
        for rec in out:
            for key, v in rec.items():
                assert type(v) in (int, float, str, bool), (key, type(v))


def test_cells_are_python_bool_and_int_not_numpy():
    """Owns the numpy claim: cell values read via iterrows are Python bool/int,
    never numpy.bool_/numpy.int64 (the to_dict boundary hides int64 leaks)."""
    df = conservation_table(_aln_with_all_gap_column(), "REF")
    for _, row in df.iterrows():
        assert type(row["observed"]) is bool
        assert type(row["ref_standard"]) is bool
        assert type(row["n_sequences"]) is int
        assert type(row["msa_col"]) is int


# ── conservation_table: structure and conventions ────────────────────────────
def test_columns_and_order_match_the_contract():
    df = conservation_table(_tiny(), "REF")
    assert df.index.name == "residue_num"
    assert list(df.columns) == EXPECTED_COLUMNS


def test_msa_col_is_zero_based_and_skips_reference_insertions():
    recs = _tiny()
    ref = recs[0][1]
    df = conservation_table(recs, "REF")
    assert len(df) == _ref_length == 58
    assert list(df.index) == list(range(1, 59))
    assert df.loc[1, "msa_col"] == 0                  # 0-based
    assert df.loc[10, "msa_col"] == 9
    assert df.loc[11, "msa_col"] == 12                # columns 10, 11 skipped
    assert df.loc[58, "msa_col"] == len(ref) - 1
    assert not set(_REF_GAP_COLS) & set(df["msa_col"])
    for resnum, row in df.iterrows():                 # msa_col really addresses ref_aa
        assert ref[row["msa_col"]] == row["ref_aa"]


def test_table_values_agree_with_the_scalar_functions():
    recs = _tiny()
    df = conservation_table(recs, "REF")
    checked = 0
    for resnum, row in df.iterrows():
        col = "".join(s[row["msa_col"]] for _, s in recs)
        f = column_frequencies(col)
        H = shannon_entropy(f)
        assert row["shannon_H"] == pytest.approx(H)
        assert row["mutability"] == pytest.approx(H / np.log2(20))
        assert row["conservation"] == pytest.approx(1 - H / np.log2(20))
        assert row["rel_entropy"] == pytest.approx(relative_entropy(f))
        assert row["gap_fraction"] == pytest.approx(gap_fraction(col))
        assert row["n_sequences"] == sum(c in "ACDEFGHIKLMNPQRSTVWY" for c in col)
        assert row["n_aa_types"] == sum(v > 0 for v in f.values())
        assert row["freq_A"] == pytest.approx(f["A"])
        checked += 1
    assert checked == 58


def test_reference_found_by_substring_of_record_id():
    recs = [("sp|P0A1C7|PDUA", s) if n == "REF" else (n, s) for n, s in _tiny()]
    df = conservation_table(recs, "P0A1C7")
    assert len(df) == _ref_length


def test_missing_reference_raises_value_error():
    with pytest.raises(ValueError, match="NOPE"):
        conservation_table(_tiny(), "NOPE")


def test_unequal_alignment_lengths_raise_value_error():
    recs = _tiny()
    recs[3] = (recs[3][0], recs[3][1][:-1])
    with pytest.raises(ValueError, match="length"):
        conservation_table(recs, "REF")


# ── reachability, case handling, fixture provenance ──────────────────────────
def test_ref_standard_true_implies_observed_and_docstring_says_not_equivalent():
    """(ref_standard True, observed False) is unreachable: a standard reference
    residue is itself counted in n_sequences. The other three states are
    reachable, so the flags are not equivalent; the docstring must say so."""
    states = set()
    for recs in (_tiny(), _aln_with_all_gap_column(), _aln_with_ref_X_at_position_3(),
                 _aln_with_ref_X_but_observed_homologs()):
        df = conservation_table(recs, "REF")
        states |= set(zip(df["ref_standard"], df["observed"]))
    assert (True, False) not in states
    assert states == {(True, True), (False, False), (False, True)}
    doc = conservation_table.__doc__
    assert "not equivalent to ``observed``" in doc
    assert "independent of ``observed``" not in doc
    assert "unreachable" in doc


def test_lowercase_reference_residue_is_uppercased_consistently():
    """Columns are counted from the upper-cased matrix, so ref_aa and
    ref_standard must follow the same case rule."""
    recs = _tiny()
    ref = recs[0][1]
    lower = [(recs[0][0], ref[:4] + ref[4].lower() + ref[5:])] + recs[1:]
    df = conservation_table(lower, "REF")
    upper_df = conservation_table(recs, "REF")
    assert df.loc[5, "ref_aa"] == ref[4].upper()
    assert df.loc[5, "ref_standard"] is True
    assert df.loc[5, "n_sequences"] == upper_df.loc[5, "n_sequences"]
    assert df.equals(upper_df)


def _regenerate_fixture_records():
    """Rebuild the fixture from the recipe in its header comment."""
    import random

    rng = random.Random(20261206)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    ref = [rng.choice(alphabet) for _ in range(60)]
    for c in _REF_GAP_COLS:
        ref[c] = "-"
    out = [("REF", "".join(ref))]
    for k in range(1, 8):
        out.append((f"S{k}", "".join("-" if rng.random() < 0.1 else rng.choice(alphabet)
                                      for _ in range(60))))
    return out


def test_fixture_is_reproduced_by_its_recorded_seed_and_recipe():
    """Compares parsed records (not bytes: the header comment and trailing
    newline are not part of the data) and checks the header names the seed."""
    header = FIXTURE.read_text().splitlines()
    assert any("random.Random(20261206)" in line for line in header if line.startswith(";"))
    assert _regenerate_fixture_records() == _tiny()


# ── reference selection must be strict, like find_reference_row ───────────────

def _ids_with(ref_id_a, ref_id_b):
    """Two 4-column records whose sequences differ, so selecting the wrong row changes ref_aa."""
    return [(ref_id_a, "AAAA"), (ref_id_b, "CDEF"), ("other|X", "CDEF")]


def test_decoy_header_containing_the_accession_is_not_selected_as_the_reference():
    from bmcpore.conservation import conservation_table as ct

    df = ct(_ids_with("sp|XP0A1C7Z|DECOY", "sp|P0A1C7|PDUA"), "P0A1C7")
    assert "".join(df["ref_aa"]) == "CDEF"  # the real reference's residues, not the decoy's AAAA


def test_ambiguous_reference_raises_instead_of_taking_the_first_row():
    from bmcpore.align import ReferenceNotFound

    with pytest.raises(ReferenceNotFound, match="ambiguous"):
        conservation_table(_ids_with("a|P0A1C7|x", "b|P0A1C7|y"), "P0A1C7")


def test_reference_found_in_a_late_row_numbers_residues_from_that_row():
    """MUSCLE reordered the reference to row 162; row position must not matter."""
    recs = [(f"tr|A{i}|H{i}", "AAAA") for i in range(5)] + [("sp|P0A1C7|PDUA", "CD-F")]
    df = conservation_table(recs, "P0A1C7")
    assert list(df["ref_aa"]) == ["C", "D", "F"] and list(df.index) == [1, 2, 3]


def test_missing_reference_is_both_reference_not_found_and_a_value_error():
    """ValueError is kept so existing callers that caught it still work."""
    from bmcpore.align import ReferenceNotFound

    with pytest.raises(ValueError, match="P0A1C7") as ei:
        conservation_table([("other|A", "ACDE")], "P0A1C7")
    assert isinstance(ei.value, ReferenceNotFound)
