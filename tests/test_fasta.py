"""FASTA helpers: parsing is strict because a silently dropped record reorders everything downstream."""
import pytest

from bmcpore.fasta import parse_fasta, read_fasta, write_fasta


def test_parse_joins_wrapped_lines_and_keeps_full_header():
    text = ">sp|P0A1C7|PDUA_SALTY Shell protein OS=X\nACDE\nFGHI\n>other\nKLMN\n"
    assert parse_fasta(text) == [
        ("sp|P0A1C7|PDUA_SALTY Shell protein OS=X", "ACDEFGHI"),
        ("other", "KLMN"),
    ]


def test_parse_skips_semicolon_comments_and_blank_lines():
    text = "; a comment\n\n>A\nAC\n\nDE\n"
    assert parse_fasta(text) == [("A", "ACDE")]


def test_parse_tolerates_crlf():
    assert parse_fasta(">A\r\nAC\r\nDE\r\n") == [("A", "ACDE")]


def test_parse_rejects_sequence_before_first_header():
    with pytest.raises(ValueError, match="before the first header"):
        parse_fasta("ACDE\n>A\nAC\n")


def test_parse_rejects_empty_record():
    with pytest.raises(ValueError, match="'B'.*no sequence"):
        parse_fasta(">A\nAC\n>B\n>C\nDE\n")


def test_parse_of_nothing_is_an_empty_list():
    assert parse_fasta("") == []
    assert parse_fasta("\n\n") == []


def test_write_then_read_round_trips_and_wraps_at_80(tmp_path):
    recs = [("h1 desc", "A" * 200), ("h2", "CD")]
    path = tmp_path / "x.fasta"
    write_fasta(path, recs)
    lines = path.read_text().splitlines()
    assert lines[0] == ">h1 desc"
    assert [len(x) for x in lines[1:4]] == [80, 80, 40]
    assert read_fasta(path) == recs


def test_write_rejects_header_with_newline_and_leaves_no_file(tmp_path):
    path = tmp_path / "x.fasta"
    with pytest.raises(ValueError, match="newline"):
        write_fasta(path, [("bad\nheader", "AC")])
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_write_is_atomic_on_failure_and_keeps_previous_file(tmp_path):
    path = tmp_path / "x.fasta"
    write_fasta(path, [("old", "AAAA")])
    with pytest.raises(ValueError):
        write_fasta(path, [("ok", "CC"), ("bad\n", "DD")])
    assert read_fasta(path) == [("old", "AAAA")]
