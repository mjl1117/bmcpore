"""UniProt fetch. Everything here is offline: ``requests.get`` is replaced by a fake.

Network-marked tests at the bottom hit the real service and are deselected by default.
"""
import pytest
import requests

from bmcpore import uniprot
from bmcpore.uniprot import (
    FetchError,
    fetch_cluster_members,
    fetch_reference,
    filter_homologs,
)

PDUA_FASTA = (
    ">sp|P0A1C7|PDUA_SALTY Bacterial microcompartment shell protein PduA OS=Salmonella\n"
    "MQQEALGMVETKGLTAAIEAADAMVKSANVMLVGYEKIGSGLVTVIVRGDVGAVKAATDAGAAAARNVGEVKAV\n"
    "HVIPRPHTDVEAILPKGISQ\n"
)


class FakeResp:
    """Just enough of requests.Response for uniprot._stream."""

    def __init__(self, status=200, chunks=(), fail_after=None, headers=None):
        self.status_code = status
        self.headers = headers or {}
        self._chunks = list(chunks)
        self._fail_after = fail_after
        self.closed = False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} Client Error", response=self)

    def iter_content(self, chunk_size=1, decode_unicode=False):
        for i, c in enumerate(self._chunks):
            if self._fail_after is not None and i == self._fail_after:
                raise requests.exceptions.ChunkedEncodingError("connection broken")
            yield c

    def close(self):
        self.closed = True


@pytest.fixture
def fake_get(monkeypatch):
    """Install a fake requests.get; the returned list records every call."""
    calls = []

    def install(resp=None, exc=None):
        def _get(url, **kw):
            calls.append((url, kw))
            if exc is not None:
                raise exc
            return resp

        monkeypatch.setattr(uniprot.requests, "get", _get)
        return calls

    return install


# ── Review Focus 1: an empty result must never become an empty file ────────────

def test_empty_cluster_raises_rather_than_writing_empty_fasta(monkeypatch):
    monkeypatch.setattr(uniprot, "_stream", lambda *a, **k: iter([]))
    with pytest.raises(FetchError, match="returned 0 sequences") as ei:
        fetch_cluster_members("UniRef50_NOPE", exclude="X", max_seqs=None)
    assert "UniRef50_NOPE" in str(ei.value)


def test_whitespace_only_cluster_body_is_also_empty(monkeypatch):
    monkeypatch.setattr(uniprot, "_stream", lambda *a, **k: iter(["\n\n"]))
    with pytest.raises(FetchError, match="returned 0 sequences"):
        fetch_cluster_members("UniRef50_NOPE", exclude="X", max_seqs=None)


def test_404_accession_raises_fetcherror(fake_get):
    fake_get(FakeResp(status=404))
    with pytest.raises(FetchError, match="404") as ei:
        fetch_reference("NOTANACCESSION")
    assert "NOTANACCESSION" in str(ei.value)
    assert isinstance(ei.value.__cause__, requests.HTTPError)


def test_connection_error_is_wrapped_and_names_the_accession(fake_get):
    fake_get(exc=requests.ConnectionError("dns failure"))
    with pytest.raises(FetchError, match="P0A1C7.*dns failure"):
        fetch_reference("P0A1C7")


def test_timeout_is_wrapped(fake_get):
    fake_get(exc=requests.Timeout("slow"))
    with pytest.raises(FetchError, match="P0A1C7"):
        fetch_reference("P0A1C7")


def test_failure_mid_stream_is_wrapped_not_truncated_silently(fake_get):
    fake_get(FakeResp(chunks=[b">A\nAC\n", b">B\nDE\n"], fail_after=1))
    with pytest.raises(FetchError, match="UniRef50_X.*connection broken"):
        fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=None)


def test_http_500_on_cluster_names_cluster_and_status(fake_get):
    fake_get(FakeResp(status=500))
    with pytest.raises(FetchError, match="UniRef50_X.*500"):
        fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=None)


def test_empty_reference_body_raises(fake_get):
    fake_get(FakeResp(chunks=[b""]))
    with pytest.raises(FetchError, match="P0A1C7.*no sequence"):
        fetch_reference("P0A1C7")


def test_reference_entry_with_a_different_accession_is_refused(fake_get):
    """A merged/redirected entry would hand back another protein under this accession."""
    fake_get(FakeResp(chunks=[PDUA_FASTA.replace("P0A1C7", "Q99999").encode()]))
    with pytest.raises(FetchError, match="expected.*P0A1C7"):
        fetch_reference("P0A1C7")


# ── happy paths ───────────────────────────────────────────────────────────────

def test_fetch_reference_parses_header_and_joins_lines(fake_get):
    calls = fake_get(FakeResp(chunks=[PDUA_FASTA.encode()]))
    header, seq = fetch_reference("P0A1C7")
    assert header.startswith("sp|P0A1C7|PDUA_SALTY")
    assert len(seq) == 94
    assert calls[0][0] == "https://rest.uniprot.org/uniprotkb/P0A1C7.fasta"


def test_cluster_query_excludes_reference_and_uses_the_matching_cluster_field(fake_get):
    calls = fake_get(FakeResp(chunks=[b">tr|A1|A1_X\nACDE\n"]))
    fetch_cluster_members("UniRef50_P0A1C7", exclude="P0A1C7", max_seqs=None)
    url, kw = calls[0]
    assert url == "https://rest.uniprot.org/uniprotkb/stream"
    assert kw["params"]["query"] == "(uniref_cluster_50:UniRef50_P0A1C7) NOT (accession:P0A1C7)"
    assert kw["params"]["format"] == "fasta"
    assert kw["stream"] is True


def test_uniref90_cluster_uses_the_90_field(fake_get):
    calls = fake_get(FakeResp(chunks=[b">A\nAC\n"]))
    fetch_cluster_members("UniRef90_P0A1C7", exclude="P0A1C7", max_seqs=None)
    assert "uniref_cluster_90:UniRef90_P0A1C7" in calls[0][1]["params"]["query"]


def test_max_seqs_caps_the_result(fake_get):
    fake_get(FakeResp(chunks=[b">A\nAC\n>B\nDE\n>C\nFG\n"]))
    out = fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=2)
    assert [h for h, _ in out] == ["A", "B"]


@pytest.mark.parametrize("bad", [0, -1])
def test_non_positive_max_seqs_is_rejected_rather_than_returning_an_empty_list(fake_get, bad):
    calls = fake_get(FakeResp(chunks=[b">A\nAC\n"]))
    with pytest.raises(ValueError, match="max_seqs"):
        fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=bad)
    assert calls == []


def test_records_survive_chunk_boundaries_inside_a_multibyte_character(fake_get):
    body = ">A desc é\nACDE\n>B\nFGHI\n".encode("utf-8")
    cut = body.index("é".encode()) + 1  # splits the 2-byte character
    fake_get(FakeResp(chunks=[body[:cut], body[cut:]]))
    out = fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=None)
    assert out == [("A desc é", "ACDE"), ("B", "FGHI")]


# ── provenance: what was asked and which UniProt release answered ─────────────

def test_cluster_fetch_reports_release_and_resolved_query_through_info(fake_get):
    fake_get(FakeResp(chunks=[b">A\nAC\n"], headers={"X-UniProt-Release": "2026_04"}))
    info = {}
    fetch_cluster_members("UniRef50_P0A1C7", exclude="P0A1C7", max_seqs=None, info=info)
    assert info["release"] == "2026_04"
    assert info["query"] == "(uniref_cluster_50:UniRef50_P0A1C7) NOT (accession:P0A1C7)"
    assert info["n_raw_hits"] == 1


def test_info_raw_hit_count_is_taken_before_the_max_seqs_cap(fake_get):
    fake_get(FakeResp(chunks=[b">A\nAC\n>B\nDE\n>C\nFG\n"], headers={"X-UniProt-Release": "2026_04"}))
    info = {}
    out = fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=2, info=info)
    assert len(out) == 2 and info["n_raw_hits"] == 3


def test_missing_release_header_is_recorded_as_none_not_guessed(fake_get):
    fake_get(FakeResp(chunks=[b">A\nAC\n"]))
    info = {}
    fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=None, info=info)
    assert info["release"] is None


def test_info_is_optional(fake_get):
    fake_get(FakeResp(chunks=[b">A\nAC\n"]))
    assert fetch_cluster_members("UniRef50_X", exclude="Z", max_seqs=None) == [("A", "AC")]


# ── input validation: identifiers go into a URL / query ───────────────────────

@pytest.mark.parametrize("bad", ["", "P0A1C7/../x", "P0A1C7 OR x", "P0A1C7&format=json", "a b"])
def test_bad_accession_is_rejected_before_any_request(fake_get, bad):
    calls = fake_get(FakeResp())
    with pytest.raises(ValueError, match="accession"):
        fetch_reference(bad)
    assert calls == []


@pytest.mark.parametrize("bad", ["UniRef50", "P0A1C7", "UniRef70_P0A1C7", "UniRef50_P0A1C7) OR (x"])
def test_bad_cluster_id_is_rejected_before_any_request(fake_get, bad):
    calls = fake_get(FakeResp())
    with pytest.raises(ValueError, match="cluster"):
        fetch_cluster_members(bad, exclude="Z", max_seqs=None)
    assert calls == []


@pytest.mark.parametrize("bad", ["Z OR x", "a)(b"])
def test_bad_exclude_is_rejected_before_any_request(fake_get, bad):
    calls = fake_get(FakeResp())
    with pytest.raises(ValueError, match="accession"):
        fetch_cluster_members("UniRef50_X", exclude=bad, max_seqs=None)
    assert calls == []


# ── no contact address, ever ──────────────────────────────────────────────────

def test_user_agent_is_a_generic_client_name_with_no_address(fake_get):
    calls = fake_get(FakeResp(chunks=[PDUA_FASTA.encode()]))
    fetch_reference("P0A1C7")
    ua = calls[0][1]["headers"]["User-Agent"]
    assert ua == uniprot.USER_AGENT
    assert ua.startswith("bmcpore")
    assert "@" not in ua and "mailto" not in ua.lower()


# ── length filter + exact dedup (ported from the notebook, cells 8-9) ──────────

def _rec(name, n, ch="A"):
    return (name, ch * n)


def test_length_filter_bounds_are_int_truncated_and_inclusive():
    # ref_len 94 -> int(56.4)=56 .. int(150.4)=150, as in the notebook
    recs = [_rec("l55", 55), _rec("l56", 56, "C"), _rec("l150", 150, "D"), _rec("l151", 151, "E")]
    kept = filter_homologs(recs, ref_len=94)
    assert [h for h, _ in kept] == ["l56", "l150"]


def test_dedup_is_exact_and_case_insensitive_and_keeps_the_first():
    recs = [("first", "A" * 90), ("second", "a" * 90), ("third", "A" * 89 + "C")]
    kept = filter_homologs(recs, ref_len=94)
    assert [h for h, _ in kept] == ["first", "third"]


def test_filter_removing_everything_raises_instead_of_returning_empty():
    with pytest.raises(FetchError, match="2 homologs.*length filter"):
        filter_homologs([_rec("a", 10), _rec("b", 500)], ref_len=94)


# ── network (deselected by default; run with: pytest -m network) ──────────────

@pytest.mark.network
def test_fetch_reference_returns_94_residues_for_pdua():
    _, seq = fetch_reference("P0A1C7")
    assert len(seq) == 94


@pytest.mark.network
def test_real_404_raises_fetcherror_naming_the_status():
    """A well-formed accession that does not exist: UniProt answers 404."""
    with pytest.raises(FetchError, match=r"Q00000.*HTTP 404"):
        fetch_reference("Q00000")


@pytest.mark.network
def test_real_malformed_accession_is_a_400_not_a_404():
    """UniProt rejects a malformed accession with 400; the brief's example 'NOTANACCESSION' is one."""
    with pytest.raises(FetchError, match=r"NOTANACCESSION.*HTTP 400"):
        fetch_reference("NOTANACCESSION")


@pytest.mark.network
def test_real_cluster_members_exclude_the_reference_and_respect_the_cap():
    recs = fetch_cluster_members("UniRef50_P0A1C7", exclude="P0A1C7", max_seqs=5)
    assert len(recs) == 5
    assert all("|P0A1C7|" not in h for h, _ in recs)
    assert all(seq and set(seq) <= set("ACDEFGHIKLMNPQRSTVWYXBZUO") for _, seq in recs)


@pytest.mark.network
def test_real_empty_cluster_raises_the_zero_sequences_error_not_a_transport_error():
    with pytest.raises(FetchError, match="returned 0 sequences"):
        fetch_cluster_members("UniRef50_Q00000", exclude="P0A1C7", max_seqs=None)
