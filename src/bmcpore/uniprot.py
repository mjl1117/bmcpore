"""Fetch the reference protein and its UniRef cluster members from UniProt.

Ported from ``PduA_Conservation_Analysis.ipynb`` (cells 5-9). Every failure
(transport, HTTP status, empty result) is raised as :class:`FetchError`: an
empty FASTA written to disk looks like a successful stage and only fails much
later.

Requests identify themselves as the generic client ``bmcpore``. No contact
address is configured or read from the environment.
"""
from __future__ import annotations

import codecs
import re
from collections.abc import Iterator

import requests

from bmcpore import __version__
from bmcpore.fasta import Record, parse_fasta

UNIPROT_BASE = "https://rest.uniprot.org"
USER_AGENT = f"bmcpore/{__version__}"
LEN_LOW_FACTOR = 0.60
LEN_HIGH_FACTOR = 1.60

_TIMEOUT = (10, 120)  # (connect, read) seconds
_ACCESSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_CLUSTER = re.compile(r"^UniRef(50|90|100)_[A-Za-z0-9][A-Za-z0-9_.-]*$")


class FetchError(RuntimeError):
    """A UniProt request failed or returned nothing usable."""


def _check_accession(value: str, what: str = "accession") -> str:
    if not isinstance(value, str) or not _ACCESSION.match(value):
        raise ValueError(f"invalid {what} {value!r}: expected letters, digits, '_', '.', '-'")
    return value


def _stream(
    url: str, params: dict | None = None, what: str = "request", info: dict | None = None
) -> Iterator[str]:
    """Yield decoded text chunks from ``url``.

    ``what`` names the thing being fetched for error messages. If ``info`` is
    given, ``info["release"]`` is set to the ``X-UniProt-Release`` response
    header (``None`` if absent). Transport errors
    and HTTP errors (including failures part-way through the body) are raised as
    :class:`FetchError` with the original exception as ``__cause__``.
    """
    try:
        resp = requests.get(
            url,
            params=params,
            timeout=_TIMEOUT,
            stream=True,
            headers={"User-Agent": USER_AGENT},
        )
    except requests.RequestException as exc:
        raise FetchError(f"{what}: request failed ({exc})") from exc
    try:
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            raise FetchError(f"{what}: HTTP {resp.status_code} from {url}") from exc
        if info is not None:
            info["release"] = resp.headers.get("X-UniProt-Release")
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        try:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    yield decoder.decode(chunk)
        except requests.RequestException as exc:
            raise FetchError(f"{what}: stream interrupted ({exc})") from exc
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail
    finally:
        resp.close()


def fetch_reference(accession: str) -> Record:
    """Fetch one UniProtKB entry and return ``(header, sequence)``.

    Raises :class:`FetchError` on transport/HTTP failure, an empty body, or an
    entry whose header does not carry ``accession`` (a merged or redirected
    entry would otherwise be silently substituted). ``ValueError`` for a
    malformed accession.
    """
    _check_accession(accession)
    what = f"UniProt entry {accession}"
    text = "".join(_stream(f"{UNIPROT_BASE}/uniprotkb/{accession}.fasta", what=what))
    records = parse_fasta(text)
    if not records:
        raise FetchError(f"{what}: response contained no sequence")
    header, seq = records[0]
    if accession not in header.split()[0].split("|"):
        raise FetchError(f"{what}: expected accession {accession} but received {header!r}")
    return header, seq


def fetch_cluster_members(
    cluster_id: str, exclude: str, max_seqs: int | None, info: dict | None = None
) -> list[Record]:
    """Fetch the UniProtKB members of a UniRef cluster, minus ``exclude``.

    ``max_seqs`` truncates the result (``None`` = no cap). If ``info`` is given
    it is filled with provenance: ``release`` (UniProt release, or ``None``),
    ``query`` (the resolved query string) and ``n_raw_hits`` (before the cap). Raises
    :class:`FetchError` when the cluster yields zero sequences, never ``[]``.
    ``ValueError`` for a malformed cluster id or accession, or ``max_seqs < 1``.
    """
    m = _CLUSTER.match(cluster_id) if isinstance(cluster_id, str) else None
    if not m:
        raise ValueError(f"invalid UniRef cluster id {cluster_id!r}: expected UniRef50_/UniRef90_/UniRef100_<id>")
    _check_accession(exclude)
    if max_seqs is not None and max_seqs < 1:
        raise ValueError(f"max_seqs must be a positive integer or None, got {max_seqs}")
    identity = m.group(1)
    params = {
        "query": f"(uniref_cluster_{identity}:{cluster_id}) NOT (accession:{exclude})",
        "format": "fasta",
        "compressed": "false",
    }
    what = f"UniRef cluster {cluster_id}"
    stream_info: dict = {}
    text = "".join(_stream(f"{UNIPROT_BASE}/uniprotkb/stream", params=params, what=what, info=stream_info))
    records = parse_fasta(text)
    if not records:
        raise FetchError(f"{what}: query returned 0 sequences (excluding {exclude})")
    if info is not None:
        info.update(release=stream_info.get("release"), query=params["query"], n_raw_hits=len(records))
    if max_seqs is not None:
        records = records[:max_seqs]
    return records


def filter_homologs(records: list[Record], ref_len: int) -> list[Record]:
    """Apply the notebook's length window and exact-sequence dedup.

    Keeps sequences of ``int(0.60*ref_len)`` to ``int(1.60*ref_len)`` residues
    (inclusive), then drops exact duplicates (case-insensitive), keeping the
    first. Raises :class:`FetchError` if nothing survives. As in the notebook,
    the reference is not in the dedup set, so a homolog identical to it is kept.
    """
    lo, hi = int(ref_len * LEN_LOW_FACTOR), int(ref_len * LEN_HIGH_FACTOR)
    in_window = [r for r in records if lo <= len(r[1]) <= hi]
    seen: set[str] = set()
    kept: list[Record] = []
    for header, seq in in_window:
        key = seq.upper()
        if key not in seen:
            seen.add(key)
            kept.append((header, seq))
    if not kept:
        raise FetchError(
            f"all {len(records)} homologs were removed by the length filter ({lo}-{hi} aa) and dedup"
        )
    return kept
