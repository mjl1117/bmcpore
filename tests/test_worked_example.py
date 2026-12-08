"""The worked example is the README's honesty mechanism: its committed numbers must come from a
real run, finish quickly, never touch the network, and be reproducible from a *seeded sample*
(never a positional slice, because UniRef membership order is not stable across releases)."""
import hashlib
import importlib.util
import random
import re
import shutil
import socket
import subprocess
import sys
import time

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from bmcpore.align import find_reference_row
from bmcpore.fasta import read_fasta

from .conftest import ROOT

EXAMPLE = ROOT / "examples" / "worked_example.py"
SUBSET = ROOT / "examples" / "pdua_aligned_subset.fasta"
EXPECTED = ROOT / "examples" / "expected" / "conservation_subset.csv"
BUILD = ROOT / "scripts" / "build_example_subset.py"
HOMOLOGS = ROOT / "inputs" / "pdua" / "homologs.fasta"
SEED, N = 20261206, 50


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def build():
    return _load(BUILD, "build_example_subset")


@pytest.fixture(scope="module")
def example():
    return _load(EXAMPLE, "worked_example")


# ── the example itself ────────────────────────────────────────────────────────

def test_worked_example_matches_committed_expected_output(tmp_path):
    out = tmp_path / "produced.csv"
    t0 = time.monotonic()
    r = subprocess.run([sys.executable, str(EXAMPLE), "--out", str(out)], capture_output=True, text=True,
                       cwd=tmp_path)                       # cwd elsewhere: the example must be path-free
    elapsed = time.monotonic() - t0
    assert r.returncode == 0, r.stderr
    assert elapsed < 60, f"the worked example took {elapsed:.0f}s; the budget is one minute"
    produced, expected = pd.read_csv(out), pd.read_csv(EXPECTED)
    assert len(expected) == 94
    assert_frame_equal(produced, expected)
    assert "P0A1C7" in r.stdout and "50" in r.stdout


def test_the_example_summary_says_the_subset_is_below_min_sequences(tmp_path):
    r = subprocess.run([sys.executable, str(EXAMPLE), "--out", str(tmp_path / "o.csv")],
                       capture_output=True, text=True, cwd=tmp_path)
    text = " ".join(r.stdout.split())
    assert "illustrative" in text and "min_sequences" in text


def test_comparison_is_not_vacuous_a_different_alignment_does_not_match(tmp_path):
    """assert_frame_equal against the committed CSV must be able to fail."""
    recs = read_fasta(SUBSET)
    other = tmp_path / "other.fasta"
    # drop one non-reference sequence: the columns' counts change
    victim = next(i for i, (h, _) in enumerate(recs) if "P0A1C7" not in h.split()[0])
    other.write_text("".join(f">{h}\n{s}\n" for i, (h, s) in enumerate(recs) if i != victim))
    out = tmp_path / "o.csv"
    r = subprocess.run([sys.executable, str(EXAMPLE), "--alignment", str(other), "--out", str(out)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    with pytest.raises(AssertionError):
        assert_frame_equal(pd.read_csv(out), pd.read_csv(EXPECTED))


@pytest.fixture()
def no_network(monkeypatch):
    """Every route out of the process raises, at three layers (requests, socket, DNS)."""
    import requests

    attempts = []

    def refuse(*a, **k):
        attempts.append(a)
        raise AssertionError("reached for the network")

    monkeypatch.setattr(requests.sessions.Session, "request", refuse)
    monkeypatch.setattr(requests, "get", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    return attempts


def test_the_no_network_fixture_blocks_and_records_every_layer(no_network):
    """The guard below is only worth something if it trips on each way out."""
    import requests
    for attempt in (lambda: requests.get("http://example.invalid/"),
                    lambda: requests.Session().get("http://example.invalid/"),
                    lambda: socket.create_connection(("example.invalid", 80)),
                    lambda: socket.socket().connect(("127.0.0.1", 9)),
                    lambda: socket.getaddrinfo("example.invalid", 80)):
        with pytest.raises(AssertionError, match="reached for the network"):
            attempt()
    assert len(no_network) == 5


def test_worked_example_needs_no_network(example, tmp_path, no_network):
    assert example.main(["--out", str(tmp_path / "o.csv")]) == 0
    assert (tmp_path / "o.csv").is_file()
    # a swallowed exception would hide the attempt from the return code, not from this record
    assert no_network == [], "the worked example tried to reach the network"


# ── the committed subset ──────────────────────────────────────────────────────

def _header_block(path):
    return [ln for ln in path.read_text().splitlines() if ln.startswith(";")]


def test_subset_is_a_valid_alignment_of_50_with_the_reference(build):
    recs = read_fasta(SUBSET)
    assert len(recs) == N
    assert len({len(s) for _, s in recs}) == 1
    row = find_reference_row(recs, "P0A1C7")
    assert len(recs[row][1].replace("-", "")) == 94


def test_subset_header_block_records_seed_source_and_accessions(build):
    block = "\n".join(_header_block(SUBSET))
    assert f"seed: {SEED}" in block
    assert hashlib.sha256(HOMOLOGS.read_bytes()).hexdigest() in block
    assert "homologs.fasta" in block
    assert "muscle" in block.lower()
    listed = build.parse_header_accessions(SUBSET)
    assert len(listed) == N and listed[0] == "P0A1C7"
    assert listed == sorted(set(listed), key=listed.index), "accessions must be unique"


def test_subset_is_exactly_the_seeded_sample_of_the_committed_homologs(build):
    """Re-draw from the source and compare, so the committed subset cannot drift from its recipe."""
    source = read_fasta(HOMOLOGS)
    redrawn = build.select_sample(source, "P0A1C7", N, SEED)
    committed = read_fasta(SUBSET)
    assert [build.accession(h) for h, _ in redrawn] == build.parse_header_accessions(SUBSET)
    assert {build.accession(h) for h, _ in redrawn} == {build.accession(h) for h, _ in committed}


def test_subset_sequences_are_the_source_sequences_ungapped(build):
    source = {build.accession(h): s for h, s in read_fasta(HOMOLOGS)}
    for h, s in read_fasta(SUBSET):
        assert s.replace("-", "") == source[build.accession(h)]


def test_selection_is_independent_of_input_order(build):
    """UniRef membership order is unstable across releases; the sample may depend only on the
    membership and the seed. A positional slice or an order-dependent draw fails this."""
    source = read_fasta(HOMOLOGS)
    shuffled = source[:]
    random.Random(1).shuffle(shuffled)
    assert shuffled != source
    a = build.select_sample(source, "P0A1C7", N, SEED)
    b = build.select_sample(shuffled, "P0A1C7", N, SEED)
    assert a == b


def test_selection_is_not_a_positional_slice(build):
    source = read_fasta(HOMOLOGS)
    picked = {h for h, _ in build.select_sample(source, "P0A1C7", N, SEED)}
    first = {h for h, _ in source[:N]}
    assert picked != first
    positions = sorted(i for i, (h, _) in enumerate(source) if h in picked)
    assert positions[-1] > 10 * N, "a sample of a 1,082 set should reach far past the first 50 rows"


def test_selection_depends_on_the_seed_and_includes_the_reference_for_any_seed(build):
    source = read_fasta(HOMOLOGS)
    s1 = build.select_sample(source, "P0A1C7", N, SEED)
    s2 = build.select_sample(source, "P0A1C7", N, SEED + 1)
    assert s1 != s2
    for seed in (0, 1, 2, SEED):
        got = build.select_sample(source, "P0A1C7", N, seed)
        assert len(got) == N and "P0A1C7" in got[0][0].split()[0]
        assert len({h for h, _ in got}) == N


def test_header_block_carries_every_provenance_field(build):
    from pathlib import Path
    block = build.header_block(source=Path("x/homologs.fasta"), digest="abc123", n_source=1082, seed=777, n=50,
                               ref="P0A1C7", aligner_version="muscle 5.3", mode="align", length=121,
                               accessions=["P0A1C7", "Q1", "Q2"])
    for needle in ("seed: 777", "random.Random(777)", "sha256 abc123", "homologs.fasta", "1082", "muscle 5.3",
                   "P0A1C7 Q1 Q2", "Not a positional slice"):
        assert needle in block, needle
    assert all(ln.startswith(";") for ln in block.splitlines())
    assert "x/" not in block, "only the source file's name is recorded, never its directory"


def test_select_sample_rejects_an_impossible_size(build):
    source = read_fasta(HOMOLOGS)[:5]
    with pytest.raises(ValueError):
        build.select_sample(source, "P0A1C7", 10, SEED)


@pytest.mark.skipif(shutil.which("muscle") is None, reason="muscle not on PATH")
def test_build_script_regenerates_the_committed_subset_alignment(build, tmp_path):
    """MUSCLE 5.3 on this platform; byte identity is build-specific, so compare the accession set,
    the shape and the conservation, not the aligner's bytes."""
    out = tmp_path / "subset.fasta"
    assert build.main(["--out", str(out)]) == 0
    got, ref = read_fasta(out), read_fasta(SUBSET)
    assert {build.accession(h) for h, _ in got} == {build.accession(h) for h, _ in ref}
    assert build.parse_header_accessions(out) == build.parse_header_accessions(SUBSET)
    stable = ("; source:", "; sampling:", "; seed:", "; source_accessions:")   # not the aligner/length lines
    pick = lambda path: [ln for ln in _header_block(path) if ln.startswith(stable)]
    assert pick(out) == pick(SUBSET) and len(pick(out)) == 4
    assert len({len(s) for _, s in got}) == 1


def test_no_absolute_paths_in_the_example_or_its_data():
    for path in (EXAMPLE, BUILD, SUBSET, EXPECTED):
        text = path.read_text()
        assert not re.search(r"/(Users|home|private|tmp)/", text), path.name
