"""The validation scripts under ``scripts/``: each is path-free, importable, and checked on toy data
whose answer is computable by hand, plus the committed alignment where a headline number is quoted."""
import importlib.util
import json
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from bmcpore.config import load_config
from bmcpore.fasta import read_fasta, write_fasta

from .conftest import CONFIGS, ROOT

SCRIPTS = ROOT / "scripts"
INPUTS = ROOT / "inputs" / "pdua"
CANONICAL = INPUTS / "aligned_muscle5.fasta"
LEGACY = INPUTS / "aligned_legacy_pseudomsa.fasta"
NAMES = ["validate_alignment", "check_pore_columns", "robustness_dedup", "build_example_subset"]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def pore():
    return _load("check_pore_columns")


@pytest.fixture(scope="module")
def dedup():
    return _load("robustness_dedup")


@pytest.fixture(scope="module")
def val():
    return _load("validate_alignment")


# ── all scripts ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", NAMES)
def test_script_is_path_free_and_has_help(name):
    text = (SCRIPTS / f"{name}.py").read_text()
    assert not re.search(r"/(Users|home|private|tmp|var)/", text), "hardcoded absolute path"
    r = subprocess.run([sys.executable, str(SCRIPTS / f"{name}.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "usage" in r.stdout.lower(), r.stderr


@pytest.mark.parametrize("name", NAMES)
def test_script_defaults_point_inside_the_repo(name):
    mod = _load(name)
    for attr in dir(mod):
        if attr.startswith("DEFAULT_") and isinstance(getattr(mod, attr), type(ROOT)):
            assert ROOT in getattr(mod, attr).parents, f"{name}.{attr} points outside the repository"


# ── check_pore_columns ────────────────────────────────────────────────────────

TOY = [
    ("P0A1C7 ref", "A-KS"),
    ("sp|Q1|X", "AGKS"),
    ("sp|Q2|X", "AGRS"),
    ("sp|Q3|X", "A-KG"),
    ("sp|Q4|X", "ACK-"),
]


def test_column_of_skips_reference_gaps(pore):
    assert [pore.column_of("A-KS", n) for n in (1, 2, 3)] == [0, 2, 3]   # residue 2 sits in column 2, not 1
    with pytest.raises(ValueError):
        pore.column_of("A-KS", 4)


def test_column_composition_counts_the_right_column_by_hand(pore):
    counts, ref_aa, col = pore.column_composition(TOY, "P0A1C7", 2)
    assert (ref_aa, col) == ("K", 2) and dict(counts) == {"K": 4, "R": 1}
    counts, ref_aa, col = pore.column_composition(TOY, "P0A1C7", 3)
    assert (ref_aa, col) == ("S", 3) and dict(counts) == {"S": 3, "G": 1, "-": 1}


def test_x_counts_as_no_residue_and_case_is_folded(pore):
    recs = [("P0A1C7 ref", "AK"), ("sp|Q1|X", "AX"), ("sp|Q2|X", "Ak"), ("sp|Q3|X", "A.")]
    counts, _, _ = pore.column_composition(recs, "P0A1C7", 2)
    assert dict(counts) == {"K": 2, "X": 1, ".": 1}          # the lower-case k joins the K
    text = pore.report(recs, "P0A1C7", [2])
    assert "residue here: 2/4 (50.0%)" in text                # X and . are not residues
    assert "gap" in text


def test_column_composition_finds_the_reference_strictly(pore):
    decoy = [("sp|XP0A1C7X|D", "AAAA"), *TOY[1:]]
    with pytest.raises(Exception, match="not found"):
        pore.column_composition(decoy, "P0A1C7", 2)


def test_report_percentages_are_over_all_sequences(pore):
    text = pore.report(TOY, "P0A1C7", [3])
    assert "own S: 3/5 (60.0%)" in text                 # S: 3 of 5 sequences, the gap row counts in the total
    assert "residue here: 4/5 (80.0%)" in text         # one gap in the column


def test_committed_canonical_alignment_numbers(pore):
    recs = read_fasta(CANONICAL)
    k37, ref_aa, _ = pore.column_composition(recs, "P0A1C7", 37)
    assert ref_aa == "K" and k37["K"] == 352 and round(100 * k37["K"] / len(recs), 1) == 32.5
    c40, ref_aa, _ = pore.column_composition(recs, "P0A1C7", 40)
    assert ref_aa == "S" and (c40["G"], c40["S"]) == (605, 311)
    assert c40.most_common(1)[0][0] == "G"


def test_legacy_pseudomsa_reproduces_the_figures_quoted_in_earlier_notes(pore):
    """28.3% K at 37; G 46.8% and S 23.4% at 40 come from the legacy alignment, not the canonical one."""
    recs = read_fasta(LEGACY)
    n = len(recs)
    k37, _, _ = pore.column_composition(recs, "P0A1C7", 37)
    c40, _, _ = pore.column_composition(recs, "P0A1C7", 40)
    assert round(100 * k37["K"] / n, 1) == 28.3
    assert round(100 * c40["G"] / n, 1) == 46.8 and round(100 * c40["S"] / n, 1) == 23.4


def test_the_docstring_does_not_misattribute_the_legacy_figures(pore):
    doc = " ".join(pore.__doc__.split())
    assert "legacy" in doc and "28.3%" in doc and "32.5%" in doc


def test_check_pore_columns_cli_runs_on_the_default_alignment():
    r = subprocess.run([sys.executable, str(SCRIPTS / "check_pore_columns.py")], capture_output=True, text=True,
                       cwd="/")
    assert r.returncode == 0, r.stderr
    assert "residue 37 (K)" in r.stdout and "residue 40 (S)" in r.stdout and "352/1082 (32.5%)" in r.stdout


# ── robustness_dedup: the clustering, by hand ─────────────────────────────────

def _recs(*seqs, ref=0):
    return [(("P0A1C7 ref" if i == ref else f"sp|Q{i}|X"), s) for i, s in enumerate(seqs)]


def test_identity_ignores_columns_where_either_sequence_has_a_gap(dedup):
    codes, _ = dedup.encode(_recs("AAAA", "AA--", "CCCC"))
    ident = dedup.identity_matrix(codes)
    assert ident[0, 1] == 1.0                    # compared over the two shared columns only
    assert ident[0, 2] == 0.0 and ident[1, 2] == 0.0
    assert np.allclose(ident, ident.T) and np.all(np.diag(ident) == 1.0)


def test_identity_of_sequences_with_no_overlap_is_zero_not_nan(dedup):
    codes, _ = dedup.encode(_recs("AA--", "--AA"))
    assert dedup.identity_matrix(codes)[0, 1] == 0.0


def test_greedy_threshold_is_inclusive_at_exactly_the_threshold(dedup):
    """s2 is exactly 90% identical to the reference; ``>= 0.90`` discards it, ``> 0.90`` would not."""
    recs = _recs("A" * 10, "A" * 10, "A" * 9 + "C", "C" * 10)
    codes, gap = dedup.encode(recs)
    ident = dedup.identity_matrix(codes)
    assert dedup.representatives(ident, gap, 0.90) == [0, 3]
    assert dedup.representatives(ident, gap, 0.91) == [0, 2, 3]
    assert dedup.representatives(ident, gap, 1.00) == [0, 2, 3]   # only the identical copy is dropped


def test_reference_is_always_kept_even_when_another_row_absorbs_it(dedup):
    recs = [("sp|Q1|X", "A" * 10), ("P0A1C7 ref", "A" * 10), ("sp|Q2|X", "C" * 10)]   # row 0 is visited first
    codes, gap = dedup.encode(recs)
    ident = dedup.identity_matrix(codes)
    assert dedup.representatives(ident, gap, 0.9) == [0, 2]                  # the reference was absorbed ...
    assert dedup.representatives(ident, gap, 0.9, keep=1) == [0, 1, 2]       # ... and is restored on request


def test_visit_order_is_fewest_gaps_first_and_ties_keep_file_order(dedup):
    recs = _recs("AA--", "AAAA", "AAAA", "A---", "AAAA")
    _, gap = dedup.encode(recs)
    assert list(dedup.visit_order(gap)) == [1, 2, 4, 0, 3]
    assert list(dedup.visit_order(gap, np.array([4, 3, 2, 1, 0]))) == [4, 2, 1, 0, 3]


def test_ranks_break_ties_to_the_lower_residue_number_and_skip_nan(dedup):
    mut = pd.Series({1: 0.5, 2: 0.9, 3: 0.5, 4: np.nan, 5: 0.1})
    assert dedup.ranks(mut) == {2: 1, 1: 2, 3: 3, 5: 4}


def test_pore_ratio_by_hand(dedup):
    mut = pd.Series({1: 0.2, 2: 0.4, 3: 0.6, 4: np.nan})
    pm, nm, r = dedup.pore_ratio(mut, [3])
    assert (pm, nm) == (0.6, pytest.approx(0.3)) and r == pytest.approx(2.0)


# ── robustness_dedup: the committed alignment's headline numbers ──────────────

@pytest.fixture(scope="module")
def analysis(dedup):
    cfg = load_config(CONFIGS / "pdua.yaml")
    recs = read_fasta(CANONICAL)
    return dedup.analyse(recs, "P0A1C7", [37, 40], thresholds=(0.90,), tie_orders=3)   # the K37/S40 pair the recorded ranks are for, not pore_positions


def test_full_set_ratio_and_pore_ranks(analysis):
    f = analysis["full"]
    assert round(f["ratio"], 3) == 2.272 and f["ranks"] == {37: 10, 40: 18}
    assert analysis["ref_row"] == 162 and analysis["n"] == 1082 and analysis["n_columns"] == 226


def test_dedup_at_90_percent_moves_the_headline_by_the_documented_amount(analysis):
    s, = analysis["series"]
    assert s["threshold"] == 0.90 and s["n_seqs"] == 312
    assert round(s["ratio"], 3) == 2.135 and abs(s["spearman"] - 0.987) < 0.001
    assert s["ranks"] == {37: 11, 40: 20}


def test_tie_order_sensitivity_brackets_and_is_seeded(dedup, analysis):
    t = analysis["series"][0]["tie"]
    assert t["n_orders"] == 3 and t["ratio"][0] <= t["ratio"][1]
    assert 2.0 < t["ratio"][0] and t["ratio"][1] < 2.3
    again = dedup.analyse(read_fasta(CANONICAL), "P0A1C7", [37, 40], thresholds=(0.90,), tie_orders=3)
    assert again["series"][0]["tie"] == t


def test_redundancy_profile_counts_partners_exactly(analysis):
    pr = analysis["profile"]
    assert pr["with_partner"][0.90] == 964 and pr["with_partner"][0.95] == 742
    assert pr["distinct_ungapped"] == 1081 and pr["representatives"][0.90] == 311


def test_report_prints_the_series_and_flags_thin_sets(dedup):
    cfg = load_config(CONFIGS / "pdua.yaml")
    res = dedup.analyse(read_fasta(CANONICAL), "P0A1C7", [37, 40], thresholds=(0.90, 0.70), tie_orders=0)
    text = dedup.format_report(res, [37, 40], cfg.conservation.min_sequences)
    assert "ratio 2.272" in text and "37 rank  10/94" in text
    thin = [ln for ln in text.splitlines() if ln.strip().startswith("0.70")]
    assert thin and "*" in thin[0]
    assert "Sensitivity" not in text            # --tie-orders 0 skips it


# ── validate_alignment: the measurements, by hand ─────────────────────────────

def _table(mut, gap=None, ref_aa=None, n_aa=None):
    n = len(mut)
    return pd.DataFrame({
        "ref_aa": ref_aa or ["A"] * n,
        "mutability": mut,
        "gap_fraction": gap if gap is not None else [0.0] * n,
        "n_aa_types": n_aa or [3] * n,
        "observed": [True] * n,
        "ref_standard": [True] * n,
    }, index=pd.RangeIndex(1, n + 1, name="residue_num"))


def test_jaccard_by_hand_and_empty_is_nan(val):
    assert val.jaccard({1, 2, 3}, {2, 3, 4}) == 0.5
    assert val.jaccard({1}, {1}) == 1.0 and val.jaccard({1}, {2}) == 0.0
    assert np.isnan(val.jaccard(set(), set()))


def test_admitted_is_inclusive_on_mutability_and_exclusive_on_gap(val):
    df = _table([0.19, 0.20, 0.21, 0.5], gap=[0.0, 0.0, 0.5, 0.49])
    assert val.admitted(df, 0.20, 0.5) == {2, 4}       # 0.20 in (>=); gap 0.5 out (<)


def test_top_n_applies_the_gap_filter_first(val):
    df = _table([0.9, 0.8, 0.7, 0.6], gap=[0.6, 0.0, 0.0, 0.0])
    assert val.top_n(df, 2, 0.5) == {2, 3}


def test_pore_split_and_compare_by_hand(val):
    df = _table([0.6, 0.2, 0.2, 0.2])
    assert val.pore_split(df, [1]) == (0.6, pytest.approx(0.2), pytest.approx(3.0))
    other = _table([0.4, 0.2, 0.4, 0.4], n_aa=[5, 5, 5, 5])
    c = val.compare(df, other)
    assert c["n_shared"] == 4 and c["delta_mutability"] == pytest.approx(0.05)
    assert c["delta_n_aa_types"] == 2.0 and c["mean_n_aa_types"] == 5.0
    assert -1 <= c["pearson"] <= 1 and -1 <= c["spearman"] <= 1


def test_compare_only_uses_shared_positions(val):
    a = _table([0.1, 0.2, 0.3, 0.4])
    b = _table([0.1, 0.2, 0.3])
    assert val.compare(a, b)["n_shared"] == 3


def test_report_jaccard_is_against_the_baseline_not_a_constant(val):
    cfg = load_config(CONFIGS / "pdua.yaml")
    up = _table([i / 100 for i in range(94)])
    down = _table([i / 100 for i in reversed(range(94))])
    tables = {"baseline": up, "reversed": down, "same": up.copy()}
    text = val.report(tables, {k: 94 for k in tables}, "baseline", cfg, 0.20)
    want = val.jaccard(val.pipeline_targets(up, cfg), val.pipeline_targets(down, cfg))
    assert want < 0.1
    row = next(ln for ln in text.splitlines() if ln.startswith("reversed"))
    assert row.rstrip().endswith(f"{want:.4f}")
    same = next(ln for ln in text.splitlines() if ln.startswith("same"))
    assert same.rstrip().endswith("1.0000")


def test_report_has_every_section_and_each_method(val):
    cfg = load_config(CONFIGS / "pdua.yaml")
    rng = np.random.default_rng(0)
    mk = lambda: _table(list(rng.random(94)))
    tables = {"baseline": mk(), "muscle-align": mk(), "clustalo": mk()}
    text = val.report(tables, {k: 100 for k in tables}, "baseline", cfg, 0.20)
    for needle in ("muscle-align", "clustalo", "baseline", "Threshold sweep", "top-N overlap", "Agreement BETWEEN",
                   "Pore positions [37, 38, 39, 40, 41]", "ref_aa agrees at 94/94", "admitted"):
        assert needle in text, needle


# ── validate_alignment: with a real aligner ───────────────────────────────────

needs_muscle = pytest.mark.skipif(shutil.which("muscle") is None, reason="muscle not on PATH")
needs_clustalo = pytest.mark.skipif(shutil.which("clustalo") is None, reason="clustalo not on PATH")


@pytest.fixture()
def subset(tmp_path):
    """The committed 50-sequence subset ungapped, and a right-padded 'pseudo' baseline of it."""
    aligned = read_fasta(ROOT / "examples" / "pdua_aligned_subset.fasta")
    raw = [(h, s.replace("-", "")) for h, s in aligned]
    width = max(len(s) for _, s in raw)
    write_fasta(tmp_path / "seqs.fasta", raw)
    write_fasta(tmp_path / "pseudo.fasta", [(h, s.ljust(width, "-")) for h, s in raw])
    return tmp_path


@needs_muscle
@needs_clustalo
def test_validate_alignment_end_to_end_with_real_aligners(val, subset, capsys):
    argv = ["--sequences", str(subset / "seqs.fasta"), "--baseline", str(subset / "pseudo.fasta"),
            "--workdir", str(subset / "work"), "--methods", "muscle-align", "muscle-super5", "clustalo"]
    assert val.main(argv) == 0
    out = capsys.readouterr().out
    for m in ("muscle-align", "muscle-super5", "clustalo"):
        assert f"[{m}] ran" in out
    assert "[muscle-align] ran muscle" in out and "(align)" in out.split("[muscle-super5]")[0]
    assert "(super5)" in out.split("[muscle-super5]")[1].split("[clustalo]")[0]
    assert "NOT controlled" not in out
    assert "Per method against the baseline" in out
    # second run reuses the aligner output rather than aligning again
    assert val.main(argv) == 0
    again = capsys.readouterr().out
    assert again.count("cached") == 3 and "ran muscle" not in again


@needs_muscle
def test_cache_is_not_reused_for_a_different_sequence_set(val, subset, capsys):
    argv = ["--sequences", str(subset / "seqs.fasta"), "--baseline", str(subset / "pseudo.fasta"),
            "--workdir", str(subset / "work"), "--methods", "muscle-align"]
    assert val.main(argv) == 0
    capsys.readouterr()
    recs = read_fasta(subset / "seqs.fasta")
    write_fasta(subset / "seqs2.fasta", recs[:-1])
    pseudo = read_fasta(subset / "pseudo.fasta")
    write_fasta(subset / "pseudo2.fasta", pseudo[:-1])
    assert val.main(["--sequences", str(subset / "seqs2.fasta"), "--baseline", str(subset / "pseudo2.fasta"),
                     "--workdir", str(subset / "work"), "--methods", "muscle-align"]) == 0
    out = capsys.readouterr().out
    assert "cached" not in out and "[muscle-align] ran" in out


@needs_muscle
def test_a_baseline_with_different_sequences_is_flagged_not_silently_compared(val, subset, capsys):
    write_fasta(subset / "other.fasta", read_fasta(subset / "pseudo.fasta")[:-1])
    val.main(["--sequences", str(subset / "seqs.fasta"), "--baseline", str(subset / "other.fasta"),
              "--workdir", str(subset / "work"), "--methods", "muscle-align"])
    assert "NOT controlled" in capsys.readouterr().out


def test_missing_tool_is_reported_and_exit_is_1_when_nothing_ran(val, subset, monkeypatch, capsys):
    monkeypatch.setattr(val, "detect_aligner", lambda prefs: None)
    rc = val.main(["--sequences", str(subset / "seqs.fasta"), "--baseline", str(subset / "pseudo.fasta"),
                   "--workdir", str(subset / "work"), "--methods", "muscle-align", "clustalo"])
    out = capsys.readouterr().out
    assert rc == 1 and "NOT RUN" in out and "not on PATH" in out and "no method ran" in out


# ── the docstring's numbers are the script's numbers ──────────────────────────

def test_robustness_docstring_tie_order_range_is_what_the_script_prints(dedup):
    """A figure in prose that no test touches is how a stale range got committed. Take the documented
    range from the docstring and require the 20-tie-order run at 90% to produce exactly it."""
    doc = " ".join(dedup.__doc__.split())
    m = re.search(r"inside the (\d\.\d{3})-(\d\.\d{3}) range here", doc)
    assert m, "the docstring no longer states the tie-order range"
    lo, hi = float(m.group(1)), float(m.group(2))
    res = dedup.analyse(read_fasta(CANONICAL), "P0A1C7", [37, 40], thresholds=(0.90,))   # defaults: 20 orders
    t = res["series"][0]["tie"]
    assert t["n_orders"] == 20
    assert (round(t["ratio"][0], 3), round(t["ratio"][1], 3)) == (lo, hi)
    text = dedup.format_report(res, [37, 40], 100)
    assert f"{lo:.3f}-{hi:.3f}" in text            # and it is what a reader sees printed
    stable = res["series"][0]["ratio"]
    assert lo <= stable <= hi


def test_robustness_docstring_exact_partner_percentages(dedup):
    doc = " ".join(dedup.__doc__.split())
    a = dedup.analyse(read_fasta(CANONICAL), "P0A1C7", [37, 40], thresholds=(0.90,), tie_orders=0)
    legacy = dedup.analyse(read_fasta(LEGACY), "P0A1C7", [37, 40], thresholds=(0.90,), tie_orders=0)
    n = a["n"]
    assert f"{100 * a['profile']['with_partner'][0.90] / n:.1f}%" in doc
    assert f"{100 * legacy['profile']['with_partner'][0.90] / n:.1f}%" in doc


# ── validate_alignment cache is keyed on the tool build and mode, not just the input ──

def _fake_aligner(val, monkeypatch, version):
    """Make ``run_method`` believe one aligner is installed, and count how often it actually aligns."""
    calls = []

    def fake_align(records, exe, workdir, allow_fallback, super5_above):
        calls.append(exe)
        width = max(len(sq) for _, sq in records)
        return [(h, sq.ljust(width, "-")) for h, sq in records], {"aligner_version": version, "mode": "align"}

    monkeypatch.setattr(val, "detect_aligner", lambda prefs: prefs[0])
    monkeypatch.setattr(val, "aligner_version", lambda name: version)
    monkeypatch.setattr(val, "align", fake_align)
    return calls


def test_an_unknown_aligner_version_is_never_served_as_cached(val, subset, monkeypatch):
    """'unknown' == 'unknown' forever, so a cache keyed on it cannot tell two builds apart."""
    calls = _fake_aligner(val, monkeypatch, "unknown")
    records = read_fasta(subset / "seqs.fasta")
    work = subset / "work"
    assert val.run_method("muscle-align", records, work)[1] == "ran unknown (align)"
    assert json.loads((work / "muscle-align.json").read_text())["aligner_version"] == "unknown"
    assert val.run_method("muscle-align", records, work)[1] == "ran unknown (align)"
    assert len(calls) == 2  # it really aligned again rather than reading the cached file


def test_a_known_aligner_version_is_served_as_cached(val, subset, monkeypatch):
    """Control for the test above: the unknown version is what blocks the cache, not the cache itself."""
    calls = _fake_aligner(val, monkeypatch, "muscle 5.3.osxarm64 []")
    records = read_fasta(subset / "seqs.fasta")
    work = subset / "work"
    assert val.run_method("muscle-align", records, work)[1] == "ran muscle 5.3.osxarm64 [] (align)"
    assert val.run_method("muscle-align", records, work)[1] == "cached"
    assert len(calls) == 1


@needs_muscle
def test_cache_is_not_reused_across_aligner_versions_or_modes(val, subset, capsys):
    import json
    argv = ["--sequences", str(subset / "seqs.fasta"), "--baseline", str(subset / "pseudo.fasta"),
            "--workdir", str(subset / "work"), "--methods", "muscle-align"]
    assert val.main(argv) == 0
    capsys.readouterr()
    stamp = subset / "work" / "muscle-align.json"
    original = json.loads(stamp.read_text())
    for field, other in (("aligner_version", "muscle 4.0.fake"), ("mode", "super5")):
        stamp.write_text(json.dumps({**original, field: other}))
        assert val.main(argv) == 0
        out = capsys.readouterr().out
        assert "cached" not in out and "[muscle-align] ran" in out, field
    assert val.main(argv) == 0
    assert "cached" in capsys.readouterr().out         # the freshly written stamp matches again
