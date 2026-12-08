"""scripts/verify_conservation.py proves the port matches the notebook, and only that.

The committed CSV was computed from the legacy pseudo-MSA, so comparing it with the
MUSCLE alignment is meaningless and the script must refuse rather than report a confusing FAIL.
"""
import hashlib
import importlib.util
import shutil
import subprocess

import pytest

from .conftest import ROOT

SCRIPT = ROOT / "scripts" / "verify_conservation.py"
INPUTS = ROOT / "inputs" / "pdua"


@pytest.fixture(scope="module")
def vc():
    spec = importlib.util.spec_from_file_location("verify_conservation", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_help_text_names_the_legacy_file_and_says_what_the_bar_proves(vc):
    doc = " ".join(vc.__doc__.split())
    assert "aligned_legacy_pseudomsa.fasta" in doc
    assert "aligned_muscle5.fasta" in doc and "refuse" in doc.lower()
    assert "not" in doc and "right numbers" in doc


def test_refuses_the_committed_muscle_alignment(vc, tmp_path, capsys):
    csv = tmp_path / "scores.csv"
    csv.write_text("residue_num\n1\n")
    rc = vc.main([str(INPUTS / "aligned_muscle5.fasta"), str(csv), "P0A1C7"])
    out = capsys.readouterr().out
    assert rc == 2
    assert "pseudo-MSA" in out and "aligned_legacy_pseudomsa.fasta" in out
    assert "meaningless" in out
    assert "sequences:" not in out  # refused before any computation


def test_refuses_a_renamed_copy_of_the_muscle_alignment_by_content(vc, tmp_path, capsys):
    copy = tmp_path / "totally_innocent_name.fasta"
    shutil.copyfile(INPUTS / "aligned_muscle5.fasta", copy)
    csv = tmp_path / "scores.csv"
    csv.write_text("residue_num\n1\n")
    assert vc.main([str(copy), str(csv), "P0A1C7"]) == 2
    assert "meaningless" in capsys.readouterr().out


def test_refuses_by_filename_even_for_other_content(vc, tmp_path, capsys):
    f = tmp_path / "my_muscle5_run.fasta"
    f.write_text(">P0A1C7\nAC\n>B\nAD\n")
    csv = tmp_path / "scores.csv"
    csv.write_text("residue_num\n1\n")
    assert vc.main([str(f), str(csv), "P0A1C7"]) == 2


def test_does_not_refuse_the_legacy_file(vc, tmp_path, capsys):
    csv = tmp_path / "scores.csv"
    csv.write_text("residue_num\n1\n")
    try:
        vc.main([str(INPUTS / "aligned_legacy_pseudomsa.fasta"), str(csv), "P0A1C7"])
    except Exception:
        pass  # the bogus CSV may make the comparison itself fail; only the refusal matters here
    assert "meaningless" not in capsys.readouterr().out


def test_legacy_file_hash_is_the_notebooks_original():
    h = hashlib.sha256((INPUTS / "aligned_legacy_pseudomsa.fasta").read_bytes()).hexdigest()
    assert h == "e9a2605bfd8f57d659b60474a0c34b9f045ec18d3e4e3c1caad98cd094f9c954"


# ── gitignore: committed inputs are allowed one level down, nothing else ──────

def _ignored(path):
    r = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
    assert r.returncode in (0, 1), "git check-ignore failed"
    return r.returncode == 0


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_gitignore_allows_the_committed_inputs_and_blocks_strays():
    for ok in ("homologs.fasta", "aligned_muscle5.fasta", "aligned_legacy_pseudomsa.fasta"):
        assert not _ignored(f"inputs/pdua/{ok}"), ok
    assert not _ignored("inputs/pduj/anything.fasta")
    for bad in ("inputs/stray.fasta", "inputs/pdua/deeper/stray.fasta", "src/stray.fasta",
                "tests/stray.fasta", "scratch/stray.fasta", "out/pdua/homologs.fasta"):
        assert _ignored(bad), bad


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_gitignore_keeps_figures_out():
    """The "Unpublished results" block promises figures stay out; this is the mechanism behind it.

    A plot saved to the repo root or to figures/ is not under out/ or results/, so it needs its own
    patterns, and *.pdb does not cover *.pdf.
    """
    for bad in ("figures/panel_a.png", "panel_a.png", "panel_a.jpg", "panel_a.jpeg", "panel_a.gif",
                "panel_a.tif", "panel_a.tiff", "panel_a.svg", "panel_a.eps", "panel_a.ps",
                "figure_1.pdf", "src/bmcpore/plot.png", "figures/nested/deep.svg"):
        assert _ignored(bad), bad
    # the curated fixtures and example expectations stay admitted
    for ok in ("examples/expected/panel.png", "tests/fixtures/panel.png"):
        assert not _ignored(ok), ok
