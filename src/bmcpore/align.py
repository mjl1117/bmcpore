"""Multiple sequence alignment with MUSCLE 5 or Clustal Omega, and a refused-by-default fallback.

The notebook this replaces dispatched MUSCLE, then Clustal Omega, then a
Biopython "pseudo-MSA", silently. The pseudo-MSA produced a compressed
mutability distribution that let a ``>= 0.20`` filter admit 92 of 94 positions.
So here the fallback runs only when the caller opts in (``allow_fallback``),
and then stamps ``fallback_used: True`` into the alignment metadata so that it
can be carried downstream. A tool that is installed but *fails* is always an
error; it never degrades into the fallback.

Auto-detect order is ``muscle5``, ``muscle``, ``clustalo`` (the notebook tried
``muscle`` first). The name ``muscle5`` unambiguously denotes a v5 binary, whereas a bare
``muscle`` may be v3, which has different flags; trying the unambiguous name first means a
machine with both gets v5. A bare ``muscle`` is still accepted but its version is checked and
a non-v5 build is refused rather than run with v5 flags.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import Bio

from bmcpore.config import DEFAULT_SUPER5_ABOVE
from bmcpore.fasta import Record, read_fasta, write_fasta

DEFAULT_PREFERENCE = ["muscle5", "muscle", "clustalo"]
SUPPORTED = ("muscle5", "muscle", "clustalo")
FALLBACK_NAME = "biopython-pairwise"
UNKNOWN_VERSION = "unknown"
_VERSION_TIMEOUT = 30
_INPUT_NAME = "aligner_input.fasta"
_OUTPUT_NAME = "aligner_output.fasta"


class AlignerUnavailable(RuntimeError):
    """No usable aligner, and the pairwise fallback was not opted into."""


class AlignmentError(RuntimeError):
    """An aligner failed, or its output did not match its input."""


class ReferenceNotFound(LookupError, ValueError):
    """The reference accession matched no row, or more than one.

    Also a ``ValueError`` so callers that caught the older not-found ``ValueError`` still work.
    """


# ── reference lookup ──────────────────────────────────────────────────────────

def find_reference_row(records: list[Record], ref_accession: str) -> int:
    """Return the index of the row whose header carries ``ref_accession``.

    Aligners reorder sequences (MUSCLE put the reference at row 162 in the
    measurement run), and every score is reported per reference residue, so
    taking the wrong row silently renumbers the whole output. The accession
    must equal one ``|``-delimited field of the header's first whitespace-
    separated token (so a bare ``P0A1C7`` header also matches, and a mention in
    the free-text description or as a substring of another id does not).

    Raises :class:`ReferenceNotFound` for zero matches and for more than one;
    an ambiguous match is never resolved to the first row.
    """
    rows = [i for i, (header, _) in enumerate(records) if ref_accession in _id_token(header).split("|")]
    if not rows:
        raise ReferenceNotFound(f"reference accession {ref_accession} not found in {len(records)} alignment rows")
    if len(rows) > 1:
        raise ReferenceNotFound(
            f"reference accession {ref_accession} is ambiguous: it matches rows {rows}"
        )
    return rows[0]


def _id_token(header: str) -> str:
    parts = header.split()
    return parts[0] if parts else ""


# ── tool discovery and versions ───────────────────────────────────────────────

def detect_aligner(preferences: list[str]) -> str | None:
    """Return the first name in ``preferences`` found on PATH, else ``None``."""
    for tool in preferences:
        if shutil.which(tool):
            return tool
    return None


def aligner_version(aligner: str) -> str:
    """Return what the aligner's version flag prints (first line), or ``"unknown"``.

    Never raises: a failing, silent, missing or hanging version probe yields
    :data:`UNKNOWN_VERSION`. Callers that hash tool versions into a manifest
    must not treat ``"unknown"`` as a stable value (see ``stages.s02_align``).
    """
    if aligner == FALLBACK_NAME:
        return f"biopython {Bio.__version__}"
    flag = "--version" if aligner == "clustalo" else "-version"
    try:
        r = subprocess.run([aligner, flag], capture_output=True, text=True, timeout=_VERSION_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return UNKNOWN_VERSION
    if r.returncode != 0:
        return UNKNOWN_VERSION
    for line in (r.stdout or r.stderr or "").splitlines():
        if line.strip():
            return line.strip()
    return UNKNOWN_VERSION


def _muscle_major(version: str) -> int | None:
    m = re.match(r"(?i)muscle\s+v?(\d+)", version)
    return int(m.group(1)) if m else None


# ── command construction ──────────────────────────────────────────────────────

def _muscle_cmd(in_fa: Path, out_fa: Path, mode: str = "align", exe: str = "muscle") -> list[str]:
    """MUSCLE 5 command (``-align`` or ``-super5`` with ``-output``; never the v3 ``-in``/``-out``)."""
    if mode not in ("align", "super5"):
        raise ValueError(f"unknown MUSCLE mode {mode!r}: expected 'align' or 'super5'")
    return [exe, f"-{mode}", str(in_fa), "-output", str(out_fa)]


def _clustalo_cmd(in_fa: Path, out_fa: Path, exe: str = "clustalo") -> list[str]:
    """Clustal Omega command. Deliberately no ``--threads``: the installed build has no
    OpenMP and dies with ``FATAL: Cannot change number of threads``."""
    return [exe, "-i", str(in_fa), "-o", str(out_fa), "--outfmt=fasta", "--force"]


# ── alignment ─────────────────────────────────────────────────────────────────

def align(
    records: list[Record],
    aligner: str | None,
    workdir: Path,
    allow_fallback: bool,
    super5_above: int = DEFAULT_SUPER5_ABOVE,
) -> tuple[list[Record], dict]:
    """Align ``records`` and return ``(aligned_records, metadata)``.

    ``aligner`` is ``None`` (auto-detect in :data:`DEFAULT_PREFERENCE` order) or
    one of ``muscle5``/``muscle``/``clustalo``. MUSCLE uses ``-super5`` when there are more than
    ``super5_above`` sequences, else ``-align``. If no aligner is available,
    :class:`AlignerUnavailable` is raised unless ``allow_fallback`` is true, in
    which case the reference-anchored pairwise fallback runs (anchored on
    ``records[0]``) and the metadata carries ``fallback_used: True``. A tool
    that is present but fails raises :class:`AlignmentError`, never falls back.

    The aligner's output is verified against its input (same records, same
    residues, equal row lengths); headers are restored to the full input header.
    Metadata keys: ``aligner``, ``aligner_version``, ``fallback_used``, ``mode``,
    ``n_sequences``, ``alignment_length``, plus ``aligner_version_warning``
    when the version is unknown and ``fallback_reason`` when the fallback ran.
    """
    if len(records) < 2:
        raise ValueError(f"need at least 2 sequences to align, got {len(records)}")
    ids = [_id_token(h) for h, _ in records]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    if dups:
        raise ValueError(f"duplicate sequence ids in alignment input: {dups[:5]}")
    if aligner is not None and aligner not in SUPPORTED:
        raise ValueError(f"unsupported aligner {aligner!r}: expected one of {list(SUPPORTED)}")

    wanted = DEFAULT_PREFERENCE if aligner is None else [aligner]
    found = detect_aligner(list(wanted))
    if found is None:
        looked = ", ".join(wanted)
        if not allow_fallback:
            raise AlignerUnavailable(
                f"no aligner found on PATH (looked for: {looked}). Install MUSCLE 5 or Clustal Omega, or set "
                "alignment.allow_pairwise_fallback: true to accept a degraded, flagged pairwise alignment."
            )
        return _fallback(records, reason=f"no aligner on PATH (looked for: {looked})")

    version = aligner_version(found)
    if found in ("muscle", "muscle5"):
        major = _muscle_major(version)
        if major is not None and major != 5:
            raise AlignerUnavailable(
                f"{found} reports {version!r}; MUSCLE 5 is required (v{major} uses different flags)"
            )
        mode = "super5" if len(records) > super5_above else "align"
    else:
        mode = "clustalo"

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    in_fa, out_fa = workdir / _INPUT_NAME, workdir / _OUTPUT_NAME
    out_fa.unlink(missing_ok=True)  # a stale result must never be mistaken for this run's
    write_fasta(in_fa, records)
    cmd = _clustalo_cmd(in_fa, out_fa, exe=found) if mode == "clustalo" else _muscle_cmd(in_fa, out_fa, mode, exe=found)
    try:
        r = subprocess.run(cmd, capture_output=True, text=True)
    except OSError as exc:
        raise AlignmentError(f"{found} could not be started: {exc}") from exc
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip()[-500:]
        raise AlignmentError(f"{found} exited with status {r.returncode}: {tail}")
    if not out_fa.exists() or out_fa.stat().st_size == 0:
        raise AlignmentError(f"{found} exited 0 but wrote no output")
    aligned = _verify(records, read_fasta(out_fa), found)

    meta = _meta(found, version, False, mode, aligned)
    if version == UNKNOWN_VERSION:
        meta["aligner_version_warning"] = f"could not read the version of {found}; recorded as 'unknown'"
    return aligned, meta


def _meta(aligner: str, version: str, fallback: bool, mode: str, aligned: list[Record]) -> dict:
    return {
        "aligner": aligner,
        "aligner_version": version,
        "fallback_used": fallback,
        "mode": mode,
        "n_sequences": len(aligned),
        "alignment_length": len(aligned[0][1]),
    }


def _verify(inputs: list[Record], outputs: list[Record], tool: str) -> list[Record]:
    """Check an aligner's output against its input and restore the full headers."""
    if len(outputs) != len(inputs):
        raise AlignmentError(f"{tool} returned {len(outputs)} records for {len(inputs)} input sequences")
    by_id = {_id_token(h): (h, s) for h, s in inputs}
    seen: set[str] = set()
    restored: list[Record] = []
    for header, row in outputs:
        key = _id_token(header)
        if key not in by_id or key in seen:
            raise AlignmentError(f"{tool} output record {key!r} is unexpected or repeated")
        seen.add(key)
        full, original = by_id[key]
        if row.replace("-", "").upper() != original.upper():
            raise AlignmentError(f"{tool} changed the residues of {key!r}")
        restored.append((full, row))
    if len({len(s) for _, s in restored}) != 1:
        raise AlignmentError(f"{tool} output rows are not of equal length")
    return restored


def _fallback(records: list[Record], reason: str) -> tuple[list[Record], dict]:
    """Reference-anchored pairwise 'pseudo-MSA'. NOT a true MSA; always flagged.

    Each homolog is globally aligned to ``records[0]`` (BLOSUM62, gap open -10,
    extend -0.5, free end gaps) and projected onto the reference's columns;
    residues inserted relative to the reference are dropped. Every row is
    therefore exactly as long as the reference.
    """
    from Bio.Align import PairwiseAligner, substitution_matrices

    matrix = substitution_matrices.load("BLOSUM62")
    letters = set(matrix.alphabet)
    pa = PairwiseAligner()
    pa.mode = "global"
    pa.substitution_matrix = matrix
    pa.open_gap_score, pa.extend_gap_score = -10.0, -0.5
    pa.end_gap_score = 0.0

    def scorable(seq: str) -> str:
        return "".join(c if c in letters else "X" for c in seq.upper())

    ref_header, ref_seq = records[0]
    ref_scored = scorable(ref_seq)
    out: list[Record] = [(ref_header, ref_seq)]
    for header, seq in records[1:]:
        aln = pa.align(ref_scored, scorable(seq))[0]
        row = ["-"] * len(ref_seq)
        for (t0, t1), (q0, _q1) in zip(*aln.aligned):
            for k in range(t1 - t0):
                row[t0 + k] = seq[q0 + k]
        out.append((header, "".join(row)))
    meta = _meta(FALLBACK_NAME, aligner_version(FALLBACK_NAME), True, "pairwise-projection", out)
    meta["fallback_reason"] = reason
    meta["fallback_anchor"] = _id_token(ref_header)
    return out, meta
