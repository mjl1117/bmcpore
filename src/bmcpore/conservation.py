"""Per-position conservation metrics for a multiple sequence alignment.

Ported from ``PduA_Conservation_Analysis.ipynb`` (cell 15, plus the reference
mapping in cell 13).  The formulas are the published ones and must not drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bmcpore.align import find_reference_row

STANDARD_AAS = list("ACDEFGHIKLMNPQRSTVWY")
N_AAS = len(STANDARD_AAS)


def column_frequencies(col_str: str) -> dict[str, float]:
    """
    Given the aligned characters at one MSA column,
    return {aa: frequency} counting only standard amino acids (no gaps, no X).
    """
    counts: dict[str, int] = {aa: 0 for aa in STANDARD_AAS}
    total = 0
    for c in col_str:
        c = c.upper()
        if c in counts:
            counts[c] += 1
            total += 1
    if total == 0:
        return {aa: 0.0 for aa in STANDARD_AAS}
    return {aa: counts[aa] / total for aa in STANDARD_AAS}


def shannon_entropy(freqs: dict[str, float]) -> float:
    """
    Shannon entropy H = -sum(p * log2(p)) over observed amino acids.
    Range: 0 (fully conserved) to log2(20) ~= 4.32 (uniform distribution).
    """
    H = 0.0
    for p in freqs.values():
        if p > 0:
            H -= p * np.log2(p)
    return H


def relative_entropy(freqs: dict[str, float]) -> float:
    """
    Relative entropy (KL divergence) from a uniform background distribution.
    Higher value = more conserved (position deviates more from random).
    """
    bg = 1.0 / N_AAS
    kl = 0.0
    for p in freqs.values():
        if p > 0:
            kl += p * np.log2(p / bg)
    return kl


def gap_fraction(col_str: str) -> float:
    """Fraction of sequences with a gap at this position (including X)."""
    n_gap = sum(1 for c in col_str if c in "-X.")
    return n_gap / len(col_str) if col_str else 1.0


def conservation_table(records: list[tuple[str, str]], ref_accession: str) -> pd.DataFrame:
    """Per-reference-residue conservation table.

    Parameters
    ----------
    records
        ``(record_id, aligned_sequence)`` pairs; all sequences the same length.
    ref_accession
        Accession of the reference record, matched strictly by
        :func:`bmcpore.align.find_reference_row` as one ``|``-delimited field of the id.
        Zero or several matches raise ``ReferenceNotFound``. (The notebook took the first
        substring match, which a decoy id or a reordered alignment could send to the wrong row.)

    Returns
    -------
    DataFrame indexed by ``residue_num`` (1-based position in the ungapped
    reference), one row per reference residue, with columns ``ref_aa, msa_col,
    n_sequences, gap_fraction, n_aa_types, shannon_H, mutability, conservation,
    rel_entropy, observed, ref_standard`` and ``freq_<AA>`` for the 20 standard residues.

    Conventions
    -----------
    * ``msa_col`` is the **0-based** alignment column of that reference residue
      (``alignment[:, msa_col]``), exactly as in the notebook.  Residue numbers
      are 1-based, so ``msa_col != residue_num - 1`` once the reference has an
      internal ``-``.  Columns where the reference is ``-`` (insertions in
      homologs) have no row.  Only ``-`` marks a reference gap: a reference
      ``X`` keeps its residue number.
    * ``n_sequences`` counts standard residues in the column (the reference
      included); frequencies are over those only.
    * ``observed`` is ``n_sequences > 0``: does the *column* hold any standard
      residue.  Where it is False the column was never seen, so ``shannon_H``,
      ``rel_entropy``, ``mutability`` and ``conservation`` are all ``NaN``
      (unseen is not invariant; the notebook wrote 0.0 here, which read as
      perfectly conserved, and this deliberately deviates from it).
      ``n_sequences`` and ``n_aa_types`` stay numeric (0).
    * ``ref_standard`` is True when the *reference residue* is one of the 20
      standard amino acids.  It is not equivalent to ``observed``: an ``X`` in
      the reference over a populated column is ``observed`` but not
      ``ref_standard`` (valid scores, unmutatable reference residue).  The
      combination ``ref_standard`` True with ``observed`` False is unreachable,
      because a standard reference residue is itself counted in
      ``n_sequences``; the three reachable states are (False, False),
      (False, True) and (True, True) as (``ref_standard``, ``observed``).
      The reference residue is upper-cased, as the column counts are.
    * ``mutability = H / log2(20)``; ``conservation = 1 - mutability``.

    ``observed`` and ``ref_standard`` are object columns of Python ``bool``; ``n_sequences`` and
    ``msa_col`` hold Python ``int`` values, so ``to_dict`` output is JSON-safe.
    ``mutability`` is a plain float column with ``NaN`` for unobserved rows
    (``json.dumps`` writes ``NaN``); no pandas ``NA`` is used.

    Raises
    ------
    ReferenceNotFound
        (also a ``ValueError``) If the reference matches no row or more than one.
    ValueError
        If sequence lengths differ.
    """
    ref_aligned = records[find_reference_row(records, ref_accession)][1]
    lengths = {len(seq) for _, seq in records}
    if len(lengths) != 1:
        raise ValueError(f"Sequences are not all the same length: {sorted(lengths)}")

    aln_matrix = np.array([list(seq.upper()) for _, seq in records])
    rows = []
    resnum = 0
    for col_idx, ref_aa in enumerate(ref_aligned):
        if ref_aa == "-":
            continue
        ref_aa = ref_aa.upper()  # same case rule as the upper-cased column counts
        resnum += 1
        col_data = "".join(aln_matrix[:, col_idx])
        freqs = column_frequencies(col_data)
        n_obs = sum(1 for c in col_data if c in STANDARD_AAS)
        observed = n_obs > 0
        # An all-zero frequency vector gives H == 0.0 and KL == 0.0, which is
        # the signature of a perfectly conserved column; an unseen column must
        # not look like one, so every derived score is NaN there.
        nan = float("nan")
        H = float(shannon_entropy(freqs)) if observed else nan
        kl = float(relative_entropy(freqs)) if observed else nan
        mutability = float(H / np.log2(N_AAS)) if observed else nan
        row = {
            "residue_num": resnum,
            "ref_aa": ref_aa,
            "msa_col": int(col_idx),
            "n_sequences": int(n_obs),
            "gap_fraction": float(gap_fraction(col_data)),
            "n_aa_types": int(sum(1 for f in freqs.values() if f > 0)),
            "shannon_H": H,
            "mutability": mutability,
            "conservation": 1.0 - mutability,
            "rel_entropy": kl,
            "observed": bool(observed),
            "ref_standard": ref_aa in STANDARD_AAS,
        }
        for aa, f in freqs.items():
            row[f"freq_{aa}"] = float(f)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("residue_num")
    for flag in ("observed", "ref_standard"):
        df[flag] = df[flag].astype(object)  # keep Python bool, not numpy.bool_
    return df
