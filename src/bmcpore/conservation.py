"""Per-position conservation metrics for a multiple sequence alignment.

Ported from ``PduA_Conservation_Analysis.ipynb`` (cell 15, plus the reference
mapping in cell 13).  The formulas are the published ones and must not drift.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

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
        Reference record, matched as a substring of the record id; the first
        match wins (as in the notebook, ``ref_accession in rec.id``).

    Returns
    -------
    DataFrame indexed by ``residue_num`` (1-based position in the ungapped
    reference), one row per reference residue, with columns ``ref_aa, msa_col,
    n_sequences, gap_fraction, n_aa_types, shannon_H, mutability, conservation,
    rel_entropy, observed`` and ``freq_<AA>`` for the 20 standard residues.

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
    * ``observed`` is ``n_sequences > 0``.  Where it is False the column was
      never seen, so ``mutability`` and ``conservation`` are ``NaN`` (not 0.0 /
      1.0: unseen is not invariant).  ``shannon_H`` and ``rel_entropy`` keep the
      notebook's values (0.0) there; consult ``observed`` before using them.
    * ``mutability = H / log2(20)``; ``conservation = 1 - mutability``.

    ``observed`` is an object column of Python ``bool``; ``n_sequences`` and
    ``msa_col`` hold Python ``int`` values, so ``to_dict`` output is JSON-safe.
    ``mutability`` is a plain float column with ``NaN`` for unobserved rows
    (``json.dumps`` writes ``NaN``); no pandas ``NA`` is used.

    Raises
    ------
    ValueError
        If the reference is not found, or sequence lengths differ.
    """
    ref_aligned = None
    for rec_id, seq in records:
        if ref_accession in rec_id:
            ref_aligned = seq
            break
    if ref_aligned is None:
        raise ValueError(f"Reference accession {ref_accession!r} not found in alignment.")
    lengths = {len(seq) for _, seq in records}
    if len(lengths) != 1:
        raise ValueError(f"Sequences are not all the same length: {sorted(lengths)}")

    aln_matrix = np.array([list(seq.upper()) for _, seq in records])
    rows = []
    resnum = 0
    for col_idx, ref_aa in enumerate(ref_aligned):
        if ref_aa == "-":
            continue
        resnum += 1
        col_data = "".join(aln_matrix[:, col_idx])
        freqs = column_frequencies(col_data)
        H = float(shannon_entropy(freqs))
        kl = float(relative_entropy(freqs))
        n_obs = sum(1 for c in col_data if c in STANDARD_AAS)
        observed = n_obs > 0
        mutability = float(H / np.log2(N_AAS)) if observed else float("nan")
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
        }
        for aa, f in freqs.items():
            row[f"freq_{aa}"] = float(f)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("residue_num")
    df["observed"] = df["observed"].astype(object)  # keep Python bool, not numpy.bool_
    return df
