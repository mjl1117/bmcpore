"""Coevolution by mutual information with average-product correction (MI-APC).

Ported from the notebook-era ``coevolution_analysis.py``; APC per Dunn, Wahl & Gloor (2008)::

    MI_APC(i, j) = MI(i, j) - <MI(i, .)> <MI(., j)> / <MI>

Conventions (they differ from the old script on purpose):

* **Plug-in estimate, in bits, no finite-sample correction.** MI is computed from the observed joint
  frequencies exactly as they are: no pseudocounts, no small-sample bias correction. Plug-in MI is
  biased *upward* when few sequences are observed together (two independent columns that share a
  handful of rows still show MI > 0), and the bias is larger for variable columns. Nothing here
  removes that; APC removes the per-column background, not the finite-sample inflation. Stage 05
  therefore carries a per-pair ``low_n`` flag so thin pairs are labelled, not corrected.
  (The old script added a 0.5 pseudocount and treated the gap as a 21st state; this module does
  neither, so values are not numerically comparable to it.)
* **Only standard residues are observations.** A row contributes to the pair ``(i, j)`` only if both
  columns hold one of the 20 standard residues there; gaps, ``X`` and anything else are ignored for
  that pair (not counted as a state). The marginals are taken over those shared rows too.
* **NaN means no data, 0.0 is a measurement.** An invariant column has MI exactly ``0.0``; a pair
  with no row observed in both columns has MI ``NaN``. NaN is never turned into 0.0, ``apc_correct``
  keeps it NaN, and ``top_pairs`` never ranks it.
* **Columns are the reference's.** Only alignment columns where the reference row is not ``-`` are
  used, so matrix index ``k`` is reference residue ``k + 1`` (the same numbering as
  :func:`bmcpore.conservation.conservation_table`).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from bmcpore.conservation import STANDARD_AAS, N_AAS

Record = tuple[str, str]
_CODE = {aa: k for k, aa in enumerate(STANDARD_AAS)}


def _encode(seqs: list[str]) -> np.ndarray:
    """``(n_rows, n_cols)`` int8 codes 0-19 for standard residues, -1 for everything else."""
    lut = np.full(256, -1, dtype=np.int8)
    for aa, k in _CODE.items():
        lut[ord(aa)] = k
        lut[ord(aa.lower())] = k
    raw = np.frombuffer("".join(seqs).encode("latin-1", "replace"), dtype=np.uint8)
    return lut[raw].reshape(len(seqs), -1)


def reference_columns(records: list[Record], ref_row: int) -> tuple[np.ndarray, list[int], list[str]]:
    """``(codes, resnums, ref_aa)`` for the columns where the reference row is not ``-``.

    ``codes`` is ``(n_sequences, n_residues)`` (see ``_encode``); ``resnums`` are the 1-based
    reference residue numbers; ``ref_aa`` the upper-cased reference residue at each.
    """
    lengths = {len(s) for _, s in records}
    if len(lengths) != 1:
        raise ValueError(f"Sequences are not all the same length: {sorted(lengths)}")
    ref = records[ref_row][1]
    keep = [c for c, ch in enumerate(ref) if ch != "-"]
    codes = _encode([s for _, s in records])[:, keep]
    return codes, list(range(1, len(keep) + 1)), [ref[c].upper() for c in keep]


def _mi_from_codes(codes: np.ndarray) -> np.ndarray:
    """Plug-in MI in bits for every column pair; ``NaN`` where no row is observed in both columns."""
    n_rows, n_cols = codes.shape
    onehot = np.zeros((n_rows, n_cols, N_AAS))
    r, c = np.nonzero(codes >= 0)
    onehot[r, c, codes[r, c]] = 1.0
    flat = onehot.reshape(n_rows, n_cols * N_AAS)
    mi = np.full((n_cols, n_cols), np.nan)
    for i in range(n_cols):
        joint = (onehot[:, i, :].T @ flat).reshape(N_AAS, n_cols, N_AAS)  # [a, j, b] counts
        n = joint.sum(axis=(0, 2))                                          # rows shared with column j
        pa = joint.sum(axis=2, keepdims=True)                              # [a, j, 1]
        pb = joint.sum(axis=0, keepdims=True)                              # [1, j, b]
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(joint > 0, joint * np.log2(joint * n[None, :, None] / (pa * pb)), 0.0)
            col = term.sum(axis=(0, 2)) / n
        col[n == 0] = np.nan
        mi[i] = col
    return np.maximum(mi, 0.0)  # tiny negative rounding noise; NaN is preserved by np.maximum


def mutual_information(col_i: str, col_j: str) -> float:
    """Plug-in mutual information (bits) between two aligned columns.

    Rows where either column is not a standard residue are ignored. Returns ``0.0`` for a pair that
    carries no information (e.g. an invariant column: a measured zero) and ``NaN`` when no row has a
    standard residue in both columns (no measurement).
    """
    if len(col_i) != len(col_j):
        raise ValueError("columns must have the same length")
    return float(_mi_from_codes(_encode([col_i, col_j]).T)[0, 1])


def mi_matrix(records: list[Record], ref_row: int) -> np.ndarray:
    """Symmetric ``L x L`` MI matrix over the reference-aligned columns (``L`` = reference length).

    ``ref_row`` is the reference's row index (use :func:`bmcpore.align.find_reference_row`). The
    diagonal is the column entropy (MI of a column with itself); it is not used by ``apc_correct``.
    """
    codes, _, _ = reference_columns(records, ref_row)
    return _mi_from_codes(codes)


def apc_correct(mi: np.ndarray) -> np.ndarray:
    """Average-product correction; means are over off-diagonal entries only and skip NaN.

    The diagonal of the result is ``0.0`` (it is undefined and excluded). NaN cells stay NaN. If every
    off-diagonal MI is zero there is no background to remove and the cells are returned unchanged
    rather than as 0/0.
    """
    mi = np.asarray(mi, dtype=float)
    if mi.ndim != 2 or mi.shape[0] != mi.shape[1]:
        raise ValueError("mi must be a square matrix")
    off = np.where(np.eye(len(mi), dtype=bool), np.nan, mi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows give NaN means, which is the point
        row = np.nanmean(off, axis=1)
        grand = np.nanmean(off)
    if grand == 0.0:
        out = mi.copy()
    else:
        out = mi - np.outer(row, row) / grand
    np.fill_diagonal(out, 0.0)
    return out


def top_pairs(apc: np.ndarray, resnums, n: int) -> pd.DataFrame:
    """The ``n`` highest-APC pairs as ``rank`` (index, from 1), ``i``, ``j`` (``i < j``), ``apc``.

    ``i`` and ``j`` are reference residue numbers taken from ``resnums`` (``resnums[k]`` labels
    matrix index ``k``), so the result does not depend on the order the rows were supplied in.
    Pairs whose APC is NaN have no measurement and are dropped, never ranked. Ties break on
    ``(i, j)`` ascending. ``apc`` must be symmetric.
    """
    apc = np.asarray(apc, dtype=float)
    resnums = np.asarray(list(resnums), dtype=int)
    if apc.ndim != 2 or apc.shape[0] != apc.shape[1] or len(resnums) != len(apc):
        raise ValueError("apc must be square with one residue number per row")
    if len(set(resnums.tolist())) != len(resnums):
        raise ValueError("resnums must be unique")
    if n < 0:
        raise ValueError("n must be non-negative")
    if not np.allclose(apc, apc.T, equal_nan=True):
        raise ValueError("apc must be symmetric")
    a, b = np.triu_indices(len(apc), k=1)
    vals = apc[a, b]
    lo, hi = np.minimum(resnums[a], resnums[b]), np.maximum(resnums[a], resnums[b])
    ok = ~np.isnan(vals)
    vals, lo, hi = vals[ok], lo[ok], hi[ok]
    order = np.lexsort((hi, lo, -vals))[:n]
    df = pd.DataFrame({"i": lo[order], "j": hi[order], "apc": vals[order]})
    df.index = pd.RangeIndex(1, len(df) + 1, name="rank")
    return df
