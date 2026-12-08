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
* **Columns are the reference's, and that choice moves APC.** Only alignment columns where the reference row is not ``-`` are
  used, so matrix index ``k`` is reference residue ``k + 1`` (the same numbering as
  :func:`bmcpore.conservation.conservation_table`). APC is *not* invariant to the column set it is
  computed over, because the row means and the grand mean are taken over whatever columns are
  present: the same raw MI of K37-S40 gives APC 0.2455 over the 94 reference columns and 0.1889 over
  all 226 columns of the MUSCLE alignment (0.2505 vs 0.1971 on the pseudo-MSA), then indexed. The
  insertion columns are mostly gaps and dilute the background. Restricting to reference columns is a
  methodological choice made so matrix indices are residue numbers; it is not a neutral convention.

What moved the K37-S40 number (measured; this is the record, do not re-attribute it)
-------------------------------------------------------------------------------------
The value that earlier weighted the epistasis model came from the notebook-era script
(``coevolution_analysis.py``), which differs from this module in *two* ways at once: the alignment
(the pairwise pseudo-MSA) and the estimator (21-letter alphabet with the gap as a state, 0.5
pseudocount, columns over 50% gaps dropped). A 2x2 over the two committed alignments separates them.
K37-S40 MI-APC, computed over the 94 reference columns of each alignment (the pseudo-MSA has 124
columns in all, MUSCLE 226; both have the same 94 reference columns)::

                          pseudo-MSA    MUSCLE 5.3
    old estimator           0.1929        0.1672
    this module (plug-in)   0.2505        0.2455

* Port validation: the legacy pipeline end to end (its gap filter, 96 of 124 columns kept, on the
  pseudo-MSA) reproduces the published 0.1894 *exactly* (0.189379).
* Raw MI is strongly alignment-dependent (1.3285 bits on the pseudo-MSA, 0.7672 on MUSCLE), but APC
  removes almost all of that: under this module's estimator the alignment shifts K37-S40 APC by only
  -0.005. That is average-product correction doing its job.
* Under the old estimator the alignment also moves the value only slightly, and in the same
  direction (0.1929 -> 0.1672, -0.026). Both estimators agree the alignment is not what changed the
  published number; the change from 0.1894 to 0.2455 is the *estimator* (0.1894 -> 0.2505 at a fixed
  alignment, +0.061) and the column set. Do not describe the shift as caused by the pseudo-MSA.

How the old-estimator row was produced, and two legacy defects it deliberately replicates. The row
is the legacy script's own ``compute_mi_matrix`` and ``apply_apc``, reproduced in
``tests/test_coevolution.py`` (``_legacy_apc``). That row exists to reproduce a published number, not
to be right, so two legacy behaviours are replicated and must not be "fixed" in a port:

1. Its pseudocount normalisation (marginals ``(count + lam/q)/(N + lam)``, joints
   ``(joint + lam/q^2)/(N + lam)``) is not this module's plug-in estimate. (Its docstring states a
   different formula from its code; the code is what produced the number.)
2. Its ``apply_apc`` takes row means as ``MI.sum(axis=1)/(L-1)``, which *includes* the diagonal
   ``MI[i,i] = H_i`` (a column entropy of 2-4 bits against pair MI around 0.1), contrary to its own
   comment that the mean is over off-diagonal entries. Row means are therefore inflated. Only the
   grand mean excludes the diagonal. :func:`apc_correct` here is correct (off-diagonal only).

Fixing either in the port stops it reproducing 0.1894.

Pinned by ``tests/test_coevolution.py``: ``test_k37_s40_apc_decomposition_is_pinned`` (the plug-in row,
raw MI and the all-column values) and ``test_legacy_estimator_reproduces_the_published_value_and_the_old_row``
(0.1894 and both old-estimator cells, from the in-test legacy port, no import of the legacy script).

Memory: ``_mi_from_codes`` builds a dense ``(n_sequences, n_columns, 20)`` float64 one-hot array, 39 MB
for the 1082 x 94 PduA set but about 800 MB at 5000 x 1000. Chunk over columns before pointing this at a
much deeper or wider alignment.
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


def shared_counts(codes: np.ndarray) -> np.ndarray:
    """``(L, L)`` integer matrix: rows holding a standard residue in both columns (``n_shared``).

    This is the support behind each MI cell (the diagonal is the column's own depth). ``0`` means the
    pair's MI is NaN. It is how a reader judges a pair whose columns are each deep but overlap
    little; plug-in MI is not corrected for that thinness.
    """
    valid = (np.asarray(codes) >= 0).astype(np.float64)
    return np.rint(valid.T @ valid).astype(np.int64)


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
