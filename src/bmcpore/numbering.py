"""The one definition of when a PDB residue answers to a plain author number.

``40A`` is a different residue from ``40``: a residue answers to the number only when it carries no
insertion code. Two places decide this, over two representations of a structure: the pose lookup in
:mod:`bmcpore.rosetta.variants` (``find_equivalent_residues``) and the pre-mutation chain-content
check in :mod:`bmcpore.structure` (``verify_chain_content``), which reads the cleaned file. Both ask
:func:`is_blank_icode`, so the rule cannot drift between them; ``tests/test_structure.py`` also
asserts that the two agree on one structure, including a residue with an insertion code.

Pure, and importable with no PyRosetta.
"""
from __future__ import annotations


def is_blank_icode(code: object) -> bool:
    """True when ``code`` is an absent insertion code: ``None``, empty or whitespace."""
    return code is None or not str(code).strip()
