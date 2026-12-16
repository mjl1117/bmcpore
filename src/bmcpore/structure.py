"""Fetch a crystal structure, reduce it to the biological assembly, and revert crystallised mutations.

Everything downstream scores against the assembly this module produces, so each step refuses
rather than guesses.

**The assembly is not the file's first chain.** RCSB's ``.pdb1`` biological-assembly file writes a
hexamer as six ``MODEL`` records that each hold one chain, all called ``A``. Reading chain letters
off it finds one chain; keeping the first model keeps a monomer. :func:`clean_assembly` turns the
models into the distinct chains the rest of the pipeline names (``A``, ``B``, ...), in model order,
and :func:`assembly_chains` refuses a multi-model file outright so that a raw assembly file cannot be
mistaken for a cleaned one.

**Chains are verified before anything mutates.** :func:`verify_chains` compares what the structure
has with what the config says; :func:`apply_back_mutations` checks every requested reversion against
the structure before it changes anything. A partially mutated assembly that then fails validation
is worse than a clean refusal.

**A back-mutation is a mutation, not a text edit.** It goes through
:func:`bmcpore.rosetta.variants.score_variant`, so it gets the packing and relaxation a scan
mutation gets, in every equivalent chain at once.

PyRosetta is licensed and is not shipped with bmcpore. Nothing here imports it: only the stage
loads a pose, and :func:`apply_back_mutations` works on whatever pose it is handed.
"""
from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import requests

from bmcpore import __version__
from bmcpore.config import BackMutationCfg
from bmcpore.conservation import STANDARD_AAS
from bmcpore.numbering import is_blank_icode
from bmcpore.rosetta.protocol import ScoreProtocol
from bmcpore.rosetta.variants import CANONICAL_AAS, find_equivalent_residues, score_variant

RCSB_FILES = "https://files.rcsb.org/download"
USER_AGENT = f"bmcpore/{__version__}"
_TIMEOUT = (10, 120)  # (connect, read) seconds
_PDB_ID = re.compile(r"^[A-Za-z0-9]{4}$")

#: Chain identifiers an assembly's models are relabelled with, in model order.
_CHAIN_LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"

_STANDARD_RESIDUES = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split()
)


class ChainMismatch(ValueError):
    """The structure's chains disagree with the configuration's.

    Raised before anything is mutated or written. The message names both sets, because a config
    that silently scanned a subset of the assembly would produce numbers for a different object
    than the one the config describes.
    """


class StructureFetchError(RuntimeError):
    """An RCSB request failed for a reason other than the entry not existing."""


# --------------------------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------------------------

def fetch_pdb(pdb_id: str, dest: Path) -> Path:
    """Download the biological-assembly file for ``pdb_id`` into the directory ``dest``.

    Returns ``dest / "<ID>.pdb1"`` (the id upper-cased). The assembly file is fetched, not the
    asymmetric unit: a hexamer is generally one chain in the crystal's asymmetric unit and six in
    the assembly. An unknown id raises ``ValueError`` naming it; a transport failure or any other
    HTTP status raises :class:`StructureFetchError`. Nothing is left at the destination on failure.
    """
    if not isinstance(pdb_id, str) or not _PDB_ID.match(pdb_id):
        raise ValueError(f"invalid PDB id {pdb_id!r}: expected four letters or digits")
    ident = pdb_id.upper()
    url = f"{RCSB_FILES}/{ident}.pdb1"
    try:
        resp = requests.get(url, timeout=_TIMEOUT, headers={"User-Agent": USER_AGENT})
    except requests.RequestException as exc:
        raise StructureFetchError(f"{ident}: request to {url} failed ({exc})") from exc
    if resp.status_code == 404:
        raise ValueError(f"{ident}: RCSB has no biological-assembly file for this id (HTTP 404 from {url})")
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        raise StructureFetchError(f"{ident}: HTTP {resp.status_code} from {url}") from exc
    text = resp.text
    if not any(line.startswith("ATOM") for line in text.splitlines()):
        raise ValueError(f"{ident}: the file RCSB returned from {url} has no ATOM records")

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{ident}.pdb1"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


# --------------------------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CleanReport:
    """What cleaning kept and what it threw away, measured from the file."""

    n_models: int
    chains: list[str]
    n_residues: int
    n_atoms: int
    #: What the author called each chain, positionally aligned with ``chains``: ``author_chain_ids[k]``
    #: is the identifier the deposited file gave the chain this one named ``chains[k]``. It is the
    #: one piece of provenance a user tracing a residue back to the PDB entry needs, and relabelling
    #: is where it was being thrown away.
    #:
    #: How much is lost depends on the file. RCSB's biological-assembly ``.pdb1`` for 3NGK writes
    #: all six models as chain ``A`` (measured: every ATOM record of the downloaded file carries
    #: ``A``), so there the author identity of ``A`` to ``F`` is six copies of ``A`` and the
    #: relabelling discards nothing but the ambiguity. A file whose models carry distinct author
    #: identifiers loses them, and that is what this records. For a single-model file nothing is
    #: relabelled and this repeats ``chains`` -- recorded either way rather than omitted in that
    #: case, so a consumer never has to know which kind of file it came from to read the key.
    author_chain_ids: list[str] = field(default_factory=list)
    #: Residue name -> number of residues dropped (waters, ions, ligands, modified residues).
    dropped_het_residues: dict[str, int] = field(default_factory=dict)
    #: Alternate-conformer atoms dropped; the first conformer of each residue is the one kept.
    n_alt_conformer_atoms_dropped: int = 0


def _record(line: str) -> str:
    return line[:6].strip()


def clean_assembly(raw: Path, dest: Path) -> CleanReport:
    """Write the protein-only, single-conformer, single-model assembly of ``raw`` to ``dest``.

    * Only ``ATOM`` records of the twenty standard residues are kept; waters, ions, ligands and
      modified residues (``HETATM``) are dropped and counted by name in the report.
    * Of alternate conformers, the first one seen for each residue is kept and its alternate-location
      label is blanked, so a residue's atoms are unambiguous.
    * A file with several ``MODEL`` records is an assembly written as copies (RCSB's ``.pdb1``). Each
      model must hold exactly one chain; model ``k`` becomes chain ``A``, ``B``, ... in order. A
      model holding several chains has no unambiguous relabelling and is refused.

    Insertion codes are left as they are; :func:`bmcpore.rosetta.variants.find_equivalent_residues`
    refuses a position that an insertion code makes ambiguous. ``dest`` is written atomically.
    """
    models: list[list[str]] = [[]]
    in_model = False
    for line in Path(raw).read_text(encoding="utf-8").splitlines():
        rec = _record(line)
        if rec == "MODEL":
            if in_model or models[-1]:
                models.append([])
            in_model = True
        elif rec == "ENDMDL":
            in_model = False
        elif rec in ("ATOM", "HETATM"):
            models[-1].append(line)
    models = [m for m in models if m]
    if not models:
        raise ValueError(f"{raw}: no ATOM or HETATM records")

    # Relabel: one chain per model when there are several models.
    model_chains = [list(dict.fromkeys(ln[21] for ln in m if _record(ln) == "ATOM")) for m in models]
    if len(models) > 1:
        bad = [i + 1 for i, c in enumerate(model_chains) if len(c) != 1]
        if bad:
            raise ValueError(
                f"{raw}: {len(models)} models, and model(s) {', '.join(map(str, bad))} do not hold exactly "
                f"one protein chain, so there is no unambiguous way to name the assembly's chains"
            )
        if len(models) > len(_CHAIN_LABELS):
            raise ValueError(f"{raw}: {len(models)} models exceed the {len(_CHAIN_LABELS)} chain labels available")

    kept: list[str] = []
    het: dict[str, set] = {}
    out_chains: list[str] = []
    n_residues = 0
    n_alt = 0
    serial = 0
    for m_index, lines in enumerate(models):
        first_alt: dict[tuple, str] = {}
        seen_residues: set[tuple] = set()
        last_chain = None
        for line in lines:
            resname = line[17:20].strip()
            chain = line[21]
            res_key = (chain, line[22:27])
            if _record(line) != "ATOM" or resname not in _STANDARD_RESIDUES:
                het.setdefault(resname, set()).add((m_index, chain, line[22:27]))
                continue
            alt = line[16]
            if alt != " ":
                first = first_alt.setdefault(res_key, alt)
                if alt != first:
                    n_alt += 1
                    continue
            label = _CHAIN_LABELS[m_index] if len(models) > 1 else chain
            if last_chain is not None and label != last_chain:
                kept.append("TER")
            last_chain = label
            if label not in out_chains:
                out_chains.append(label)
            if res_key not in seen_residues:
                seen_residues.add(res_key)
                n_residues += 1
            serial += 1
            kept.append(f"ATOM  {serial % 100000:5d}{line[11:16]} {line[17:21]}{label}{line[22:]}")
        kept.append("TER")
    kept.append("END")

    if n_residues == 0:
        raise ValueError(f"{raw}: no standard protein residues in the file")
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        tmp.write_text("\n".join(kept) + "\n", encoding="utf-8")
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return CleanReport(
        n_models=len(models),
        chains=out_chains,
        author_chain_ids=([c[0] for c in model_chains] if len(models) > 1 else list(out_chains)),
        n_residues=n_residues,
        n_atoms=serial,
        dropped_het_residues={k: len(v) for k, v in sorted(het.items())},
        n_alt_conformer_atoms_dropped=n_alt,
    )


# --------------------------------------------------------------------------------------------
# Chains
# --------------------------------------------------------------------------------------------

def chain_residues(pdb: Path) -> dict[str, list[tuple[int, str, str]]]:
    """Each protein chain's residues as ``(author number, insertion code, residue name)``, in file order.

    Only ``ATOM`` records count, so a chain that holds nothing but ligand or water is not a protein
    chain. A file with several ``MODEL`` records raises ``ValueError``: its chain letters name
    chains within a model and say nothing about the assembly (RCSB's ``.pdb1`` is six models of one
    chain ``A``), so reading them would report a hexamer as one chain. Clean it first with
    :func:`clean_assembly`.
    """
    chains: dict[str, list[tuple[int, str, str]]] = {}
    n_models = 0
    for line in Path(pdb).read_text(encoding="utf-8").splitlines():
        rec = _record(line)
        if rec == "MODEL":
            n_models += 1
            if n_models > 1:
                raise ValueError(
                    f"{pdb} has several MODEL records: its chain letters name chains within a model, "
                    f"not the assembly's chains. Run clean_assembly on it first."
                )
        elif rec == "ATOM":
            key = (int(line[22:26]), line[26].strip(), line[17:20].strip())
            residues = chains.setdefault(line[21], [])
            if not residues or residues[-1] != key:
                residues.append(key)
    return chains


def assembly_chains(pdb: Path) -> list[str]:
    """Protein chain identifiers in ``pdb``, in order of first appearance (see :func:`chain_residues`)."""
    return list(chain_residues(pdb))


def verify_chains(found: Sequence[str], configured: Sequence[str], n_chains: int) -> None:
    """Raise :class:`ChainMismatch` unless the structure's chains are exactly the configured ones.

    ``found`` is what the structure has, ``configured`` is ``symmetry.equivalent_chains`` and
    ``n_chains`` is ``structure.n_chains``. Three things must agree: the configured chains must all
    exist, the structure must not hold chains the config leaves out (that would be scanning a
    subset), and the count must equal ``n_chains``. Every fault found is reported, with both sets.
    """
    faults = []
    missing = [c for c in configured if c not in found]
    extra = [c for c in found if c not in configured]
    if missing:
        faults.append(f"configured chain(s) {', '.join(missing)} are absent from the structure")
    if extra:
        faults.append(f"the structure has chain(s) {', '.join(extra)} that equivalent_chains does not list")
    if len(configured) != n_chains:
        faults.append(f"equivalent_chains lists {len(configured)} chain(s) but n_chains is {n_chains}")
    if len(found) != n_chains:
        faults.append(f"the structure has {len(found)} chain(s) but n_chains is {n_chains}")
    if faults:
        raise ChainMismatch(
            f"{'; '.join(faults)}. Structure chains: {', '.join(found) or 'none'}. "
            f"Configured equivalent_chains: {', '.join(configured)}; n_chains: {n_chains}."
        )


def verify_chain_content(
    residues: dict[str, list[tuple[int, str, str]]], chains: Sequence[str], positions: Sequence[int]
) -> None:
    """Raise :class:`ChainMismatch` unless the equivalent chains hold the same amount of structure.

    :func:`verify_chains` establishes which chains exist; this establishes that they are whole.
    Nothing in an assembly file requires its models to be copies of one another, so a truncated
    chain F would otherwise pass: the equivalent chains must have equal residue counts, and every
    configured position must resolve to exactly one residue (blank insertion code) in every one of
    them. Per-chain counts are in the message.

    **A deliberate limitation, documented rather than left to be met as a crash.** The equal-count
    rule is strict, so an assembly whose copies legitimately resolve *different* residues in
    different subunits -- a loop ordered in five chains and disordered in the sixth, which is
    ordinary in a BMC shell structure -- is refused, not scanned. Neither 3NGK nor 5D6V is such a
    structure, but somebody pointing this at their own shell protein may well have one.

    Refusing is the right default: every score in this project is the *assembly's*, computed by
    mutating all six equivalent chains in one packing run, and an asymmetric assembly scored as
    though symmetric is a number that looks fine and means nothing. The failure is loud, names the
    per-chain counts, and happens before any pose is loaded.

    What to do about it is a structural decision, not a flag: model the missing loop and prepare
    from the completed structure, narrow ``symmetry.equivalent_chains`` to the subunits that really
    are copies (and ``structure.n_chains`` with it), or relax this check in a commit that says why.
    There is deliberately no config key for it, because a key would make "score this asymmetric
    assembly as symmetric" a one-line choice rather than a reviewed one.
    """
    counts = {c: len(residues.get(c, [])) for c in chains}
    faults = []
    if len(set(counts.values())) > 1:
        faults.append("the equivalent chains hold different numbers of residues ("
                      + ", ".join(f"{c}: {n}" for c, n in counts.items()) + ")")
    for pos in positions:
        bad = [c for c in chains if sum(1 for n, i, _ in residues.get(c, []) if n == pos and is_blank_icode(i)) != 1]
        if bad:
            faults.append(f"position {pos} is not exactly one residue (blank insertion code) in chain(s) {', '.join(bad)}")
    if faults:
        raise ChainMismatch("; ".join(faults) + ". The assembly is not a set of whole copies, so nothing was scanned.")


# --------------------------------------------------------------------------------------------
# Back-mutations
# --------------------------------------------------------------------------------------------

def _check_back_mutations(pose, mutations: Sequence[BackMutationCfg], chains: Sequence[str]) -> None:
    """Refuse the whole batch unless every reversion matches the structure as it stands.

    Nothing has been mutated yet, so a fault here leaves the pose exactly as it arrived. A position
    listed twice is refused: the second check would be made against the original structure while
    the first reversion had already changed it.
    """
    positions = [m.position for m in mutations]
    repeated = sorted({p for p in positions if positions.count(p) > 1})
    if repeated:
        raise ValueError(f"back_mutations lists position(s) {', '.join(map(str, repeated))} more than once")
    for m in mutations:
        if m.to_aa.upper() not in STANDARD_AAS or m.from_aa.upper() not in STANDARD_AAS:
            raise ValueError(
                f"back-mutation at {m.position}: {m.from_aa!r} -> {m.to_aa!r}; both must be one canonical "
                f"one-letter code from {CANONICAL_AAS}"
            )
        resnums = find_equivalent_residues(pose, m.position, chains)
        actual = {c: pose.residue(i).name1() for c, i in zip(chains, resnums)}
        wrong = {c: a for c, a in actual.items() if a != m.from_aa.upper()}
        if wrong:
            found = ", ".join(f"{a} in chain {c}" for c, a in wrong.items())
            raise ValueError(
                f"back-mutation expected {m.from_aa.upper()} at {m.position} but found {found}; "
                f"the structure is not the one the config describes, so nothing was changed"
            )


def apply_back_mutations(
    pose, mutations: Sequence[BackMutationCfg], chains: Sequence[str], protocol: ScoreProtocol
) -> None:
    """Revert each crystallised mutation in ``pose``, in place, in every chain of ``chains``.

    Every reversion is checked against the structure first (``from_aa`` must be what is there, in
    every chain) and the batch is refused whole on any fault, so a failure never leaves a
    half-reverted assembly. Each reversion then goes through ``score_variant``, so it gets the same
    packing and relaxation as a scan mutation; the pose of the trial whose score was kept is adopted
    into ``pose``. If no trial produced a score there is no mutant to adopt and ``RuntimeError`` is
    raised with ``pose`` unchanged by that reversion.
    """
    _check_back_mutations(pose, mutations, chains)
    for m in mutations:
        best: list = []
        score_variant(pose, m.position, m.to_aa.upper(), chains, protocol, on_best=best.append)
        if not best:
            raise RuntimeError(
                f"back-mutation {m.from_aa}{m.position}{m.to_aa}: no trial produced a score, so there "
                f"is no mutated structure to keep"
            )
        pose.assign(best[0])
