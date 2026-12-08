"""Stage 01: obtain the reference and its homologs, and record where they came from.

Outputs: ``homologs.fasta`` (reference first) and ``fetch_meta.json``.

Two sources, never mixed up:

* **live** (default): the UniProt query for the UniRef cluster, then the length
  window and exact-sequence dedup. Results depend on the current UniRef
  release, which UniRef rebuilds; the same query returned 2,118 hits in the
  original run and 79 later. ``fetch_meta.json`` records the release, the
  resolved query and the raw and kept counts.
* **committed file**, only when ``StageIO.from_file`` is set (explicit opt-in).
  The file is taken as already filtered: it is not re-filtered or re-deduplicated,
  and ``fetch_meta.json`` says ``source: committed_file`` with the file's
  SHA-256 and provenance document, never presenting it as a fresh fetch.

If the kept set is smaller than ``conservation.min_sequences`` the stage warns loudly and records
``below_min_sequences`` in ``fetch_meta.json``; it never refuses.

Dedup follows the original notebook: the reference is not in the dedup set, so
a homolog whose sequence equals the reference's is kept. A live result is only
refreshed with ``--force``; its currency cannot see upstream changes.
"""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

from bmcpore.align import find_reference_row
from bmcpore.config import RegimeConfig, StageResult
from bmcpore.fasta import read_fasta, write_fasta
from bmcpore.io import is_current, write_manifest
from bmcpore.stages.common import StageIO, invalidate, write_json
from bmcpore.uniprot import (
    LEN_HIGH_FACTOR,
    LEN_LOW_FACTOR,
    FetchError,
    fetch_cluster_members,
    fetch_reference,
    filter_homologs,
)

STAGE = "01_fetch_homologs"
OUTPUT = "homologs.fasta"
META = "fetch_meta.json"
LIVE, COMMITTED = "live", "committed_file"

log = logging.getLogger(__name__)

_LOW_DEPTH = (
    "stage %s: only %d sequences (reference included), below conservation.min_sequences=%d. "
    "Per-column Shannon entropy over 20 states is statistically weak at this depth, so the "
    "conservation table and every SSM target ranked from it are low-confidence; stage 03 (conservation) "
    "will mark them low_n. UniRef rebuilds can shrink a cluster (this query once returned "
    "2,118 hits and later 79); use --from-file with the committed set to reproduce the "
    "published inputs."
)


def _meta_source(meta_path: Path) -> str | None:
    """The ``source`` recorded in an existing ``fetch_meta.json``, or ``None`` if unreadable."""
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data.get("source") if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _check_length(prot_length: int, acc: str, seq: str, where: str) -> None:
    if len(seq) != prot_length:
        raise FetchError(
            f"config protein.length is {prot_length} but reference {acc} in {where} has {len(seq)} residues"
        )


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Fetch (or load) and filter homologs; no-op when current. See ``bmcpore.stages`` for ``io``."""
    prot = cfg.protein
    if prot.uniref_cluster is None and io.from_file is None:
        raise ValueError(f"{STAGE}: protein.uniref_cluster is null in the {cfg.regime} config; nothing to fetch")
    out, meta_path = io.out_dir / OUTPUT, io.out_dir / META
    source = COMMITTED if io.from_file is not None else LIVE
    # `conservation.min_sequences` is deliberately NOT in these params. They decide whether the
    # stored homologs are current, and a changed value there would make a pure threshold tweak
    # re-run this stage, i.e. re-fetch LIVE against whatever UniRef release is in force today and
    # replace the canonical homolog set. That is catastrophic here: the same query returned 2,118
    # hits in the original run and 79 later. min_sequences only changes a warning and a flag, so
    # the no-op path below re-judges the stored count against the current value instead.
    params = {
        "uniprot": prot.uniprot,
        "uniref_cluster": prot.uniref_cluster,
        "max_seqs": None,
        "reference_length": prot.length,
        "len_low": LEN_LOW_FACTOR,
        "len_high": LEN_HIGH_FACTOR,
    }
    inputs: list[Path] = []
    if io.from_file is not None:
        inputs = [Path(io.from_file)]

    fresh = (
        not io.force
        and _meta_source(meta_path) == source
        # Both artifacts are hashed, so a hand-edited fetch_meta.json is stale rather than
        # trusted. On a LIVE regime that means a re-fetch, which is the fail-stale direction:
        # the recorded provenance no longer describes the stored homologs.
        and is_current(out, inputs, params, {}, outputs=[out, meta_path])
    )
    if fresh:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Re-judge the stored set against the CURRENT min_sequences without touching the network:
        # the count comes from the stored meta, so raising the threshold re-warns but never re-fetches.
        n_seq = int(meta["n_kept_homologs"]) + 1  # plus the reference
        meta = {**meta, "min_sequences": cfg.conservation.min_sequences,
                "below_min_sequences": n_seq < cfg.conservation.min_sequences}
        if meta["below_min_sequences"]:
            log.warning(_LOW_DEPTH, STAGE, n_seq, cfg.conservation.min_sequences)
        return StageResult(STAGE, [out, meta_path], skipped=True,
                           meta={**meta, "dry_run": io.dry_run, "would_run": False})
    if io.from_file is not None and not Path(io.from_file).is_file():
        raise FileNotFoundError(f"{STAGE}: --from-file {io.from_file} does not exist")
    if io.dry_run:
        return StageResult(
            STAGE, [], skipped=False,
            meta={"dry_run": True, "would_run": True, "source": source,
                  "would_write": [str(out), str(meta_path)]},
        )

    if io.from_file is None:
        info: dict = {}
        ref_header, ref_seq = fetch_reference(prot.uniprot)
        _check_length(prot.length, prot.uniprot, ref_seq, "the UniProt entry")
        members = fetch_cluster_members(prot.uniref_cluster, exclude=prot.uniprot, max_seqs=None, info=info)
        kept = filter_homologs(members, ref_len=len(ref_seq))
        records = [(ref_header, ref_seq), *kept]
        fetch_meta = {
            "source": LIVE,
            "uniprot_release": info.get("release"),
            "query": info.get("query"),
            "n_raw_hits": info.get("n_raw_hits", len(members)),
            "n_kept_homologs": len(kept),
            "input_file": None,
            "input_sha256": None,
            "provenance": None,
            "note": "live UniProt query; the result depends on the UniRef release in force when it ran",
        }
        log.info(
            "stage %s: live UniProt query (release %s) returned %d raw hits, %d kept after the length filter and dedup",
            STAGE, fetch_meta["uniprot_release"] or "unknown", fetch_meta["n_raw_hits"], len(kept),
        )
    else:
        src = Path(io.from_file)
        loaded = read_fasta(src)
        row = find_reference_row(loaded, prot.uniprot)
        _check_length(prot.length, prot.uniprot, loaded[row][1], src.name)
        records = [loaded[row], *loaded[:row], *loaded[row + 1:]]
        prov = src.parent / "PROVENANCE.md"
        fetch_meta = {
            "source": COMMITTED,
            "uniprot_release": None,
            "query": None,
            "n_raw_hits": None,
            "n_kept_homologs": len(records) - 1,
            "input_file": str(src),
            "input_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "provenance": str(prov) if prov.exists() else None,
            "note": "committed input data; not a fresh fetch. Raw hit count, query and release belong to the "
                    "original run and are in the provenance document, not re-measured here",
        }
        log.info(
            "stage %s: using the committed file %s (not a live fetch): %d homologs taken as-is, no re-filtering",
            STAGE, src, len(records) - 1,
        )
    fetch_meta.update(stage=STAGE, uniref_cluster=prot.uniref_cluster, reference=prot.uniprot)
    min_seqs = cfg.conservation.min_sequences
    fetch_meta.update(min_sequences=min_seqs, below_min_sequences=len(records) < min_seqs)
    if fetch_meta["below_min_sequences"]:
        # A warning plus a flag that travels with the data (the `low_n` flag set by stage 03, conservation), not a refusal:
        # a user may legitimately explore a small set, but must not mistake it for a robust one.
        log.warning(_LOW_DEPTH, STAGE, len(records), min_seqs)

    io.out_dir.mkdir(parents=True, exist_ok=True)
    invalidate(out)
    write_fasta(out, records)
    write_json(meta_path, fetch_meta)
    write_manifest(out, inputs, params, {}, outputs=[out, meta_path])
    return StageResult(
        STAGE, [out, meta_path], skipped=False,
        meta={**fetch_meta, "n_fetched": fetch_meta["n_raw_hits"], "n_kept": fetch_meta["n_kept_homologs"],
              "dry_run": False, "would_run": True},
    )
