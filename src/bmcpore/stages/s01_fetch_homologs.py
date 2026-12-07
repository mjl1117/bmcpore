"""Stage 01: fetch the reference and its UniRef cluster members from UniProt.

Output: ``homologs.fasta`` with the reference first, then the length-filtered,
deduplicated homologs. UniProt content can change over time and is not part of
the manifest, so a stale-but-present output is only refreshed with ``--force``.
"""
from __future__ import annotations

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.fasta import write_fasta
from bmcpore.io import is_current, write_manifest
from bmcpore.stages.common import StageIO, invalidate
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


def run(cfg: RegimeConfig, io: StageIO) -> StageResult:
    """Fetch and filter homologs; no-op when current. See ``bmcpore.stages`` for ``io``."""
    prot = cfg.protein
    if prot.uniref_cluster is None:
        raise ValueError(f"{STAGE}: protein.uniref_cluster is null in the {cfg.regime} config; nothing to fetch")
    out = io.out_dir / OUTPUT
    params = {
        "uniprot": prot.uniprot,
        "uniref_cluster": prot.uniref_cluster,
        "max_seqs": None,
        "reference_length": prot.length,
        "len_low": LEN_LOW_FACTOR,
        "len_high": LEN_HIGH_FACTOR,
    }
    fresh = not io.force and is_current(out, [], params, {})
    if fresh:
        return StageResult(STAGE, [out], skipped=True, meta={"dry_run": io.dry_run, "would_run": False})
    if io.dry_run:
        return StageResult(
            STAGE, [], skipped=False,
            meta={"dry_run": True, "would_run": True, "would_write": [str(out)]},
        )

    ref_header, ref_seq = fetch_reference(prot.uniprot)
    if len(ref_seq) != prot.length:
        raise FetchError(
            f"config protein.length is {prot.length} but UniProt entry {prot.uniprot} has {len(ref_seq)} residues"
        )
    members = fetch_cluster_members(prot.uniref_cluster, exclude=prot.uniprot, max_seqs=None)
    kept = filter_homologs(members, ref_len=len(ref_seq))

    io.out_dir.mkdir(parents=True, exist_ok=True)
    invalidate(out)
    write_fasta(out, [(ref_header, ref_seq), *kept])
    write_manifest(out, [], params, {})
    return StageResult(
        STAGE, [out], skipped=False,
        meta={"dry_run": False, "would_run": True, "reference": prot.uniprot,
              "n_fetched": len(members), "n_kept": len(kept)},
    )
