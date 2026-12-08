# Provenance of `inputs/pdua/`

These sequence files are **committed input data, not the output of a fresh fetch.** That is a
deliberate exception to this repository's rule against committing bulk sequence data, made with the
author's explicit approval, because the live query no longer returns the set the published numbers
were computed from. This file records why, so the break in reproducibility is visible rather than
hidden.

## The three files and their jobs

| File | Job | SHA-256 |
|---|---|---|
| `homologs.fasta` | **The true starting point.** The 1,081 homologs plus the PduA reference (1,082 records, reference first, 94 residues), unaligned. Made from the original alignment by removing every `-`. | `c46f18d6c1bf09aa08f5b6a0b37cdc57c9a533dda02a19bba257dfb1a41b1afc` |
| `aligned_muscle5.fasta` | **The canonical scientific alignment.** MUSCLE 5.3 alignment of `homologs.fasta`: 1,082 records x 226 columns, reference at row 162. Every downstream conservation and mutability value should come from this file. | `4a8d5540228fac1bcb45b602dddad070dfa3f1d6acae3015f4bc53ed3846974f` |
| `aligned_legacy_pseudomsa.fasta` | **Fidelity check only.** The notebook's original alignment, copied byte-for-byte (284,479 bytes; 1,082 x 124). It is the pairwise pseudo-MSA, not a real alignment. Its sole job is to let `scripts/verify_conservation.py` prove that `bmcpore.conservation` computes what the notebook computed. | `e9a2605bfd8f57d659b60474a0c34b9f045ec18d3e4e3c1caad98cd094f9c954` |

All three hold UniProtKB sequences only. Nothing here is a Rosetta artifact.

## Read this first: the originally computed conservation table used the fallback aligner

The notebook's recorded output for its alignment step is `Detected aligner: None -- using Biopython
pairwise fallback` and `Alignment: 1082 sequences x 124 columns`. No MUSCLE or Clustal Omega was
installed, so the originally computed conservation table was built on a pairwise pseudo-MSA: each
homolog aligned to the reference separately and right-padded with gaps (the reference row visibly
ends in 30 padding gaps). This was found during packaging, when the pipeline's aligner dispatch was
rebuilt to refuse that fallback unless asked. It is the same artifact that let a `mutability >= 0.20`
filter admit 92 of 94 positions, which the legacy file reproduces (`tests/test_committed_inputs.py`).

Re-aligning the same 1,082 sequences with MUSCLE 5.3 strengthened the result. Positions are the
`pore_positions` in `configs/pdua.yaml` (37 and 40); non-pore is the other 92 positions.
Mutability is `bmcpore.conservation`'s `H / log2(20)`.

| | legacy pseudo-MSA | MUSCLE 5.3 (`-align`) |
|---|---|---|
| columns | 124 | 226 |
| pore mean mutability | 0.6613 | 0.5158 |
| non-pore mean mutability | 0.5280 | 0.2271 |
| pore / non-pore ratio | 1.253 | 2.272 |
| S40 mutability rank | 38/94 | 18/94 |
| positions with mutability >= 0.20 | 92/94 (97.9%) | 43/94 (45.7%) |

The pseudo-MSA inflates non-pore mutability about 2.3-fold, which compresses the contrast the
analysis exists to measure; the ratio moves from 1.253 to 2.272. Rosetta ddG values are
alignment-independent (they come from structures and the scoring function, not from conservation),
so they are unaffected by this correction. Only quantities derived from the conservation table are
affected.

Consequence for `scripts/verify_conservation.py`: its r = 1.000000 bar now proves "this code
computes what the notebook computed", not "these are the right numbers", and it refuses to run on
`aligned_muscle5.fasta`, because the committed CSV was computed from the pseudo-MSA.

## How `aligned_muscle5.fasta` was produced

Tool: MUSCLE, `muscle -version` printing exactly

```
muscle 5.3.osxarm64 []
```

Command, from the repository root, default thread count:

```
muscle -align inputs/pdua/homologs.fasta -output inputs/pdua/aligned_muscle5.fasta
```

This took a few minutes on a loaded machine and was run twice; the two outputs were byte-identical.
Input order and headers are those of `homologs.fasta`; MUSCLE reorders the rows (the reference moves
from row 0 to row 162), which is why the reference is located by `find_reference_row` and never by
position. Every sequence is unchanged when gaps are removed.

Stage 02 (alignment) reproduces it. With the shipped `configs/pdua.yaml` (`alignment.super5_above: 5000`, so
1,082 sequences use `-align`), running stage 01 (homolog fetch) with `--from-file inputs/pdua/homologs.fasta` and then
stage 02 writes an `aligned.fasta` that is **byte-identical** to `aligned_muscle5.fasta` (226 columns,
reference at row 162, `fallback_used: False`). `tests/test_committed_inputs.py` checks exactly that
(`pytest -m slow`, about five minutes, deselected by default).

Byte-identity is expected only for the recorded MUSCLE build (`muscle 5.3.osxarm64 []`) on an
equivalent platform: a different MUSCLE build or CPU architecture may produce different bytes from
the same input, and a `pytest -m slow` mismatch elsewhere is a difference in the aligner build, not
evidence that the committed file is wrong. The platform-independent check is the scientific one: the
conservation figures in the table above, which `tests/test_committed_inputs.py` recomputes from the
committed alignment on every default run.

An earlier value, `super5_above: 1000`, made stage 02 silently choose MUSCLE's approximate `-super5`
for this set, giving a different alignment (215 columns, reference at row 60) with no warning. The
config now carries a comment explaining the trade-off, and a fast test pins that `super5_above` is at
least the size of the committed set.

## How the set was originally obtained

UniProt REST `/uniprotkb/stream`, `format=fasta`, no sequence cap, with this query string verbatim:

```
(uniref_cluster_50:{cluster_id}) NOT (accession:{exclude_accession})
```

with `cluster_id = UniRef50_P0A1C7` and `exclude_accession = P0A1C7` (PduA, *Salmonella
typhimurium* LT2). The run returned **2,118 raw hits**; the length window (56-150 aa, i.e.
0.60-1.60 x 94) kept 2,098, and exact-sequence dedup left **1,081 homologs**, plus the reference
= 1,082 records. The committed file is consistent with those counts: 1,081 homologs, all 56-121 aa,
all distinct.

## What the set actually is: a BMC shell-protein family, not PduA orthologs

The file is named "PduA homologs" because that is what the query was seeded with, but the original
UniRef50 cluster was far looser than that. Counting the protein names in the 1,081 homolog headers
(the reference excluded; name-pattern counts, so approximate at the margins):

| group (name matches) | records | share |
|---|---|---|
| EutM (ethanolamine utilisation) | 366 | 33.9% |
| generic "BMC domain-containing / BMC domain protein" | 292 | 27.0% |
| "Bacterial microcompartment protein homohexamer" | 122 | 11.3% |
| carboxysome shell (CcmK, CsoS1, CcmL/EutN, CO2-concentrating, major shell 1A) | 116 | 10.7% |
| PduA | 101 | 9.3% |
| "Microcompartment(s) protein" | 64 | 5.9% |
| other | 20 | 1.9% |

PduA proteins are about 9% of the set; EutM is the largest named group. The set spans three
microcompartment systems (Pdu, Eut and carboxysome). It is a **family-level** sample across the BMC
fold, so every conservation and mutability value computed from it is a family-level measurement, not
an ortholog-level one. That is a defensible basis for a substitution-tolerance analysis, arguably a
stronger one than orthologs alone, but it is a different thing from what "PduA homologs" suggests,
and anyone reading the conservation table should assume family-level sampling.

Everything in the table is measurable from `homologs.fasta` itself. Run from the repository root:

```
python - <<'PY'
import re, collections
heads = [l[1:] for l in open("inputs/pdua/homologs.fasta") if l.startswith(">")][1:]  # drops the reference
rules = [("EutM", "EutM"), ("PduA", "PduA"), ("carboxysome", "(?i)carboxysome|CcmK|CcmL|CsoS|carbon dioxide"),
         ("generic BMC domain", "BMC domain"), ("homohexamer", "homohexamer"), ("Microcompartment(s)", "Microcompartment")]
c = collections.Counter()
for h in heads:
    name = re.sub(r"^\S+\s+|\s+OS=.*$", "", h)
    c[next((g for g, p in rules if re.search(p, name)), "other")] += 1
for g, k in c.most_common(): print(f"{k:5d} {100*k/len(heads):5.1f}%  {g}")
PY
```

Groups are assigned in the order listed, first match wins. Database of origin, from the same
headers: 1,078 of the 1,082 records are TrEMBL (`tr|`) and 4 are Swiss-Prot (the reference and 3
homologs); `grep -c '^>tr|' inputs/pdua/homologs.fasta` gives the 1,078.

## Why it is committed instead of fetched

The 2,118 -> 79 drop has two independent causes, and the chain reconciles:

```
2,118 UniProtKB hits (original run, broader cluster, before deletions)
  -> 215 UniRef50_P0A1C7 members today
  -> 79 live UniProtKB entries (the API's own X-Total-Results, release 2026_04)
  -> 34 after the length filter and dedup (stage 01, live)
```

1. **UniProt deleted most of the entries.** In a 10-accession sample drawn from this alignment's own
   headers, 6 are now `entryType: "Inactive"` with `inactiveReasonType: "DELETED"` and
   `deletedReason: "Not part of a reference proteome"`, with no merge or demerge targets, so those
   sequences are not reachable under new accessions. They survive only in UniParc-backed UniRef
   records, which is why the UniRef cluster (215) is larger than the live UniProtKB result (79).
   This fits the composition above: non-reference-proteome TrEMBL is what UniProt pruned.
2. **UniRef reclustered.** Today `UniRef100_P0A1C7` has 37 members, `UniRef90_P0A1C7` 210 and
   `UniRef50_P0A1C7` 215; no larger cluster containing P0A1C7 exists, so nothing migrated. The
   cluster boundary at the time of the original run was simply much looser (and, per the table
   above, joined PduA to EutM and carboxysome shell proteins).

The deletion sample and the cluster sizes in this section were traced against the UniProt REST API
during review of this repository on 2026-12-07; they are recorded here as findings, not re-measured
by the pipeline, and UniProt can change them again. The 79 and the 34 are what stage 01 reports
live today.

The conservation table, the `mutability >= 0.20` threshold and the pore ratio of 2.272 all rest on
the 1,081-sequence set. Re-deriving them from 34 sequences changes every number; entropy estimated
from 34 homologs is a weaker estimate, not a smaller version of the same one. So the original set
is kept as data, and the live fetch is kept as the default so that nobody mistakes one for the
other.

## How stage 01 uses these

The default is the live query. Using the committed set is an explicit opt-in
(`StageIO(from_file=Path("inputs/pdua/homologs.fasta"))`; the CLI will expose it as `--from-file`), and the stage then
writes `fetch_meta.json` with `source: committed_file`, the file's path and its SHA-256.
It never presents the committed set as a fresh fetch.

## What changed the K37-S40 coevolution number (and what did not)

The pore-pair MI-APC that earlier weighted an epistasis model (0.1894) was computed on the legacy
pseudo-MSA *and* with a different estimator (21-letter alphabet with the gap as a state, 0.5
pseudocount, gap-heavy columns dropped). Stage 05 (coevolution) uses a plug-in estimator over the 20 standard
residues on the reference columns. Measured 2x2 (reference columns only):

| K37-S40 MI-APC | pseudo-MSA | MUSCLE 5.3 |
|---|---|---|
| old estimator | 0.1929 | 0.1672 |
| stage 05 estimator | 0.2505 | 0.2455 |

The legacy pipeline end to end (its gap filter, on the pseudo-MSA) reproduces the published value
exactly (0.1894). Under the old estimator the alignment also moves the value only slightly and in the
same direction (-0.026). The old-estimator row replicates two legacy defects on purpose (see the
docstring). Raw MI is strongly alignment-dependent (1.3285 vs 0.7672 bits) but APC removes almost all of
that, so the move from 0.1894 to 0.2455 is mostly the estimator, not the alignment. APC also depends
on the column set (0.1889 over all 226 MUSCLE columns). Full discussion in the docstring of
`src/bmcpore/coevolution.py`; pinned by `tests/test_coevolution.py::test_k37_s40_apc_decomposition_is_pinned`.
