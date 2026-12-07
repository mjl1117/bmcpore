# Provenance of `inputs/pdua/`

These two sequence files are **committed input data, not the output of a fresh fetch.** That is a
deliberate exception to this repository's rule against committing bulk sequence data, made with the
author's explicit approval, because the live query no longer returns the set the published numbers
were computed from. This file records why, so the break in reproducibility is visible rather than
hidden.

## What the files are

| File | Content |
|---|---|
| `aligned.fasta` | The original alignment, copied byte-for-byte from the author's first analysis (`PduA_homologs_aligned.fasta`, 284,479 bytes). 1,082 records (reference + 1,081 homologs), 124 columns. SHA-256 `e9a2605bfd8f57d659b60474a0c34b9f045ec18d3e4e3c1caad98cd094f9c954`. |
| `homologs.fasta` | The same 1,082 records with every `-` removed, i.e. the unaligned input of that alignment. Reference first, 94 residues. SHA-256 `c46f18d6c1bf09aa08f5b6a0b37cdc57c9a533dda02a19bba257dfb1a41b1afc`. |

Both hold UniProtKB sequences only. Nothing here is a Rosetta artifact.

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

## How stage 01 uses this

The default is the live query. Using the committed set is an explicit opt-in
(`StageIO(from_file=Path("inputs/pdua/homologs.fasta"))`; the CLI will expose it as `--from-file`), and the stage then
writes `fetch_meta.json` with `source: committed_file`, this file's path and the input's SHA-256.
It never presents the committed set as a fresh fetch.

## Read this before treating `aligned.fasta` as a reference alignment

The notebook's own recorded output for the alignment step is `Detected aligner: None -- using
Biopython pairwise fallback` and `Alignment: 1082 sequences x 124 columns`. **`aligned.fasta` is
therefore the pairwise "pseudo-MSA", not a MUSCLE or Clustal Omega alignment.** Its signature is
visible in the file: the reference row is the ungapped 94-residue sequence right-padded with gaps
to 124 columns. This is the fallback whose compressed mutability distribution motivated the
restructure (`allow_pairwise_fallback` defaults to `false`). It is shipped because the committed
conservation table was computed from it and must remain reproducible, not because it is a good
alignment. Aligning `homologs.fasta` with a real aligner (stage 02) will give a different table.
