# inputs/pdua/

Canonical inputs for the PduA regime. `PROVENANCE.md` is the authority on where each file came
from and what its SHA-256 is.

Both alignments are committed on purpose. The comparison between them is the evidence for refusing
the pairwise fallback, and it is only reproducible if both are here.
Nothing in `src/bmcpore/` reads this directory by path. Stages take these files through the CLI's
`--from-file`, so using the canonical inputs is a choice the caller makes rather than a default
baked into the code.


| File | Holds |
|---|---|
| `homologs.fasta` | 1,082 sequences from the UniRef50 cluster, length-filtered and deduplicated |
| `aligned_muscle5.fasta` | The canonical alignment: MUSCLE 5 `-align`, 226 columns |
| `aligned_legacy_pseudomsa.fasta` | The superseded pairwise pseudo-MSA, kept for the comparison |
| `burial_3ngk.csv` | Per-residue neighbour counts computed from the 3NGK hexamer |
| `PROVENANCE.md` | Source, date, command and SHA-256 for each file above |
