# inputs/

Committed input data, one subdirectory per regime.

This is a deliberate exception to the repository's rule against committing bulk sequence data. The
live UniRef query no longer returns the set the published numbers came from — about 35 sequences
today against the 1,082 committed — so the canonical inputs are committed to keep the analysis
reproducible. Each regime's `PROVENANCE.md` records the SHA-256 of every file.
Only `pdua/` exists so far. The PduJ regime has a config but no committed inputs, so it runs from
a live fetch and its numbers are not reproducible the way PduA's are.


| Path | Holds |
|---|---|
| `pdua/` | PduA homologs, both alignments, burial coordinates, and their provenance |
