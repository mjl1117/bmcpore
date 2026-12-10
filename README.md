# bmcpore

Per-residue conservation and coevolution analysis for bacterial microcompartment (BMC) shell
proteins, built as numbered, idempotent, content-addressed pipeline stages. Its job is to narrow
a 94-residue shell protein down to the positions worth putting through saturation mutagenesis and
ligand docking.

The worked target is **PduA** from *Salmonella enterica* serovar Typhimurium LT2
(UniProt [P0A1C7](https://www.uniprot.org/uniprotkb/P0A1C7), PDB
[3NGK](https://www.rcsb.org/structure/3NGK)), the hexameric shell protein whose central pore
admits 1,2-propanediol into the Pdu microcompartment.

## Why this exists

The Pdu microcompartment exists to keep propanal contained. 1,2-propanediol has to get in,
propanal is toxic and volatile and has to stay put long enough to be consumed, and propanoate
leaves. All of that traffic goes through the pore at the centre of each BMC-H hexamer.

So the question is whether the pore's selectivity is set by its sequence — the residues that line
it, and the ones upstream that hold the lining in place. If it is, the pore can be engineered.

Testing that takes saturation mutagenesis and ligand docking at each candidate position against
each of the three metabolites. That is too expensive to run across all 94 residues, so something
has to choose the positions. That is what this repository does: conservation and coevolution
across the BMC-H family reduce the protein to the positions where substitution is both plausible
and likely to change the pore, and that set is the input to the docking work.

Coevolution is here for the same reason, and so is epistasis. They show which positions move
together, which is how you arrive at a hypothesis worth testing. They do not test it. Docking a
substrate into a mutant pore is what tests it.

## Residue numbering convention

State this once and rely on it everywhere:

> **`residue_num` is 1-based and counts ungapped residues of the reference sequence.
> `msa_col` is the 0-based alignment column of that residue.**
> They are not off by one from each other: `msa_col != residue_num - 1` as soon as the reference
> has a gap to its left. Every table in this repository is indexed by `residue_num`; every
> operation on an alignment matrix uses `msa_col`.

## PyRosetta is not included and is not redistributable

**No PyRosetta code, Rosetta database file, weight set or `.params` file is committed here, and
none ever will be.** PyRosetta is separately licensed and you must obtain your own copy from the Rosetta Commons. It
is free for non-commercial users — academic institutions, non-profits and government — while
commercial use, including fee-for-service work by academic users, requires a paid licence from the
University of Washington CoMotion office (`license@uw.edu`).

- Download: https://rosettacommons.org/download/ (PyRosetta builds are also at https://www.pyrosetta.org)
- Licence text: https://docs.rosettacommons.org/docs/latest/LICENSE

The mechanism changed recently: as of a 2024 licensing update the non-commercial licence is
reported in Rosetta Commons forum guidance to come with the download rather than requiring a
separate form, but sources conflict and older University of Washington pages still describe a form. Confirm the current terms on the official download page rather
than relying on this paragraph.

Stages 01–05 need no PyRosetta: they are pure sequence and coordinate analysis using numpy, pandas,
scipy and Biopython. Stage 06 needs it only when the config lists `structure.back_mutations` (PduJ's
5D6V is the K25A crystal); PduA has none and prepares its structure without a licence. The `rosetta:`
block in each config is read by stage 06 for those back-mutations and is otherwise reserved for the
ddG stages described under *What is not here yet*. The licence is yours to obtain.

## Install

```bash
git clone https://github.com/mjl1117/bmcpore.git && cd bmcpore
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
pytest
```

The suite is offline by default. Network tests are marked and deselected (`pytest -m network`, 11
tests, hits UniProt, RCSB and PubChem); the stage-02 round trip is marked slow and needs MUSCLE 5 on `PATH`
(`pytest -m slow`, about four minutes). `docs/testing.md` covers the environments in detail,
including how to run the suite when pytest and Biopython live in different conda environments.

External aligners are optional for the test suite and required only to regenerate an alignment:
MUSCLE 5 (preferred) or Clustal Omega.

## Worked example

Runs offline in about a second, against a committed 50-sequence subset (output abridged; the
conserved-positions table and two rows of each table below are omitted):

```
$ python examples/worked_example.py
alignment : pdua_aligned_subset.fasta: 50 sequences x 121 columns
reference : P0A1C7 (row 18), 94 residues
table     : 94 rows -> conservation_subset.csv
mean mutability 0.2277; 0 positions at or above the 0.5 gap threshold

Most mutable positions:
            ref_aa  mutability  gap_fraction  n_aa_types
residue_num
93               S      0.8144           0.1          14
94               Q      0.7522           0.0          12
82               T      0.7386           0.0          13
...

Pore positions from the config:
            ref_aa  mutability  gap_fraction  n_aa_types
residue_num
37               K       0.616           0.0          10
40               S       0.403           0.0           6

Note: 50 sequences is below conservation.min_sequences=100. This subset is illustrative,
not a result; the analysis uses inputs/pdua/aligned_muscle5.fasta.
```

Three details in there are deliberate:

- **The reference is row 18, not row 0.** MUSCLE reorders its input, so the reference is located by
  matching the accession as a `|`-delimited header field — never as a substring, which would match
  a decoy header and silently renumber every residue in the table.
- **The example tells you it is not a result.** 50 sequences is below the configured
  `min_sequences` of 100, so a 20-state Shannon entropy per column is not trustworthy. The note is
  printed by the code, not written into this README.
- **Nothing here asserts anything about the pore.** K37 and S40 are printed because the config
  names them, under a heading that reports and does not judge. Whether the pore is
  unusually mutable is the question the pipeline exists to measure, so no validation test and no
  output asserts it.

`examples/expected/conservation_subset.csv` is the committed expected output, and
`tests/test_worked_example.py` runs the example as a subprocess and diffs against it, so the
numbers above cannot drift away from the code.

## The alignment method changes which residues look important

**Leave `allow_pairwise_fallback: false`.**

The analysis this replaces built its conservation profile from a pairwise pseudo-MSA: each homolog
aligned to the reference on its own, then stacked into a matrix. The result is shaped exactly like
a multiple sequence alignment, but no column in it is a claim about homology across the set.

On the same 1,082 sequences that changes the answer. The ratio of mean mutability at the pore
positions to everywhere else — the quantity target selection runs on — is **1.253** from the
pseudo-MSA and **2.272** from a real MUSCLE 5 alignment. In one the pore looks about as variable
as the rest of the protein; in the other it looks markedly more variable. Nothing in the first
file tells you which one you are holding.

An independent measurement says the same thing. Against burial computed from the 3NGK hexamer, the
MUSCLE alignment recovers the expected relationship that buried residues are more conserved:
Spearman ρ = −0.3041, p = 0.0038, with the buried tercile at mean mutability 0.128 against 0.304
for the exposed tercile (Mann-Whitney p = 0.0157). The pseudo-MSA recovers the monotone trend
(ρ = −0.2376, p = 0.0250) but fails the tercile comparison (0.483 against 0.561, Mann-Whitney
p = 0.0881). The leg that fails is the effect size, not the trend, so the claim is that narrow
one and not "the pseudo-MSA misses the coupling". `tests/test_biology.py` pins the asymmetry, and
the underlying numbers are in `inputs/pdua/PROVENANCE.md`.

If no aligner is found, stage 02 raises rather than substituting the pairwise path. Opting in sets
`fallback_used=True` in the alignment metadata, carries it as a column on every downstream
conservation row, and makes the CLI prefix the affected stage line with `DEGRADED`.

## Pipeline architecture

Six stages, run individually or in order:

```bash
bmcpore stages                                        # list them in execution order
bmcpore run --config configs/pdua.yaml all --dry-run  # what would run; writes nothing

# Each stage consumes the previous stage's output, so start at 01. Using --from-file here
# avoids the live UniProt query, which no longer returns the published set (see Caveats).
bmcpore run --config configs/pdua.yaml 01_fetch_homologs --from-file inputs/pdua/homologs.fasta
bmcpore run --config configs/pdua.yaml 02_align
bmcpore run --config configs/pdua.yaml 03_conservation
```

Running a later stage first gives you a usable error: stage 03 on a fresh clone exits non-zero
with `out/pdua/aligned.fasta is missing; run 02_align first`.

| Stage | Does | Key output |
|---|---|---|
| `01_fetch_homologs` | UniProt reference + UniRef50 cluster members, length-filtered, deduplicated | `homologs.fasta` |
| `02_align` | MUSCLE 5 / Clustal Omega; pairwise fallback refused unless opted in | `aligned.fasta`, `align_meta.json` |
| `03_conservation` | Per-position Shannon entropy, mutability, conservation, relative entropy | `conservation.csv` |
| `04_select_targets` | Ranks by mutability and selects the top quantile for saturation scanning | `ssm_targets.csv` |
| `05_coevolution` | Mutual information with average-product correction (MI-APC) | `mi_apc.csv`, `top_coevolving_pairs.csv` |
| `06_prepare_structure` | Fetches the RCSB biological assembly (network), cleans it to six protein chains, verifies them against the config, then applies `back_mutations` | `prepared.pdb`, `prepared_meta.json` |
| `07_ligand_params` | Fetches each ligand's PubChem 3D record (network) and runs your own Rosetta `molfile_to_params.py` on it; needs a Rosetta source release with `ROSETTA` set, not only PyRosetta | `ligands/params_index.json` (CID and hashes), `ligands/<NAME>.params` (gitignored) |

Two properties hold for every stage:

**A stage is the only thing that knows its own inputs, outputs and manifest.** The CLI builds a
`StageIO` and calls `run(cfg, io)`. Adding a stage is one import and one registry entry.

**Currency is content-addressed in both directions.** Each stage writes
`<output>.manifest.json` recording the SHA-256 of every input *and every output*, plus its
parameters and tool versions. Edit an output file after the fact — including changing one finite
number in a 94×94 matrix — and the stage notices and re-runs. Hashing inputs rather than mtimes
means a fresh clone does not invalidate everything. The manifest is written last and acts as the
commit marker, so a crash never leaves a manifest vouching for different bytes.

`--dry-run` is a question rather than an attempt: it writes nothing, starts no network request and
launches no subprocess, not even to probe an aligner version. Because tools are not probed,
currency is judged against the versions recorded in the existing manifest, and `meta["tool_check"]`
says so.

## Every degraded path is flagged in the data, not only in the log

Each flag below is written into the output files, so a degraded run stays identifiable from the
artifacts alone:

| Flag | Where | Means |
|---|---|---|
| `fallback_used` | `align_meta.json`, every `conservation.csv` row | The pairwise pseudo-MSA produced this, not a real aligner |
| `low_n` | `conservation.csv` row | Fewer aligned sequences at this column than `min_sequences` |
| `below_min_sequences` | stage meta | The whole set is smaller than `min_sequences` |
| `DEGRADED` | CLI stage line | Any of the above is bad for this stage |
| `tool_check` | dry-run meta, stage 02 | Currency was judged against recorded tool versions, not probed ones |
| `blocked_by` | dry-run meta | Why the work could not start, instead of raising |

Two of the errors you can hit are deliberate. `VacuousFilterError` is raised when the selection
admits nothing, or when it would admit nearly everything. With the shipped quantile only the first
case can fire; the second guards against a configuration that reintroduces the bug it was written
for. `ReferenceNotFound` is raised when the reference accession matches zero header fields **or
more than one**, instead of picking the first.

## Where the numbers come from

Primary literature, with the evidence for each claim tagged in `src/bmcpore/validation.py` as
`[DB]` (checked against an RCSB/PDBsum/NCBI entry), `[SUMMARY]` (checked against a bibliographic
record) or `[BRIEF]` (unverified — go and read the paper):

- Chowdhury *et al.* 2015, *PNAS* 112(10):2990–2995, [doi:10.1073/pnas.1423672112](https://doi.org/10.1073/pnas.1423672112)
  — structure-guided PduA pore mutants; selective 1,2-propanediol influx with restricted
  propionaldehyde efflux. Its pore structures (4QIG, 4RBU, 4RBV) are all **double** mutants
  carrying the K26A edge mutation alongside the pore substitution.
- Sinha *et al.* 2014, *J Mol Biol* 426(12):2328–2345, [doi:10.1016/j.jmb.2014.04.012](https://doi.org/10.1016/j.jmb.2014.04.012)
  — alanine scan of the solvent-exposed residues; K26/N29/R79 essential to shell assembly, and
  K37A/K55A reduced in function with altered permeability proposed.
- Bobik & Stewart 2021, *Curr Opin Microbiol* 62:76–83, [doi:10.1016/j.mib.2021.05.006](https://doi.org/10.1016/j.mib.2021.05.006)
- Dunn, Wahl & Gloor 2008, *Bioinformatics* 24(3):333–340 — the average-product correction used by
  stage 05.

### K37 and S40 are not equally supported, and the config treats them as equivalent anyway

S40 has direct structure-guided pore mutagenesis with flux measurements. K37 has alanine-scan
evidence of reduced function with a permeability mechanism *proposed*, and Bobik & Stewart decline
to call it pore-lining. `pore_positions` is now the five pore residues 37-41 (KIGSG), the ddG and docking scope; the
recorded 2.272 ratio is for the K37/S40 pair, not for the five. Stage 05 records that pair's `pore_pair`
from its own config key, `hypothesis_pair` (`[37, 40]` in PduA, `[36, 39]` in PduJ), not from `pore_positions`. Nothing here resolves the asymmetry; it is documented and left standing.

Eleven published residue identities, the `IGSGL` motif at 38–42, the `H + KL = log2(20)` identity,
and the PduA/PduJ identity band are asserted in `tests/test_biology.py`. These are validation
tests: each asserts something true independently of the project's hypothesis, and
`tests/test_biology.py` names what it refuses to assert — the pore/non-pore mutability ratio, the
mutability rank of K37 or S40, any frustration claim — so the exclusion sits in code a reader can
check.

Those figures *are* pinned elsewhere, in `tests/test_committed_inputs.py`, and that is a different
claim: a reproducibility regression that catches drift in the committed alignment, not an assertion
that the numbers are biologically right. If the alignment is ever regenerated, those pins and
`PROVENANCE.md` must move in the same commit.

## Caveats

- **The committed input sequences are a deliberate exception** to this repository's rule against
  committing bulk sequence data. The live UniRef query no longer returns the set the original
  numbers were computed from — it returns about 35 sequences today, against the 1,082 committed —
  so the canonical alignment is committed to keep the analysis reproducible. `PROVENANCE.md`
  records the SHA-256 of each file, so the break is visible in the repository. Run
  stage 01 against the committed set with
  `bmcpore run --config configs/pdua.yaml 01_fetch_homologs --from-file inputs/pdua/homologs.fasta`
  rather than the live query.
- **The homolog set is a BMC shell-protein family set, not PduA orthologs.** About 34% is EutM
  and 9% PduA. Reporting conservation per PduA residue number does not imply that a homolog carries
  K37 or S40; across the whole family, reference residue 40 — alignment column 117 — is 55.9% G and
  28.7% S. Tests that concern PduA
  orthologs specifically scope to the curated `GN=pduA` gene symbol, and that scope was chosen
  after the free-text description scope was found to fail, and the module records that order of
  discovery.
- **The set is highly redundant.** 89.1% of sequences have a ≥90%-identical partner, so column
  entropies are weighted toward whichever organisms were sequenced most.
  `scripts/robustness_dedup.py` recomputes the profile on clustered representatives; the ranking is
  robust (Spearman 0.987 against the full set at the >=90% identity threshold) but the absolute
  ratio moves.
- **`targets.quantile` is a compute budget, not a measurement.** It fixes how many positions get a
  stage-04 target table (42 of 94 at 0.55). No distribution calibrates it. It no longer sets the stage 08
  `selected` scope, which is the five pore residues.
- **Stage 05 replicates two defects of the original estimator on purpose**, a published number only reproduces if its
  bugs do too. The module docstring decomposes exactly what
  differs and why, with the corrected values alongside.
- Aligner output is not byte-identical across MUSCLE builds and platforms. The committed alignment
  records the build that produced it.

## What is not here yet

- **Stages 07 onward do not exist.** The PyRosetta ddG stages, the saturation scan itself and the
  ligand-aware scoring are planned and unwritten. The `rosetta:` and `ligands:` config blocks are
  reserved for them.
- **There is no Snakefile.** Stage ordering and currency are enforced by the registry and the
  manifests, not yet by a workflow engine.
- There is no packaged figure or report generation.

## Licence

MIT — see [LICENSE](LICENSE). Note that the institutional IP position for lab-affiliated code is
unresolved; treat the licence file as provisional until that is settled.
