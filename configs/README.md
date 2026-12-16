# configs/

One YAML file per **regime** — a protein plus the structure, parameters and ligands the pipeline
should use for it. Every stage reads its settings from here, so running the pipeline on a new
protein means writing a new file in this directory, not editing code.

The comments in these files carry decisions that cannot be recovered from the values: why PduA and
PduJ share a homolog set, why `super5_above` is 5000, why `quantile` is a compute budget. Keep
them with the values they explain.
No module hard-codes either filename. `cli.py` names `configs/pdua.yaml` only in the help text for
`--config`, so a new regime is a new file here and a different `--config`, with no code change.


| File | Regime |
|---|---|
| `pdua.yaml` | PduA, *Salmonella enterica* serovar Typhimurium LT2 (UniProt P0A1C7, PDB 3NGK) |
| `pduj.yaml` | PduJ, same organism (UniProt H9L478, PDB 5D6V — the K25A crystal, reverted to wild type by config) |
