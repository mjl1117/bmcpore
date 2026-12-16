# docs/plans/

Implementation plans, each written against an approved design document in `docs/design/` and each
broken into tasks that end in something independently testable.

A plan holds the decisions an implementer cannot make alone: which files, which signatures, which
values from the design, and which test proves each task. It is not a transcript of the code. Where
a plan and the design disagree, the design is the authority.
The workspace a plan is executed in is gitignored, so the plan committed here is the only record
of the work that survives in the repository.


| File | Implements |
|---|---|
| `2026-12-08-rosetta-docking-stages.md` | Stages 06–09 of `docs/design/2026-12-08-rosetta-stages-design.md`: structure preparation, ligand parameterisation, saturation ddG, tiered pore docking |
