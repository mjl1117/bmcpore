# env/

A record of the environment the committed analysis ran in. This is provenance. The install
contract is `pyproject.toml`, and `pip install -e '.[dev]'` is what you run.

The export still lists packages the pipeline no longer imports. That is what makes it a record.
Nothing in the pipeline reads this file -- no module, test or script refers to it. It is here
for a person reconstructing the run, which is why an export listing packages the code no longer
imports is still worth keeping.


| File | Holds |
|---|---|
| `base.yml` | Conda environment export |
