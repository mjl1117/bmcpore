# env/

A record of the environment the committed analysis ran in. This is provenance. The install
contract is `pyproject.toml`, and `pip install -e '.[dev]'` is what you run.

The export still lists packages the pipeline no longer imports. That is what makes it a record.

| File | Holds |
|---|---|
| `base.yml` | Conda environment export |
