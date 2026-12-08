# src/bmcpore/io/

The two mechanisms that make a stage safe to re-run: content-addressed manifests and append-only
checkpoints.

| File | Holds |
|---|---|
| `__init__.py` | Re-exports `write_manifest`, `is_current`, `RowCheckpoint` and `CheckpointError` |
| `manifest.py` | The manifest hashes a stage's inputs, parameters, tool versions and outputs, and is written last so it doubles as the commit marker |
| `checkpoint.py` | `RowCheckpoint`, an append-only CSV keyed by result identity, so a killed long run resumes without redoing finished rows |
