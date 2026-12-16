# src/bmcpore/io/

The two mechanisms that make a stage safe to re-run: content-addressed manifests and append-only
checkpoints.
Imported by `align.py` and by every stage module. Nothing else in the package depends on it, so
the re-run guarantees are a property of the stages rather than of the library code.


| File | Holds |
|---|---|
| `__init__.py` | Re-exports `write_manifest`, `is_current`, `RowCheckpoint` and `CheckpointError` |
| `manifest.py` | The manifest hashes a stage's inputs, parameters, tool versions and outputs, and is written last so it doubles as the commit marker |
| `checkpoint.py` | `RowCheckpoint`, an append-only CSV keyed by result identity, so a killed long run resumes without redoing finished rows |
