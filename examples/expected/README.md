# examples/expected/

Locked output for the worked example. `tests/test_worked_example.py` runs the example as a
subprocess and diffs its result against this directory, which is what stops the numbers quoted in
the top-level README from drifting away from the code.

Regenerating these files is a deliberate act. It means the example's output changed, and the diff
belongs in the same commit as whatever changed it.
The test that enforces it is `test_worked_example_matches_committed_expected_output`.


| File | Holds |
|---|---|
| `conservation_subset.csv` | The per-position table the example writes |
