# examples/

A runnable example that works offline against a committed 50-sequence subset, plus the expected
output it is diffed against.

The example prints a warning that its own result is not trustworthy, because 50 sequences is below
the configured `min_sequences` of 100. That warning comes from the library, not from the example
script, so it appears wherever the same condition holds.
`tests/test_worked_example.py` runs this script as a subprocess, diffs what it writes against
`expected/`, and separately asserts it completes with the network blocked. So the example is
covered as a program, not just as prose.


| Path | Holds |
|---|---|
| `worked_example.py` | The example; runs in about a second with no network access |
| `pdua_aligned_subset.fasta` | The 50-sequence alignment subset it reads |
| `expected/` | Locked expected output |
