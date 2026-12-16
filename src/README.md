# src/

Src layout. The installable package is `bmcpore/`; nothing else lives here.

Keeping the package under `src/` means the tests import the installed package instead of the
working directory, so a missing entry in `pyproject.toml` fails in the test run rather than in
someone else's clone.

This directory is not itself a package. The only things committed here are `bmcpore/` and this
file; an editable install also leaves a gitignored `bmcpore.egg-info/` beside them, which is why
`ls src/` shows three entries rather than two.
