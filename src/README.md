# src/

Src layout. The installable package is `bmcpore/`; nothing else lives here.

Keeping the package under `src/` means the tests import the installed package instead of the
working directory, so a missing entry in `pyproject.toml` fails in the test run rather than in
someone else's clone.

This directory is not itself a package: it holds `bmcpore/` and this file, and nothing else.
