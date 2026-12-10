"""The ``io`` argument every stage's ``run()`` receives, and helpers shared by all stages."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from bmcpore.config import RegimeConfig


@dataclass(frozen=True)
class StageIO:
    """Where a stage reads and writes, and how it was invoked.

    ``out_dir``  directory for this regime's outputs (default ``out/<regime>``).
    ``force``    run even when the output is current (CLI ``--force``).
    ``dry_run``  decide and report, but write nothing and touch no network or
                 aligner (CLI ``--dry-run``).
    ``from_file`` explicit opt-in (CLI ``--from-file``) for stage 01 (homolog fetch) to use a
                 committed homolog FASTA instead of the live UniProt query.
                 ``None`` (the default) means the live query; a committed file
                 is never preferred silently. Other stages ignore it.
    ``scope``    which position set the scoped stages work on (CLI ``--scope``), one of
                 :data:`bmcpore.stages.s08_ddg_scan.SCOPES`. Stage 08 (ddG scan) names its table
                 after it and stage 09 (docking) reads the table of the scope it is given, so the
                 two must agree; stages 01-07 ignore it. ``run()`` on those two still takes a
                 ``scope`` argument, which wins when it is passed -- this is the value used when it
                 is not, and it is what the registry entry runs under.
    """

    out_dir: Path
    force: bool = False
    dry_run: bool = False
    from_file: Path | None = None
    scope: str = "selected"

    @classmethod
    def for_regime(
        cls,
        cfg: RegimeConfig,
        root: Path = Path("out"),
        force: bool = False,
        dry_run: bool = False,
        from_file: Path | None = None,
        scope: str = "selected",
    ) -> "StageIO":
        """Build the default ``StageIO`` with ``out_dir = root / cfg.regime``."""
        return cls(out_dir=Path(root) / cfg.regime, force=force, dry_run=dry_run, from_file=from_file,
                   scope=scope)


def manifest_path_for(output: Path) -> Path:
    """Path of ``output``'s manifest; identical to what ``write_manifest`` returns."""
    output = Path(output)
    return output.with_name(output.name + ".manifest.json")


def invalidate(output: Path) -> None:
    """Delete ``output``'s manifest so a crash mid-write cannot leave one vouching for new bytes.

    Call after the new content is ready and before the first output file is
    replaced; the manifest is written last and is the commit marker.
    """
    manifest_path_for(output).unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    """Write ``data`` as sorted, indented JSON atomically (temp file, then rename)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_csv(path: Path, df: pd.DataFrame, index: bool = True) -> None:
    """Write ``df`` as CSV atomically (temp file, then rename). NaN is written as an empty cell."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_csv(tmp, index=index)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
