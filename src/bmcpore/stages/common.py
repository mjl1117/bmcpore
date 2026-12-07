"""The ``io`` argument every stage's ``run()`` receives, and helpers shared by all stages."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from bmcpore.config import RegimeConfig


@dataclass(frozen=True)
class StageIO:
    """Where a stage reads and writes, and how it was invoked.

    ``out_dir``  directory for this regime's outputs (default ``out/<regime>``).
    ``force``    run even when the output is current (CLI ``--force``).
    ``dry_run``  decide and report, but write nothing and touch no network or
                 aligner (CLI ``--dry-run``).
    """

    out_dir: Path
    force: bool = False
    dry_run: bool = False

    @classmethod
    def for_regime(
        cls, cfg: RegimeConfig, root: Path = Path("out"), force: bool = False, dry_run: bool = False
    ) -> "StageIO":
        """Build the default ``StageIO`` with ``out_dir = root / cfg.regime``."""
        return cls(out_dir=Path(root) / cfg.regime, force=force, dry_run=dry_run)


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
