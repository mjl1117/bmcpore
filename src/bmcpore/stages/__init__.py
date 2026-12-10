"""Pipeline stages and the ``STAGES`` registry.

Stage interface (every stage follows it; the CLI relies on it)
--------------------------------------------------------------
Each stage module defines ``STAGE`` (its registry key, e.g. ``"02_align"``) and::

    def run(cfg: RegimeConfig, io: StageIO) -> StageResult

* ``cfg`` is the loaded regime config. ``io`` is a :class:`StageIO`: ``out_dir``
  (default ``out/<regime>``), ``force`` and ``dry_run``. ``--force`` and
  ``--dry-run`` are *stage-level* behaviour reached through ``io``, so a stage
  is the only thing that knows its own inputs, outputs and manifest; the CLI
  just builds a ``StageIO`` and calls ``run``.
* Fresh output is a no-op: the stage checks ``is_current()`` and returns
  ``StageResult(skipped=True, outputs=[existing paths])``. ``force`` skips that check.
* ``dry_run`` is a question, not an attempt: it writes nothing and starts no network request or
  subprocess (an aligner is never launched, not even for a version probe). It returns
  ``skipped=True`` when the output is current, otherwise ``skipped=False``; in both cases ``meta``
  carries ``dry_run=True`` and ``would_run``. A dry run never raises because a tool is missing: if
  the work could not start (for stage 02, alignment: no aligner and no fallback opt-in) it returns
  ``would_run=False`` with the reason in ``meta["blocked_by"]``. Because tools are not probed,
  currency is judged against the tools recorded in the existing manifest, and ``meta["tool_check"]``
  says so. Invariant: ``StageResult.outputs`` lists only files that exist, so a dry run that
  would write returns ``outputs=[]`` and puts the planned paths in ``meta["would_write"]``.
* The manifest is written last and is the commit marker: a stage deletes the
  old manifest before replacing outputs, so a crash never leaves a manifest
  vouching for different bytes.
* The manifest hashes the outputs as well as the inputs, so an artifact edited
  after the stage ran is not current and the stage re-runs. A stage that writes
  more than one artifact passes them all as ``outputs=`` to *both*
  ``write_manifest`` and ``is_current``; the default (``None``) covers the
  single primary output only.

Adding a stage
--------------
Append one import and one entry below, keeping pipeline order. Nothing else here changes.
"""
from __future__ import annotations

from collections.abc import Callable

from bmcpore.config import RegimeConfig, StageResult
from bmcpore.stages import s01_fetch_homologs, s02_align, s03_conservation, s04_select_targets, s05_coevolution, s06_prepare_structure, s07_ligand_params, s08_ddg_scan, s09_dock_ligands
from bmcpore.stages.common import StageIO, invalidate, manifest_path_for

StageFn = Callable[[RegimeConfig, StageIO], StageResult]

STAGES: dict[str, StageFn] = {
    s01_fetch_homologs.STAGE: s01_fetch_homologs.run,
    s02_align.STAGE: s02_align.run,
    s03_conservation.STAGE: s03_conservation.run,
    s04_select_targets.STAGE: s04_select_targets.run,
    s05_coevolution.STAGE: s05_coevolution.run,
    s06_prepare_structure.STAGE: s06_prepare_structure.run,
    s07_ligand_params.STAGE: s07_ligand_params.run,
    s08_ddg_scan.STAGE: s08_ddg_scan.run,
    s09_dock_ligands.STAGE: s09_dock_ligands.run,
    # append new stages here, in pipeline order
}

__all__ = ["STAGES", "StageFn", "StageIO", "invalidate", "manifest_path_for"]
