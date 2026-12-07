"""Content-hash manifests that let a stage decide whether its output is up to date.

A manifest ``<output>.manifest.json`` records the SHA-256 of every input file,
the stage parameters and the tool versions. Inputs are hashed by content, not
mtime, because copying files into a fresh checkout changes every mtime.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _manifest_path(output: Path) -> Path:
    return output.with_name(output.name + ".manifest.json")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _default(obj: Any) -> Any:
    """JSON hook: unwrap numpy-style scalars via ``.item()``; reject all else."""
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            value = item()
        except (TypeError, ValueError):
            value = obj
        if value is not obj and isinstance(value, (bool, int, float, str, type(None))):
            return value
    raise TypeError(
        f"manifest value of type {type(obj).__name__!r} is not JSON-serialisable; "
        "convert it to a plain int/float/str/bool/list/dict before passing it in params/tools"
    )


def _canonical(name: str, value: dict) -> dict:
    """Round-trip ``value`` through JSON so numpy scalars become native and tuples become lists.

    Key order is irrelevant to the later dict comparison; the on-disk order is
    set by ``sort_keys`` in ``write_manifest``.
    """
    try:
        return json.loads(json.dumps(value, default=_default))
    except TypeError as exc:
        raise TypeError(f"{name}: {exc}") from exc


def _hash_inputs(inputs: list[Path]) -> dict[str, str]:
    return {str(p): _sha256(Path(p)) for p in inputs}


def write_manifest(output: Path, inputs: list[Path], params: dict, tools: dict) -> Path:
    """Write ``<output>.manifest.json`` and return its path.

    Raises ``FileNotFoundError`` if an input is missing and ``TypeError`` if
    ``params``/``tools`` hold values that cannot be stored as JSON. numpy
    scalars are converted to native Python numbers rather than rejected, so a
    stage can pass computed thresholds straight in. Nothing is written on error.
    """
    data = {
        "inputs": _hash_inputs(inputs),
        "params": _canonical("params", params),
        "tools": _canonical("tools", tools),
        "written_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    path = _manifest_path(Path(output))
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def is_current(output: Path, inputs: list[Path], params: dict, tools: dict) -> bool:
    """Return True only if ``output`` exists and its manifest matches the arguments.

    Any problem (missing output, missing/corrupt manifest, missing input,
    unserialisable params) yields False, never an exception, so the caller
    simply re-runs the stage.
    """
    output = Path(output)
    if not output.exists():
        return False
    try:
        stored = json.loads(_manifest_path(output).read_text(encoding="utf-8"))
        if not isinstance(stored, dict):
            return False
        return (
            stored.get("inputs") == _hash_inputs(inputs)
            and stored.get("params") == _canonical("params", params)
            and stored.get("tools") == _canonical("tools", tools)
        )
    except (OSError, ValueError, TypeError):
        return False
