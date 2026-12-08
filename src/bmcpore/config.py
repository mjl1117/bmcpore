"""Regime configuration: one frozen dataclass graph, validated against its declared fields."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

import yaml


class ConfigError(ValueError):
    """Raised for unknown, missing, or malformed configuration keys."""


@dataclass(frozen=True)
class ProteinCfg:
    name: str
    uniprot: str
    uniref_cluster: str | None
    uniref_divergence_identity: float
    length: int


@dataclass(frozen=True)
class BackMutationCfg:
    """Revert a crystallised mutation to wild type (YAML keys: position, from, to)."""

    position: int
    from_aa: str = field(metadata={"key": "from"})
    to_aa: str = field(metadata={"key": "to"})


@dataclass(frozen=True)
class StructureCfg:
    pdb_id: str
    wt_pdb: str
    n_chains: int
    back_mutations: list[BackMutationCfg] = field(default_factory=list)


# Above this many sequences MUSCLE 5 switches from the accurate `-align` (PPP) to the approximate
# `-super5`. It must exceed the committed 1,082-sequence PduA set: at 1000 that set silently got
# `-super5` and a different, plausible-looking alignment (215 columns instead of 226).
DEFAULT_SUPER5_ABOVE = 5000


@dataclass(frozen=True)
class AlignmentCfg:
    aligner: str | None
    allow_pairwise_fallback: bool
    super5_above: int = DEFAULT_SUPER5_ABOVE


@dataclass(frozen=True)
class ConservationCfg:
    gap_threshold: float
    # Below this many aligned sequences, per-column Shannon entropy over 20 states is not
    # trustworthy. Stage 01 (homolog fetch) warns; stage 03 (conservation) flags rows with `low_n`. Neither refuses.
    min_sequences: int = 100


@dataclass(frozen=True)
class TargetsCfg:
    selection: str
    quantile: float
    max_admitted_fraction: float


@dataclass(frozen=True)
class RosettaCfg:
    score_function: str
    repack_radius: float


@dataclass(frozen=True)
class LigandCfg:
    name: str
    cid: int


@dataclass(frozen=True)
class RegimeConfig:
    regime: str
    protein: ProteinCfg
    structure: StructureCfg
    pore_positions: list[int]
    alignment: AlignmentCfg
    conservation: ConservationCfg
    targets: TargetsCfg
    rosetta: RosettaCfg
    ligands: list[LigandCfg]


@dataclass(frozen=True)
class StageResult:
    """Returned by every pipeline stage's ``run()``."""

    stage: str
    outputs: list[Path] = field(default_factory=list)
    skipped: bool = False
    meta: dict = field(default_factory=dict)


def _build(cls: type, data: Any, path: str) -> Any:
    if not isinstance(data, dict):
        raise ConfigError(f"{path or 'config'}: expected a mapping, got {type(data).__name__}")
    hints = get_type_hints(cls)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    prefix = f"{path}." if path else ""
    keymap = {f.metadata.get("key", n): n for n, f in fields.items()}
    for key in data:
        if key not in keymap:
            raise ConfigError(f"unknown key: {prefix}{key}")
    kwargs = {}
    for name, f in fields.items():
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        key = f.metadata.get("key", name)
        if key not in data:
            if required:
                raise ConfigError(f"missing required key: {prefix}{key}")
            continue
        kwargs[name] = _convert(hints[name], data[key], f"{prefix}{key}")
    return cls(**kwargs)


def _convert(tp: Any, value: Any, path: str) -> Any:
    if dataclasses.is_dataclass(tp):
        return _build(tp, value, path)
    if value is None:
        if type(None) in get_args(tp):
            return None
        raise ConfigError(f"{path}: null not allowed")
    if get_origin(tp) is list:
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list")
        (inner,) = get_args(tp)
        return [_convert(inner, v, f"{path}[{i}]") for i, v in enumerate(value)]
    scalars = [t for t in (get_args(tp) or (tp,)) if t is not type(None)]
    for t in scalars:
        if _is_instance(value, t):
            break
    else:
        names = " or ".join(t.__name__ for t in scalars)
        raise ConfigError(f"{path}: expected {names}, got {type(value).__name__} ({value!r})")
    # This literal exists only to REJECT machine-specific absolute paths, which keeps the
    # code machine-independent; it is deliberately exempt from the "no /Users/" rule.
    if isinstance(value, str) and "/Users/" in value:
        raise ConfigError(f"{path}: absolute path containing /Users/ is not allowed")
    return value


def _is_instance(value: Any, t: type) -> bool:
    """Strict scalar check: bool is never an int/float; int is acceptable for float."""
    if t is bool:
        return isinstance(value, bool)
    if isinstance(value, bool):
        return False
    if t is float:
        return isinstance(value, (int, float))
    return isinstance(value, t)


def load_config(path: Path | str) -> RegimeConfig:
    """Load and validate a regime YAML file."""
    with open(path) as fh:
        data = yaml.safe_load(fh)
    return _build(RegimeConfig, data, "")
