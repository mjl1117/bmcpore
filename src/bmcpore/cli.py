"""The ``bmcpore`` command line.

::

    bmcpore stages
    bmcpore run <stage|all> --config PATH [--until STAGE] [--out DIR] [--force] [--dry-run]
                            [--from-file FASTA] [--scope selected|all]

The stage names are the keys of :data:`bmcpore.stages.STAGES`, spelled exactly (``02_align``, not
an abbreviation or a prefixed variant). ``stages`` and ``run all`` both walk that one ordered
mapping, so the listing and the execution order cannot disagree.

Stage warnings (low depth, the pairwise fallback, degraded targets) are logged to stderr, and
every per-stage line states the degradation state it knows (``fallback_used``, ``low_n``,
``below_min_sequences``), prefixed ``DEGRADED`` when any is bad, so a degraded result cannot look
clean. ``--traceback`` re-raises a failing stage's exception instead of reducing it to one line.

Exit codes: 0 success; 1 a stage failed (message on stderr, the run stops there); 2 the command
line or the config was unusable. A dry run is a question, so it exits 0 even when a stage reports
that it could not start; the report says why.

``--from-file`` is the explicit opt-in, for stage 01 (homolog fetch), to a committed homolog FASTA in place
of the live UniProt query. Other stages ignore it. Stage 01 otherwise reaches the network.

``--scope`` picks the position set the two scoped stages work on, one of
:data:`bmcpore.stages.s08_ddg_scan.SCOPES` (``selected``, the pore positions, the default; or
``all``, every resolvable position). Stage 08 (ddG scan) names its table after it and stage 09
(docking) reads the table of the scope it is given, so one flag sets both and they cannot
disagree; stages 01-07 ignore it. An unknown scope is a usage error (exit 2) naming the valid ones,
decided against stage 08's own ``SCOPES`` so the command line cannot offer a scope the stage would
refuse.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from bmcpore.config import ConfigError, RegimeConfig, StageResult, load_config
from bmcpore.stages import STAGES, StageIO
from bmcpore.stages.s08_ddg_scan import SCOPES

ALL = "all"
DEFAULT_OUT = Path("out")

# Domain failures a stage is documented to raise (bad input, missing tool, failed fetch, vacuous
# selection). Anything else is a bug and propagates with its traceback.
_STAGE_ERRORS = (OSError, ValueError, RuntimeError)


class _StderrHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stderr`` is at emit time (so redirection and capture both work)."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value) -> None:  # StreamHandler.__init__ assigns it; the live lookup wins
        pass


def _configure_logging() -> None:
    """Emit stage warnings deliberately: one handler on the ``bmcpore`` logger, added once."""
    log = logging.getLogger("bmcpore")
    if not any(isinstance(h, _StderrHandler) for h in log.handlers):
        handler = _StderrHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    if log.level == logging.NOTSET or log.level > logging.WARNING:
        log.setLevel(logging.WARNING)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bmcpore", description="Conservation-and-design pipeline for BMC shell proteins.")
    sub = p.add_subparsers(dest="command")
    sub.add_parser("stages", help="list the pipeline stages in execution order")
    r = sub.add_parser("run", help="run one stage, or all of them in order")
    r.add_argument("stage", help=f"a stage name or '{ALL}'; see `bmcpore stages`")
    r.add_argument("--config", required=True, type=Path, help="regime YAML, e.g. configs/pdua.yaml")
    r.add_argument("--until", help="with 'all': the last stage to run (inclusive)")
    r.add_argument("--out", type=Path, default=DEFAULT_OUT,
                   help="output root; each regime writes to <out>/<regime> (default: out)")
    r.add_argument("--force", action="store_true", help="re-run stages even when their output is current")
    r.add_argument("--dry-run", action="store_true",
                   help="report what would run; write nothing, start no subprocess, make no request")
    r.add_argument("--from-file", type=Path, default=None,
                   help="stage 01 (homolog fetch): use this committed homolog FASTA instead of the live UniProt query")
    # Not argparse `choices`: the message below names the stage the scope belongs to and reads like
    # the unknown-stage error, and every usage error from this command goes through _usage_error.
    r.add_argument("--scope", default=SCOPES[0],
                   help=f"stages 08 (ddG scan) and 09 (docking): which position set to work on, one of "
                        f"{', '.join(SCOPES)} (default: {SCOPES[0]}); other stages ignore it")
    r.add_argument("--traceback", action="store_true",
                   help="on a stage failure, re-raise with the full traceback instead of a one-line message")
    return p


def _usage_error(message: str) -> int:
    print(f"bmcpore: error: {message}", file=sys.stderr)
    return 2


def _plan(stage: str, until: str | None) -> list[str] | str:
    """The stage names to run, in order, or an error message."""
    names = list(STAGES)
    valid = ", ".join(names)
    if stage != ALL and stage not in STAGES:
        return f"unknown stage {stage!r}; valid stages: {valid} (or '{ALL}')"
    if until is not None:
        if stage != ALL:
            return f"--until only applies to 'run {ALL}'"
        if until not in STAGES:
            return f"unknown stage {until!r} for --until; valid stages: {valid}"
        return names[: names.index(until) + 1]
    return names if stage == ALL else [stage]


def _state(meta: dict) -> str:
    """The degradation state a stage's meta carries, as ``[...]``; empty if it carries none."""
    def first(*keys):
        return next((meta[k] for k in keys if k in meta), None)

    fallback = first("fallback_used")
    if fallback is None and first("n_fallback_rows", "n_top_fallback") is not None:
        fallback = bool(first("n_fallback_rows", "n_top_fallback"))
    low = first("low_n_rows", "n_low_n_rows", "n_low_n_columns", "low_n")
    below = meta.get("below_min_sequences")
    parts, bad = [], False
    if fallback is not None:
        parts.append(f"fallback_used={fallback}")
        bad |= fallback is True
    if low is not None:
        parts.append(f"low_n={low}")
        bad |= not (low == 0 or low is False)
    if below is not None:
        parts.append(f"below_min_sequences={below}")
        bad |= below is True
    if not parts:
        return ""
    return ("  DEGRADED " if bad else "  ") + "[" + ", ".join(parts) + "]"


def _report(res: StageResult) -> str:
    return _summary(res) + _state(res.meta)


def _summary(res: StageResult) -> str:
    meta = res.meta
    dry = bool(meta.get("dry_run"))
    tag = f"[{res.stage}]"
    if dry:
        if meta.get("blocked_by"):
            return f"{tag} dry run: would NOT run: {meta['blocked_by']}"
        if res.skipped or meta.get("would_run") is False:
            return f"{tag} dry run: up to date; nothing to do"
        why = meta.get("rerun_reason")
        wrote = ", ".join(meta.get("would_write", []))
        return f"{tag} dry run: would run" + (f" ({why})" if why else "") + (f" -> {wrote}" if wrote else "")
    if res.skipped:
        return f"{tag} up to date; nothing to do"
    return f"{tag} done -> " + ", ".join(str(p) for p in res.outputs)


def _run(cfg: RegimeConfig, names: list[str], args: argparse.Namespace) -> int:
    io = StageIO.for_regime(cfg, root=args.out, force=args.force, dry_run=args.dry_run,
                            from_file=args.from_file, scope=args.scope)
    for name in names:
        try:
            res = STAGES[name](cfg, io)
        except _STAGE_ERRORS as exc:
            if args.traceback:
                raise
            print(f"bmcpore: stage {name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(_report(res), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``bmcpore`` console script; returns the process exit code."""
    _configure_logging()
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit as exc:  # argparse exits 2 on a usage error and 0 after --help
        return exc.code if isinstance(exc.code, int) else 2
    if args.command is None:
        _build_parser().print_usage(sys.stderr)
        return 2
    if args.command == "stages":
        print("\n".join(STAGES))
        return 0

    if args.scope not in SCOPES:
        return _usage_error(f"unknown scope {args.scope!r}; valid scopes: {', '.join(SCOPES)}")
    plan = _plan(args.stage, args.until)
    if isinstance(plan, str):
        return _usage_error(plan)
    try:
        cfg = load_config(args.config)
    except FileNotFoundError:
        return _usage_error(f"config not found: {args.config}")
    except (ConfigError, yaml.YAMLError) as exc:
        return _usage_error(f"{args.config}: {exc}")
    return _run(cfg, plan, args)


if __name__ == "__main__":
    sys.exit(main())
