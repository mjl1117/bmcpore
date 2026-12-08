"""The ``bmcpore`` command line.

::

    bmcpore stages
    bmcpore run <stage|all> --config PATH [--until STAGE] [--out DIR] [--force] [--dry-run]
                            [--from-file FASTA]

The stage names are the keys of :data:`bmcpore.stages.STAGES`, spelled exactly (``02_align``, not
an abbreviation or a prefixed variant). ``stages`` and ``run all`` both walk that one ordered
mapping, so the listing and the execution order cannot disagree.

Exit codes: 0 success; 1 a stage failed (message on stderr, the run stops there); 2 the command
line or the config was unusable. A dry run is a question, so it exits 0 even when a stage reports
that it could not start; the report says why.

``--from-file`` is stage 01's explicit opt-in to a committed homolog FASTA in place of the live
UniProt query. Other stages ignore it. Stage 01 otherwise reaches the network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from bmcpore.config import ConfigError, RegimeConfig, StageResult, load_config
from bmcpore.stages import STAGES, StageIO

ALL = "all"
DEFAULT_OUT = Path("out")

# Domain failures a stage is documented to raise (bad input, missing tool, failed fetch, vacuous
# selection). Anything else is a bug and propagates with its traceback.
_STAGE_ERRORS = (OSError, ValueError, RuntimeError)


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
                   help="stage 01: use this committed homolog FASTA instead of the live UniProt query")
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


def _report(res: StageResult) -> str:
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
    io = StageIO.for_regime(cfg, root=args.out, force=args.force, dry_run=args.dry_run, from_file=args.from_file)
    for name in names:
        try:
            res = STAGES[name](cfg, io)
        except _STAGE_ERRORS as exc:
            print(f"bmcpore: stage {name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(_report(res), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point of the ``bmcpore`` console script; returns the process exit code."""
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
