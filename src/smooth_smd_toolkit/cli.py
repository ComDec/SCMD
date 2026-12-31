# SPDX-License-Identifier: GPL-3.0-or-later
"""Evaluate Smooth-CDS, audit contacts or analyze a kinetic inventory."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def output_options(parser):
    parser.add_argument("--json", action="store_true", help="Print full JSON")
    parser.add_argument("-o", "--output", metavar="FILE", help="Save full JSON")


def emit(args, result, summary):
    if args.json or args.output:
        payload = json.dumps(result, indent=2, allow_nan=False)
        if args.output:
            Path(args.output).write_text(payload + "\n")
    print(payload if args.json else summary)


def _run(command, argv, prog):
    try:
        result = command(argv, prog=prog)
        return 0 if isinstance(result, dict) else result
    except (TypeError, ValueError, OSError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="scmd", description=__doc__)
    parser.add_argument(
        "--version", action="version", version=f"smooth-smd-toolkit {__version__}"
    )
    parser.add_argument(
        "command",
        choices=("eval", "audit", "kinetics"),
        help="evaluate derivatives, audit contacts, or analyze a kinetic model",
    )
    command = parser.parse_args(args[:1]).command
    if command == "eval":
        from .smooth_cds import _main as run
    elif command == "audit":
        from .smd_pin_audit import main as run
    else:
        from .equilibrium_kinetics import _main as run
    return _run(run, args[1:], f"scmd {command}")


if __name__ == "__main__":
    raise SystemExit(main())
