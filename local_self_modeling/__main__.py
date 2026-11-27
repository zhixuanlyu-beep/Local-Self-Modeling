"""Command-line entry point for generating and verifying v1 evidence."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError
import sys

from .evidence import encode_report, read_report, verify_report
from .experiment import generate_report
from .formation import generate_formation_report, verify_formation_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="generate the complete experiment report")
    run.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="replay and check an experiment report")
    verify.add_argument("report", type=Path)
    for command in (run, verify):
        command.add_argument("--study", choices=("baseline", "formation", "validation"), default="baseline")
        command.add_argument("--upstream", type=Path, help="pinned upstream checkout for validation")
    args = parser.parse_args(argv)

    try:
        if args.study == "validation":
            from .validation import build_report, read_validation, verify_validation, write_validation

            if args.upstream is None:
                parser.error("--study validation requires --upstream")
            if args.command == "run":
                evidence = build_report(args.upstream)
                write_validation(args.output, evidence)
                print(f"Wrote {evidence['summary']['total_trials']} validation trials to {args.output}")
            else:
                count = verify_validation(read_validation(args.report), args.upstream)
                print(f"Verified {count} primary conditions and auxiliary witnesses in {args.report}")
            return 0
        if args.command == "run":
            report = generate_formation_report() if args.study == "formation" else generate_report()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encode_report(report), encoding="utf-8", newline="\n")
            description = (
                "formation evidence" if args.study == "formation" else f"{len(report['cases'])} cases"
            )
            print(f"Wrote {description} to {args.output}")
        else:
            report = read_report(args.report)
            if args.study == "formation":
                count = verify_formation_report(report)
                print(f"Verified {count} local update tables and finite diagnosis in {args.report}")
            else:
                count = verify_report(report)
                print(f"Verified {count} cases and their complete traces in {args.report}")
    except (OSError, ValueError, RecursionError, KeyError, TypeError, IndexError, CalledProcessError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
