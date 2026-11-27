"""Command-line entry point for generating and verifying v1 evidence."""

import argparse
from pathlib import Path
import sys

from .evidence import encode_report, read_report, verify_report
from .experiment import generate_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="generate the complete experiment report")
    run.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify", help="replay and check an experiment report")
    verify.add_argument("report", type=Path)
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            report = generate_report()
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(encode_report(report), encoding="utf-8", newline="\n")
            print(f"Wrote {len(report['cases'])} cases to {args.output}")
        else:
            count = verify_report(read_report(args.report))
            print(f"Verified {count} cases and their complete traces in {args.report}")
    except (OSError, ValueError, RecursionError) as error:
        print(f"{args.command}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
