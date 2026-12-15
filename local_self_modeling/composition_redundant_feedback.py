"""Compare simultaneous same-event report redundancy under one bit fault."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from .composition_delivery_feedback import game
from .composition_no_reset import cases
from .composition_online_delivery import online


def study():
    hist = Counter()
    witnesses = {}
    for laws, menu in cases():
        expected, _ = online(laws, menu)
        ds = [game(laws, menu, 1, n)[0] for n in (1,2,3)]
        if ds[-1] != expected:
            raise AssertionError("three reports should match the noiseless minimax depth")
        ranked = [float('inf') if d is None else d for d in ds]
        if ranked != sorted(ranked, reverse=True):
            raise AssertionError("discarding reports should never improve on full information")
        label = "/".join("impossible" if d is None else str(d) for d in ds)
        hist[label] += 1
        if ds[1] is None:
            witnesses.setdefault("two_fail", dict(laws=laws, menu=menu, commands=ds))
        elif ds[0] != ds[1]:
            witnesses.setdefault("two_help", dict(laws=laws, menu=menu, commands=ds))
    return dict(total=sum(hist.values()), command_depths_1_2_3_reports=hist, witnesses=witnesses)


def render():
    return json.dumps(study(), indent=2, sort_keys=True)+"\n"


if __name__ == "__main__":
    p = ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    path = Path(__file__).resolve().parents[1]/"results/composition-redundant-feedback.json"
    data = render()
    if args.verify:
        if path.read_text() != data:
            raise SystemExit("redundant feedback replay mismatch")
        print("Verified redundant feedback results")
    else:
        path.write_text(data)
