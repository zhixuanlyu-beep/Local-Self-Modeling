"""Fail-closed audit of the accumulated native IC campaign checkpoint."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from . import native_composition_bridge as bridge, causal_composition as oracle

FAMILIES = ("reversible", "lossy")
BIASES = range(8)


def independent_gate(kind, cmd, start, bias):
    lo, mid, hi = map(int, reversed(f"{start ^ bias:03b}"))
    if kind == "reversible":
        digits = (lo ^ (mid * hi), mid, hi) if cmd == 0 else (hi, lo, mid)
    else:
        digits = (mid * hi, mid, hi) if cmd == 0 else (lo, mid, max(lo, mid))
    return sum(bit * mul for bit,mul in zip(digits, (1,2,4))) ^ bias


def expected_changes(f, a, b):
    # AB traverses row A[1] for start 1. BA visits it whenever B returns 1.
    # Unlike BA, the emitted change in AB can be erased by the later gate.
    out_a = independent_gate(f, 0, 1, a)
    b_normal = independent_gate(f, 1, out_a, b)
    b_changed = independent_gate(f, 1, out_a ^ 1, b)
    return int(b_normal != b_changed) + sum(independent_gate(f,1,s,b) == 1 for s in BIASES)


def audit(path, partial=False):
    data = Path(path).read_bytes()
    records = [json.loads(x) for x in data.splitlines()]
    header = {"upstream": bridge.REV, "schema":"native-composition-campaign-v1",
              "bridge":sha256(Path(bridge.__file__).read_bytes()).hexdigest(),
              "oracle":sha256(Path(oracle.__file__).read_bytes()).hexdigest()}
    if not records or records[0] != header:
        raise ValueError("checkpoint provenance mismatch")
    keys = set(product(FAMILIES,BIASES,BIASES))
    totals = {f: Counter() for f in FAMILIES}
    for row in records[1:]:
        if set(row) != {"family", "bias", "cases", "true_port_changes",
                        "late_output_spoofs", "sham_unchanged"}:
            raise ValueError(f"bad checkpoint row fields: {row!r}")
        f, (a,b) = row["family"], row["bias"]
        k = f,a,b
        if k not in keys:
            raise ValueError(f"unexpected or duplicate checkpoint key {k!r}")
        keys.remove(k)
        exp = expected_changes(*k)
        if (row["cases"],row["sham_unchanged"],row["true_port_changes"],
            row["late_output_spoofs"]) != (64,16,exp,exp):
            raise ValueError(f"checkpoint row does not match independent oracle: {k!r}")
        totals[f].update(bodies=1, cases_per_scheduler=64, native_executions=128,
                         active_visible_per_scheduler=exp, late_spoofs_per_scheduler=exp,
                         shams_unchanged_per_scheduler=16)
    if keys and not partial:
        raise ValueError(f"checkpoint incomplete: {len(keys)} bodies missing")
    return dict(complete=not keys, bodies_remaining=len(keys), families=totals,
                source=header, checkpoint_sha256=sha256(data).hexdigest())


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    print(json.dumps(audit(args.checkpoint, args.partial), indent=2, sort_keys=True))
