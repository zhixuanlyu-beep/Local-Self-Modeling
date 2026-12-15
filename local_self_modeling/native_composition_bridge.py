"""Apply two frozen ordinal menus in the real pinned IC reducer."""
import argparse
from collections import Counter
import json
from pathlib import Path
from itertools import product
from .causal_composition import FAMILIES, S, environment
from .framework_native import choose, packet
from .framework_native_control import expose
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_noise_study import assert_terminal, normalize
from .native_bounded import erase
from .native_validation import modules
from .framework_native_formation import replicate

REV = "75e2201b4bbbf484ed2bb2260581b9b8ae8368e6"
BRANCHES = ("plain", "real", "sham", "late")
ROW = 1


def lookup(net, macros, signal, rows):
    root = rows[0]
    for value in rows[1:]:
        cell = net.cell("g")
        macros.macro_connect(net, (cell, 1), root)
        macros.macro_connect(net, (cell, 2), value)
        root = (cell, 0)
    return choose(net, macros, signal, root)


def run_one(Net, macros, learned, order, x, mode, last, target):
    net = Net()
    for act, table in enumerate(learned):
        for row, y in enumerate(table):
            expose(net, macros, packet(net, macros, y, 8), f"a{act}.{row}")
    for row, y in enumerate(learned[0]):
        expose(net, macros, packet(net, macros, y, 8), f"shadow.{row}")
    normalize(net, last=last)
    # The blocked branch is disconnected before the late initial state enters.
    a = [("F", f"a0.{row}") for row in S]
    if mode == "real":
        a[ROW] = lookup(net, macros, a[ROW], [packet(net, macros, y ^ 1, 8) for y in S])
    if mode == "sham":
        shadow = lookup(net, macros, ("F", f"shadow.{ROW}"),
                        [packet(net, macros, y ^ 1, 8) for y in S])
        expose(net, macros, shadow, "shadow.after")
        erase(net, macros, "shadow.after")
    for row in S:
        if not (mode == "sham" and row == ROW):
            erase(net, macros, f"shadow.{row}")
    b = [("F", f"a1.{row}") for row in S]
    tables = a, b
    first = lookup(net, macros, packet(net, macros, x, 8), tables[order[0]])
    second = lookup(net, macros, first, tables[order[1]])
    live, witness = replicate(net, macros, second, 2, arity=8)
    expose(net, macros, witness, "pre")
    if mode == "late":
        expose(net, macros, live, "discard")
        erase(net, macros, "discard")
        live = packet(net, macros, target, 8)
    expose(net, macros, live, "out")
    normalize(net, last=last)
    pre, out = (read_ordinal(net, k, 8) for k in ("pre", "out"))
    ref = Net()
    for key, val in (("pre", pre), ("out", out)):
        if val is None:
            raise AssertionError(key)
        add_reference_ordinal(ref, key, val, 8)
    assert_terminal(net, ref)
    return pre, out


def study(upstream, last=False):
    primitive, _, _, macros = modules(upstream, REV, extra=("lafont_ic_macro_builder",))
    summary = {}
    for family in FAMILIES:
        learned = tuple(tuple(environment(family, (0,0), x, (act,)) for x in S) for act in (0,1))
        s = Counter()
        for x, order, mode in product(S, ((0,1),(1,0)), BRANCHES):
            base = environment(family, (0,0), x, order)
            at = x
            for act in order:
                y = environment(family, (0,0), at, (act,))
                at = y ^ int(act == 0 and at == ROW)
            edited = at
            pre, out = run_one(primitive.Net, macros, learned, order, x, mode, last, edited)
            expected = edited if mode == "real" else base, edited if mode in ("real", "late") else base
            if (pre,out) != expected:
                raise AssertionError((family,x,order,mode,(pre,out),expected))
            s["cases"] += 1
            s["true_port_changes"] += mode == "real" and pre != base
            s["late_output_spoofs"] += mode == "late" and out != pre
            s["sham_unchanged"] += mode == "sham" and pre == out == base
        summary[family] = dict(s)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    score = study(args.upstream, last=args.verify)
    if args.verify:
        reference = Path(__file__).parents[1] / "results/native-composition-bridge.json"
        if score != json.loads(reference.read_text()):
            raise SystemExit("alternate reducer order differs")
        print("Verified 128 native cases in alternate order")
    else:
        print(json.dumps(score, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
