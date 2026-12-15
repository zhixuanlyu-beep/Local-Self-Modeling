"""Compile no-reset dynamics into pinned IC and exhaust the witness traces."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .framework_native import packet
from .framework_native_control import expose
from .framework_native_exploration_study import add_reference_ordinal, read_ordinal
from .framework_native_formation import replicate
from .framework_native_noise_study import assert_terminal, normalize
from .native_composition_bridge import REV, lookup
from .native_validation import modules

BASE = Path(__file__).resolve().parents[1] / "results"
WIDTH = 4


def native(Net, macros, law, start, word, last):
    t, e, _ = law
    net = Net()
    state = packet(net, macros, start, WIDTH)
    for i, a in enumerate(word):
        emit_in, update_in = replicate(net, macros, state, 2, arity=WIDTH)
        e_rows = [packet(net, macros, e[2*s+a] if 2*s+a < len(e) else 0)
                  for s in range(WIDTH)]
        t_rows = [packet(net, macros, t[2*s+a] if 2*s+a < len(t) else 0, WIDTH)
                  for s in range(WIDTH)]
        expose(net, macros, lookup(net, macros, emit_in, e_rows), f"emit.{i}")
        state = lookup(net, macros, update_in, t_rows)
    expose(net, macros, state, "state.audit")
    normalize(net, last=last)
    actual = tuple(read_ordinal(net, f"emit.{i}", 2) for i in range(len(word)))
    end = read_ordinal(net, "state.audit", WIDTH)
    ref = Net()
    for i, bit in enumerate(actual):
        if bit not in (0, 1):
            raise AssertionError(("nonbit", bit))
        add_reference_ordinal(ref, f"emit.{i}", bit, 2)
    if end is None or not 0 <= end < len(t)//2:
        raise AssertionError(("invalid reachable state", end))
    add_reference_ordinal(ref, "state.audit", end, WIDTH)
    assert_terminal(net, ref)
    return actual, end


def reference(law, state, word):
    t, e, _ = law
    table = {(i//2, i%2): (emission, successor)
             for i, (emission, successor) in enumerate(zip(e, t))}
    outputs = []
    for command in word:
        event, state = table[state, command]
        outputs.append(event)
    return tuple(outputs), state


def study(upstream):
    primitive, _, _, macros = modules(upstream, REV, extra=("lafont_ic_macro_builder",))
    examples = json.loads((BASE / "composition-no-reset.json").read_text())["examples"]
    summaries = {}
    for key, value in sorted(examples.items()):
        h = sha256()
        count = 0
        for i, law in enumerate(value["laws"]):
            for start, length in product(range(len(law[0])//2), range(1,5)):
                for word in product((0,1), repeat=length):
                    target = reference(law, start, word)
                    for last in (False, True):
                        result = native(primitive.Net, macros, law, start, word, last)
                        if result != target:
                            raise AssertionError((key,i,start,word,last,result,target))
                        count += 1
                    h.update((json.dumps([i,start,word,target])+"\n").encode())
        summaries[key] = dict(native_executions=count, independent_cases=count//2, trace_sha256=h.hexdigest())
        print(key, count, flush=True)
    return dict(upstream=REV, witness_source_sha256=sha256(
                    (BASE / "composition-no-reset.json").read_bytes()).hexdigest(),
                categories=summaries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = BASE / "native-no-reset.json"
    data = json.dumps(study(args.upstream), sort_keys=True, indent=2) + "\n"
    if args.verify:
        if out.read_text() != data:
            raise SystemExit("native no-reset record mismatch")
    else:
        out.write_text(data)
