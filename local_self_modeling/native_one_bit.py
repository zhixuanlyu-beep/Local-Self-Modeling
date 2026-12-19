"""Reconstruct the one-bit learner's behavior solely from native tick records."""
from hashlib import sha256
from itertools import product
import os

from .causal_self_model import CELLS, MODES, lookup
from .evidence import check_replay
from .framework_native import packet
from .framework_native_control import expose
from .framework_native_formation import replicate
from .framework_native_noise_study import diamonds, normalize
from .mistake_memory import longest
from .native_admission_explore import clone
from .native_bounded import erase
from .native_cycle_closure import rule_drops
from .native_flag_enumeration import DOMAIN, PROTOCOL, ROOT, certificate, enumerate_rows
from .native_flag_ic import STATE, initial, tick
from .native_free_transfer import read_pair
from .native_goal_relation import tap, unary
from .native_validation import modules
from .stationary_closure import block_relation, incomplete, ranks, resource_counts
from .stationary_tables import COVERED, TRAIN, TRIALS
from .validation import canonical_json, read_json, read_validation

STATES = range(512)
LENGTHS = [89, 89, 87, 328, 665, 16]


def pack(bits):
    return sum(bit << i for i, bit in enumerate(bits))


def index_rows(rows):
    """Check that histories with equal required command are physically indistinguishable."""
    contexts, table = set(), {}
    for key, output, counts in rows:
        s, b, g, z, r = key
        check_replay(counts, LENGTHS, "six cuts")
        check_replay(pack(output[:9]), s, "persistent inputs")
        contexts.add((output[11], g, output[13], output[8], output[23]))
        table[s, b, g, z, r] = output
    if len(table) != len(DOMAIN) or len(contexts) != 32:
        raise ValueError("missing native context")
    for s, b, g, z, r in DOMAIN:
        check_replay(table[s, b, g, z, r], table[s, b, g, z ^ g, 1-r], "fixture isolation")
    return table


def destination(row, arm):
    target = pack(row[14:23])
    if arm == "clamp":
        return (target & 255) | (row[8] << 8)
    if arm == "new_address":
        if row[24] and row[25]:
            # Undo D[old m,g] and toggle D[1-old m,g] instead.
            target ^= (1 << (4+row[12])) | (1 << (6+row[12]))
    elif arm != "native":
        raise ValueError("unknown intervention")
    return target


def panel(table, z, r):
    rows = [[table[s, b, g, z[b], r] for b, g in TRAIN] for s in STATES]
    final = {s for s in STATES if all(not table[s, b, g, z[b], r][23] for b, g in TRIALS)}
    result = dict(z=list(z), relation=r, terminal=sorted(final))
    for arm in ("native", "clamp", "new_address"):
        graph = [[(label, destination(row, arm)) for label, row in enumerate(group) if row[23]]
                 for group in rows]
        result[arm] = longest(graph)
    if {s for s in STATES if not any(row[23] for row in rows[s])} != final:
        raise ValueError("training sinks fail to transfer")
    full = [[destination(row, "native") for row in group] for group in rows]
    values = ranks(block_relation(full), final)
    if None in values or result["native"]["maximum"] is None:
        raise ValueError("nonconvergence")
    result.update(coverage=values, blank=incomplete(full, values, 0),
                  arbitrary=incomplete(full, values, values.index(max(values))))
    return result


def deploy(Net, macros, net, z, r, last):
    """Read cloned frozen packets. Inversion at the two taps tests distinct channels."""
    outputs = []
    for b in range(4):
        frozen = clone(net)
        erase(frozen, macros, "flag")
        x, y = divmod(b, 2)
        query = lookup(frozen, macros, packet(frozen, macros, x), packet(frozen, macros, y),
                       [("F", name) for name in CELLS[:4]])
        for port, value in zip(("live", "shadow"), replicate(frozen, macros, query, 2)):
            expose(frozen, macros, value, port)
        normalize(frozen, last=last)
        read_pair(Net, frozen, CELLS[4:]+("live", "shadow"))
        for g, mode in product(range(2), MODES):
            branch = clone(frozen)
            live, shadow = ("F", "live"), ("F", "shadow")
            if mode == "live":
                live = unary(branch, macros, live, (1, 0))
            shadow = unary(branch, macros, shadow, (1, 0) if mode == "shadow" else (0, 1))
            expose(branch, macros, shadow, "audit")
            m = tap(branch, macros, live, "model")
            a = lookup(branch, macros, m, packet(branch, macros, g),
                       [("F", name) for name in CELLS[4:]])
            a = tap(branch, macros, a, "before")
            if mode == "spoof":
                a = unary(branch, macros, a, (1, 0))
            sent = tap(branch, macros, a, "issued")
            target = z[b] ^ (g*r)
            failed = unary(branch, macros, sent, (target, 1-target))
            expose(branch, macros, failed, "failed")
            normalize(branch, last=last)
            row = read_pair(Net, branch, ("model", "audit", "before", "issued", "failed"))
            check_replay(row[-1], int(mode in ("live", "spoof")), "causal intervention")
            outputs.append(row)
    return outputs


def persistent(Net, macros, table, case, last):
    z, r = case["z"], case["relation"]
    proof = case["native"]
    s = proof["initial"]
    net = initial(Net, macros, s)
    states = [s]
    for label in proof["path"]:
        b, g = TRAIN[label]
        row, lengths = tick(Net, macros, net, b, g, z[b], r, last)
        check_replay(lengths, LENGTHS, "persistent cut counts")
        check_replay(row, table[s, b, g, z[b], r], "persistent IC row")
        if not row[23]:
            raise ValueError("expected a mistake")
        s = pack(row[14:23])
        states.append(s)
    check_replay(s, proof["final"], "maximum path")
    if s not in case["terminal"]:
        raise ValueError("failed transfer")
    rows = deploy(Net, macros, net, z, r, last)
    check_replay(pack(read_pair(Net, net, STATE)), s, "untouched parent")
    return dict(z=z, relation=r, states=states, labels=proof["path"], deployment=rows)


def flag_intervention(Net, macros, table, last):
    """Intervene at a single initial packet. Let the same two trials run in both worlds."""
    for z, r, s, first, second in product(COVERED, (0, 1), range(256), TRAIN, TRIALS):
        b, g = first
        u, v = second
        pair = [table[x, b, g, z[b], r] for x in (s, s+256)]
        nxt = [table[pack(row[14:23]), u, v, z[u], r] for row in pair]
        if nxt[0][13] == nxt[1][13]:
            continue
        traces = []
        for i in (0, 1):
            net = initial(Net, macros, s+256*i)
            trace = []
            for (body, goal), want in ((first, pair[i]), (second, nxt[i])):
                row, cuts = tick(Net, macros, net, body, goal, z[body], r, last)
                check_replay(row, want, "flag intervention")
                check_replay(cuts, LENGTHS, "flag control cut counts")
                trace.append(row)
            traces.append(trace)
        check_replay(pair[0][9:14], pair[1][9:14], "current command fixed")
        return dict(z=list(z), relation=r, base=s, questions=[list(first), list(second)], traces=traces)
    raise ValueError("no flag intervention with a delayed behavioral effect")


def study(plan, *, upstream, reverse=False):
    revision = plan["revision"]
    primitive, _, _, macros = modules(upstream, revision, extra=("lafont_ic_macro_builder",))
    cache = os.environ.get("LSM_NATIVE_FLAG_CACHE")
    workers = int(os.environ.get("LSM_NATIVE_WORKERS", "4"))
    rows = enumerate_rows(upstream, revision, reverse, checkpoint=cache, workers=workers)
    table = index_rows(rows)
    recovery = [panel(table, z, r) for z, r in product(COVERED, (0, 1))]
    witnesses = []
    for r in (0, 1):
        worst = max((c for c in recovery if c["relation"] == r), key=lambda c: c["native"]["maximum"])
        witnesses.append(persistent(primitive.Net, macros, table, worst, reverse))
    return dict(drops=rule_drops(primitive), diamonds=diamonds(primitive.Net),
                rows=rows, row_digest=sha256(canonical_json(rows)).hexdigest(),
                resources=resource_counts(rows), recovery=recovery, persistent=witnesses,
                intervention=flag_intervention(primitive.Net, macros, table, reverse),
                modes=list(MODES))


def sample_inputs():
    for m, g, a, f, error in product(range(2), repeat=5):
        b = 2*(g ^ f)+(a ^ m)
        r = g ^ a ^ error
        s = (90 if error else 165)+256*f
        for addr, bit in ((b, m), (4+2*m+g, a)):
            if (s >> addr & 1) != bit:
                s ^= 1 << addr
        yield s, b, g, a ^ error ^ (g*r), r


def spot_check(upstream):
    plan = read_json(PROTOCOL.read_bytes())
    saved = read_validation(ROOT/"results/native-one-bit.json.gz")["result"]
    primitive, *_ = modules(upstream, plan["revision"])
    check_replay(rule_drops(primitive), saved["drops"], "primitive descent")
    check_replay(diamonds(primitive.Net), saved["diamonds"], "local diagrams")
    sample = tuple(sample_inputs())
    expected = [saved["rows"][DOMAIN.index(key)] for key in sample]
    for last in (False, True):
        records = certificate(upstream, plan["revision"], sample, last)
        check_replay(records, expected, "sample native ticks")
    return 2*len(sample)


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description="Execute all flag contexts under both pinned schedules.")
    parser.add_argument("--upstream", required=True)
    print("Verified", spot_check(parser.parse_args().upstream), "native ticks")
