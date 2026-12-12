"""Screen immutable exogenous schedules, then replay one uninterrupted physical lifetime."""

from hashlib import sha256
from random import Random

from .evidence import check_replay
from .joint_emergence import ROOT, protocol
from .joint_emergence_reference import unpack
from .native_retention_budget import RECIPE
from .native_rule_reuse import execute
from .native_validation import modules
from .validation import read_validation

STUDY = "native-lifetime"
BANK = 16384
N = 1 << 18


def epoch(start, rng, offset, inverted, good, missing):
    spent, active = divmod(start, 8 * N)
    last = 0
    for t in range(256):
        choice = rng.randrange(21)
        program = active & (N - 1)
        bit = 1 << ((t + offset) % 16)
        if missing[program] & bit:
            kind = 2
        else:
            kind = int(bool(good[program] & bit) == inverted)
        spent += int(kind != 0)
        if spent == 16 or not active & (N << kind):
            active ^= 1 << choice
            spent = 0
            last = t + 1
    program = active % N
    stable = active & N and not missing[program] and good[program] == (0 if inverted else 65535)
    return [last if stable else None, spent * 8 * N + active]


def earliest(rows):
    return min(((entry, i) for i, (entry, _) in enumerate(rows) if entry is not None), default=None)


def screen():
    path = ROOT / "results" / "receipt-retention.json.gz"
    source = read_validation(path)
    masks = [unpack(source[key], N, ranks=True) for key in ("success", "silence")]
    paired = []
    for seed in range(BANK):
        rng = Random(seed)
        initial = epoch(0, rng, 0, False, *masks)
        paired.append([initial, epoch(initial[1], rng, 256, True, *masks)])
    chosen = earliest(row[0] for row in paired)
    second = []
    if chosen:
        entry, seed = chosen
        state = paired[seed][0][1]
        second = [epoch(state, Random(i), entry + 16, True, *masks) for i in range(BANK, 2 * BANK)]
    return dict(source_sha256=sha256(path.read_bytes()).hexdigest(), paired=paired, recovery=second)


def schedules(screening):
    paired = screening["paired"]
    hit = earliest(row[0] for row in paired)
    if hit:
        first, seed = hit
        recovery = earliest(screening["recovery"])
        after, index = recovery if recovery else (240, 0)
        yield seed, first + 16, BANK + index, after + 16
    else:
        yield 0, 256, None, 256
    failure = next((i for i, (initial, _) in enumerate(paired) if initial[0] is None), None)
    if failure is not None:
        yield failure, 32, None, 0


def evidence(upstream):
    report = protocol(STUDY)
    primitive, _, _, macros, fast = modules(upstream, report["plan"]["revision"],
                                            extra=("lafont_ic_macro_builder", "ic_fast_reducer"))
    report["screen"] = screen()
    report["runs"] = []
    for seed, before, second_seed, after in schedules(report["screen"]):
        rng = Random(seed)
        noise = [rng.randrange(21) for _ in range(before)]
        if second_seed is not None:
            rng = Random(second_seed)
        noise.extend(rng.randrange(21) for _ in range(after))
        drift = [0] * before + [1] * after
        orders = {order: execute(fast.FastNet, primitive.Net, macros, order, seed, len(drift),
                                 recipe=RECIPE, inversion=drift, noise_stream=noise)
                  for order in ("fifo", "lifo")}
        report["runs"].append(dict(seed=seed, before=before, second_seed=second_seed, after=after, orders=orders))
    return report


def verify(report, upstream):
    from .native_lifetime_reference import audit
    audit(report)
    check_replay(report, evidence(upstream), STUDY)
    return sum(run["before"] + run["after"] for run in report["runs"])
