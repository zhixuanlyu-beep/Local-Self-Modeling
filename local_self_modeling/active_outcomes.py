"""One real action per update, with no externally scheduled calibration block."""

from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
from random import Random

from .local_emergence import ranks
from .validation import read_json

PLAN = Path(__file__).resolve().parents[1] / "experiments/active-outcomes.json"
TASKS = range(4)
BLANK = (0, 0, False)


def choices(width, seen, policy, menu):
    if policy == "active":
        return [q for q in TASKS if not seen & (1 << (q % width))]
    if policy == "passive":
        return [q for q in TASKS if menu & (1 << q)]
    if policy == "random":
        return list(TASKS)
    raise ValueError("unknown probe policy")


def act(width, word, q):
    return ((word >> (q % width)) & 1) ^ (q // 2 if width == 2 else 0)


def update(width, state, q, success):
    word, seen, published = state
    bit = 1 << (q % width)
    if not success:
        return word ^ bit, 0, False
    seen |= bit
    if seen == (1 << width) - 1:
        return word, 0, True
    return word, seen, published


def receipt(body, q, action):
    return (action ^ ((body >> (q % 2)) & 1)) == q // 2


def correct(width, body, word):
    return all(receipt(body, q, act(width, word, q)) for q in TASKS)


def graph(width, body, policy, menu):
    states = list(product(range(1 << width), range((1 << width) - 1), (False, True)))
    index = {state: i for i, state in enumerate(states)}
    edges, goals = [], []
    for i, state in enumerate(states):
        word, seen, published = state
        if published and correct(width, body, word):
            goals.append(i)
            edges.append([])
            continue
        edges.append([index[update(width, state, q, receipt(body, q, act(width, word, q)))]
                      for q in choices(width, seen, policy, menu)])
    short = ranks(edges, goals)
    worst = ranks(edges, goals, universal=True)
    trap = ranks(edges, (i for i, d in enumerate(short) if d < 0))
    return {"width": width, "body": body, "policy": policy, "menu": menu,
            "shortest": short, "worst": worst, "to_trap": trap}


def run(plan, width, policy, seed):
    random = Random(seed)
    state = BLANK
    segments = []
    for body, length in plan["segments"]:
        steps = []
        first = None
        for i in range(1, length + 1):
            q = random.choice(choices(width, state[1], policy, plan["passive_menu"]))
            command = act(width, state[0], q)
            ok = receipt(body, q, command)
            state = update(width, state, q, ok)
            steps.append([q, command, ok, *state])
            if first is None and state[2] and correct(width, body, state[0]):
                first = i
        segments.append({"body": body, "first": first, "steps": steps})
    return {"width": width, "policy": policy, "seed": seed, "segments": segments}


def frozen(width, body):
    word, = [w for w in range(1 << width) if correct(width, body, w)]
    prediction = [act(width, word, q) for q in (0, 1)]
    scores = [sum(receipt(body, q, act(width, changed, q)) for q in TASKS)
              for changed in [word] + [word ^ (1 << j) for j in range(width)]]
    return [width, body, word, prediction, prediction[0] ^ prediction[1], scores]


def covers(width):
    # With no declared complementarity allow all 16 required-command maps.
    maps = range(1 << width)
    separating = []
    for menu in range(1, 16):
        signatures = {tuple(act(width, w, q) for q in TASKS if menu >> q & 1) for w in maps}
        if len(signatures) == len(maps):
            separating.append(menu)
    return [m for m in separating if not any(n != m and n & m == n for n in separating)]


def controls():
    # Start with a learned zero-body table, withdrawn and awaiting confirmation.
    state = (12, 0, False)
    mixed = []
    for b, q in ((2, 0), (2, 2), (1, 1), (1, 3)):
        ok = receipt(b, q, act(4, state[0], q))
        state = update(4, state, q, ok)
        mixed.append([b, q, ok, *state])
    after = update(4, state, 0, receipt(1, 0, act(4, state[0], 0)))
    alias = [[receipt(b, q, a) for q in (0, 2) for a in (0, 1)] for b in (0, 2)]
    return {"mixed": mixed, "stopped": list(state), "monitored": list(after), "alias": alias}


def cyclic(width, order):
    """Extra control: external tasks themselves enforce periodic coverage."""
    times = []
    for body, word, seen, published in product(TASKS, range(1 << width),
                                               range((1 << width) - 1), (False, True)):
        state = word, seen, published
        for t in range(9):
            if state[2] and correct(width, body, state[0]):
                times.append(t)
                break
            q = order[t % 4]
            state = update(width, state, q, receipt(body, q, act(width, state[0], q)))
        else:
            raise ValueError("periodic tasks exceeded two cycles")
    return [width, list(order), max(times)]


def evidence():
    raw = PLAN.read_bytes()
    plan = read_json(raw)
    return {"plan": plan, "sha256": sha256(raw).hexdigest(),
            "graphs": [graph(w, b, p, m) for w, b, p in product((4, 2), TASKS, plan["policies"])
                       for m in (range(1, 16) if p == "passive" else (15,))],
            "runs": [run(plan, w, p, seed)
                     for w, p, seed in product((4, 2), plan["policies"], range(plan["seeds"]))],
            "covers": [covers(w) for w in (4, 2)],
            "frozen": [frozen(w, b) for w, b in product((4, 2), TASKS)],
            "cyclic": [cyclic(w, order) for w in (4, 2) for order in permutations(TASKS)],
            "controls": controls()}
