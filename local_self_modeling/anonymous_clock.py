"""Fixed shared updates on full populations. Extract finite or repeating errors."""
from argparse import ArgumentParser
from collections import deque
from hashlib import sha256
from itertools import product
from json import dumps
from pathlib import Path

from .anonymous_ramp import physical, steps
from .validation import read_json

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT/"experiments/anonymous-clock-checks.json"
BITS = (0, 1)


def size(n):
    if type(n) is not int or n < 2:
        raise ValueError("expected at least two representatives")


def actions(priority, up, flip):
    """The compact instruction is d + 2*f. Both goals have the same write flag."""
    return (2*flip+up, 2*flip+(up ^ priority))


def short_word(n, priority=0, up=1, other=1):
    """One whole period. The two tests bracket the shorter run of full flips."""
    size(n)
    if any(v not in BITS for v in (priority, up, other)):
        raise ValueError("expected bits")
    return ([actions(priority, up ^ 1, 0)]+[actions(priority, up, 1)]*(n-2)
            + [actions(priority, up, 0)]+[actions(priority ^ 1, other, 1)]*(n-1))


def fast_word(n):
    """Switch the priority every n steps and hold on goal one at each boundary."""
    size(n)
    return [(2, 2)]*(n-1)+[(2, 0)]+[(2, 3)]*(n-1)+[(2, 1)]


def slots(word):
    """Compile a nonempty periodic row sequence to an orientation table."""
    if not word or any(len(row) != 2 or any(type(c) is not int or not 0 <= c < 4 for c in row)
                       for row in word):
        raise ValueError("invalid row sequence")
    return [4*((q+1) % len(word))+c for q, row in enumerate(word) for c in row]


def validate(table, start=0):
    if (not table or len(table) % 2 or type(start) is not int or not 0 <= start < len(table)//2
            or any(type(c) is not int or not 0 <= c < 2*len(table) for c in table)):
        raise ValueError("invalid compact table or start")
    if any(table[i]//4 != table[i+1]//4 for i in range(0, len(table), 2)):
        raise ValueError("the shared successor must be independent of the goal")


def image(n, r, row, before):
    """Bit i denotes an attainable mismatch count. A hold also needs an endpoint."""
    after = 0
    for g, item in enumerate(row):
        positive = (item & 1) ^ (r*g)
        ok = before & ~(1 << (n if positive else 0))
        if item & 2:
            ok = (ok << 1) if positive else (ok >> 1)
        after |= ok
    return after


def path(n, r, word):
    """Return one feasible initial count and its realizing goals, or None."""
    masks = [(1 << (n+1))-1]
    for row in word:
        masks.append(image(n, r, row, masks[-1]))
        if not masks[-1]:
            return None
    e = masks[-1].bit_length()-1
    goals = []
    for i in range(len(word)-1, -1, -1):
        for g, item in enumerate(word[i]):
            direction = 2*((item & 1) ^ (r*g))-1
            previous = e-direction*int(bool(item & 2))
            if (0 <= previous <= n and 0 <= previous+direction <= n
                    and (masks[i] >> previous) & 1):
                e = previous
                goals.append(g)
                break
        else:
            raise ValueError("missing count predecessor")
    return e, goals[::-1]


def materialize(table, n, r, q, e, goals):
    """Use the same numbered bodies, labels and relation throughout."""
    result = physical(table, n, r, q, e, goals)
    return dict(initial=q, r=r, z=[0]+[1]*(n-1), local=result["local"],
                word=[list(divmod(c, 2)) for c in result["word"]], final=result["final"])


def challenge(n, table, start=0):
    """Look at 4n-2 clock rows and choose a starting phase with 3n-1 errors."""
    size(n)
    validate(table, start)
    q, phases, word = start, [], []
    for _ in range(4*n-2):
        phases.append(q)
        word.append((table[2*q] & 3, table[2*q+1] & 3))
        q = table[2*q]//4
    for skip, r in product(range(n), BITS):
        answer = path(n, r, word[skip:skip+3*n-1])
        if answer:
            return dict(scan_start=start, skipped=skip,
                        **materialize(table, n, r, phases[skip], *answer))
    raise ValueError("counterexample to the window bound")


def failure_cycle(n, table):
    """Peel sinks, then follow surviving edges until the same physical state recurs."""
    size(n)
    validate(table)
    for r in BITS:
        count = len(table)//2*(n+1)
        edges = [list(steps(table, n, r, i)) for i in range(count)]
        live = list(map(len, edges))
        parents = [[] for _ in edges]
        for i, row in enumerate(edges):
            for _, j in row:
                parents[j].append(i)
        pending = deque(i for i in range(count) if not live[i])
        while pending:
            for i in parents[pending.popleft()]:
                live[i] -= 1
                if not live[i]:
                    pending.append(i)
        if not any(live):
            continue
        s = next(i for i in range(count) if live[i])
        seen, goals = {}, []
        while s not in seen:
            seen[s] = len(goals)
            g, s = next((g, j) for g, j in edges[s] if live[j])
            goals.append(g)
        q, e = divmod(s, n+1)
        item = materialize(table, n, r, q, e, goals[seen[s]:])
        if item["final"] != [q, item["local"]]:
            raise ValueError("unclosed error word")
        return item
    return None


def study(plan, **_):
    from .anonymous_clock_checks import validate_all
    raw = CHECKS.read_bytes()
    return dict(checks=sha256(raw).hexdigest(), **validate_all(read_json(raw)["validation"]))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--slots", type=Path, help="JSON array of compact instructions")
    source.add_argument("--short", action="store_true", help="use a shortest finite period")
    parser.add_argument("--start", type=int, default=0, help="first inspected phase")
    parser.add_argument("--cycle", action="store_true", help="look for a repeating error word")
    args = parser.parse_args()
    try:
        size(args.n)
        if args.slots:
            table = read_json(args.slots.read_bytes())
        else:
            table = slots(short_word(args.n) if args.short else fast_word(args.n))
        validate(table, args.start)
        data = (failure_cycle(args.n, table) if args.cycle
                else challenge(args.n, table, args.start))
        print(dumps(dict(slots=table, witness=data)))
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
