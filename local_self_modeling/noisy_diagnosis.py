"""Finite adaptive diagnosis where observation faults have global budgets."""

from functools import cache


SYMBOLS = (0, 1, 2)  # 2 denotes an explicit erasure
ACTIONS = (0, 1, 2)


def transition(label, phase, action, opportunities):
    terminal = 2 * opportunities
    if phase == terminal:
        return 0, terminal
    if phase < opportunities:
        return (label // 2, phase + 1) if action == 0 else (0, terminal)
    return (label % 2, phase + 1) if action == 1 + label // 2 else (0, terminal)


def diagnose_noisy(opportunities, flips, erasures):
    horizon = 2 * opportunities
    initial = tuple((label, 0, 0, 0) for label in range(4))

    @cache
    def observe(belief, action, symbol):
        successors = set()
        for label, phase, used_flips, used_erasures in belief:
            bit, phase = transition(label, phase, action, opportunities)
            flip = int(symbol != 2 and symbol != bit)
            erase = int(symbol == 2)
            if used_flips + flip <= flips and used_erasures + erase <= erasures:
                successors.add((label, phase, used_flips + flip, used_erasures + erase))
        return tuple(sorted(successors))

    @cache
    def solve(belief, remaining):
        if belief[0][0] == belief[-1][0]:
            return (belief[0][0],)
        if remaining == 0:
            return None
        for action in ACTIONS:
            branches = []
            for symbol in SYMBOLS:
                successor = observe(belief, action, symbol)
                if successor:
                    tree = solve(successor, remaining - 1)
                    if tree is None:
                        break
                    branches.append((symbol, tree))
            else:
                return action, tuple(branches)
        return None

    for depth in range(horizon + 1):
        tree = solve(initial, depth)
        if tree is not None:
            return {"opportunities": opportunities, "budget": [flips, erasures],
                    "depth": depth, "policy": tree, "obstruction": None}

    # Follow an ambiguous branch after every possible first action; preserve
    # a complete adversarial path for each, with later diagnostic action zero.
    paths = []
    for first in ACTIONS:
        belief = initial
        prefix = []
        for remaining in reversed(range(horizon)):
            action = first if not prefix else 0
            for symbol in SYMBOLS:
                successor = observe(belief, action, symbol)
                if successor and solve(successor, remaining) is None:
                    prefix.append((action, symbol))
                    belief = successor
                    break
        paths.append({"prefix": prefix, "labels": sorted({state[0] for state in belief})})
    return {"opportunities": opportunities, "budget": [flips, erasures],
            "depth": None, "policy": None, "obstruction": paths}
