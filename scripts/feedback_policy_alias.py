"""Exact witness: matching feedback tapes need not imply matching action choices."""

from fractions import Fraction as F
from itertools import product
import json

PLANTS = ((F(5, 8), F(1, 4)), (F(7, 8), F(3, 4)))
ACTIONS = (F(-1, 2), F(1, 2))
GOAL = F(13, 16)


def step(plant, y, u, w=0):
    a, b = plant
    return a*y + b*u + w


def archive():
    checks = 0
    for s in range(-128, 129):
        y0 = y1 = F(s, 64)
        for t in range(32):
            u0, u1 = -y0/2, -y1/2
            w = F((3*s + 7*t) % 9 - 4, 64)
            if u0 != u1:
                raise AssertionError((s, t, "command"))
            y0, y1 = step(PLANTS[0], y0, u0, w), step(PLANTS[1], y1, u1, w)
            if y0 != y1:
                raise AssertionError((s, t, "outcome"))
            checks += 1
    return checks


def metrics():
    endpoints = [[step(plant, 1, action) for action in ACTIONS] for plant in PLANTS]
    errors = [[abs(y-GOAL) for y in row] for row in endpoints]
    choices = [min(range(len(ACTIONS)), key=row.__getitem__) for row in errors]
    if any(row.count(min(row)) != 1 for row in errors):
        raise AssertionError("the example must have two unique oracles")
    regrets = [[x-min(row) for x in row] for row in errors]
    worst_regrets = [max(column) for column in zip(*regrets)]
    # For p=Pr(positive), minimize max expected regret over the two plants.
    slopes = [row[1]-row[0] for row in regrets]
    switch = (regrets[1][0]-regrets[0][0]) / (slopes[0]-slopes[1])
    candidates = [p for p in (F(0), switch, F(1)) if 0 <= p <= 1]
    def worst(p):
        return max(row[0]+p*slope for row,slope in zip(regrets,slopes))
    optimum = min(candidates,key=worst)
    thresholds = [abs(y1-y0)/2 for y0,y1 in zip(*endpoints)]
    return {
        "archive_step_agreements": archive(),
        "endpoints": [[str(x) for x in row] for row in endpoints],
        "endpoint_error": [[str(x) for x in row] for row in errors],
        "oracle_actions": [str(ACTIONS[i]) for i in choices],
        "regret_by_plant": [[str(x) for x in row] for row in regrets],
        "max_regret_by_action": list(map(str, worst_regrets)),
        "best_mixed_positive_probability": str(optimum),
        "mixed_worst_expected_regret": str(worst(optimum)),
        "disjoint_closed_intervals_only_below_half_gap": list(map(str,thresholds)),
    }


def independent_check():
    # Directly enumerate candidate noiseless (a,b) pairs on the 1/8 grid.
    # The observed feedback row at y=1 has u=-1/2, y_next=1/2.
    compatible = [(F(a,8),F(b,8)) for a,b in product(range(9),range(1,9))
                  if 2*a-b == 8]
    assert all(p in compatible for p in PLANTS)
    # One selected noncollinear input with no error uniquely identifies either plant on this grid.
    for p in PLANTS:
        s=[q for q in compatible if q[0]+q[1]/2 == p[0]+p[1]/2]
        assert s == [p]
    m=metrics()
    assert m["archive_step_agreements"] == 8224
    assert m["oracle_actions"] == ["1/2","-1/2"]
    assert m["max_regret_by_action"] == ["1/4","1/8"]
    assert m["disjoint_closed_intervals_only_below_half_gap"] == ["0","1/4"]
    # Independent lower bound: the best achievable worst case across this rational grid is 1/12.
    assert min(max((1-p)/4,p/8) for p in (F(k,600) for k in range(601))) == F(1,12)
    assert m["mixed_worst_expected_regret"] == "1/12"


if __name__ == "__main__":
    independent_check()
    print(json.dumps(metrics(),indent=2,sort_keys=True))
