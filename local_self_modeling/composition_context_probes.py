"""Exact probe budget across declared context codebooks."""
from collections import Counter
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
import argparse
import json
from pathlib import Path
from .causal_composition import FAMILIES, S, environment

def points(family, bias):
    return tuple(x for x in S if environment(family,bias,x,(0,1)) !=
                 environment(family,bias,x,(1,0)))

def patterns(xs, family):
    n = len(xs)
    if family == "fixed":
        return (0,)
    if family == "independent":
        return tuple(range(1 << n))
    if family == "global":
        return tuple(sorted({0, (1 << n)-1}))
    return tuple(sorted({sum((((h & (8 | x)).bit_count() & 1)<<i)
                             for i,x in enumerate(xs)) for h in range(16)}))

@lru_cache(maxsize=None)
def shortest(pattern, width, distance):
    if len(pattern) == 1:
        return 0
    paired = tuple({x ^ y for x,y in combinations(pattern, 2)})
    # Lower bound: at least log2(codewords) binary distinctions, and every
    # distinguishing pair needs distance channels. Repeating every coordinate
    # distance times always suffices, so the finite search is exhaustive.
    for n in range(max((len(pattern)-1).bit_length(), distance), width*distance+1):
        for indices in combinations_with_replacement(range(width), n):
            cols = Counter(indices)
            if all(sum(w for i,w in cols.items() if d & (1<<i)) >= distance for d in paired):
                return n
    raise AssertionError("full repeated code must work")

def solve():
    report = {}
    for f in FAMILIES:
        by = {k: Counter() for k in ("fixed","global","affine","independent")}
        sizes = Counter()
        for bias in product(S, repeat=2):
            xs = points(f,bias)
            sizes[len(xs)] += 1
            for k,hist in by.items():
                p = patterns(xs,k)
                # Fixed, one erasure, one wrong, or one wrong plus one erasure.
                # For independent coordinates a one-bit pair isolates each
                # coordinate: each needs 'distance' copies; no search needed.
                v = [len(xs)*d if k == "independent" else shortest(p,len(xs),d)
                     for d in range(1,5)]
                if v[0] != (len(p)-1).bit_length():
                    raise AssertionError("missed binary-information bound")
                hist["/".join(map(str,v))] += 1
        report[f] = {"distinguishable_states_histogram": dict(sorted((str(k),v) for k,v in sizes.items())),
                     "budgets_histogram": {k:dict(sorted(h.items())) for k,h in by.items()}}
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    out=solve()
    if args.verify:
        path=Path(__file__).parents[1]/"results"/"composition-context-probes.json"
        if out != json.loads(path.read_text()):
            raise SystemExit("budget result mismatch")
        print("Verified 128 bodies, four context classes and four fault budgets")
    else:
        print(json.dumps(out,sort_keys=True,indent=2))

if __name__=="__main__":
    main()
