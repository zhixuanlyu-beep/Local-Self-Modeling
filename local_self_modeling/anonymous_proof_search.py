"""Extract physical all-error challenges from general last-write certificates."""
from hashlib import sha256
from pathlib import Path

from .anonymous_capacity import replay, strikes
from .anonymous_exact import expand
from .anonymous_suffix_scale import ARCHIVE, join
from .validation import read_json, read_validation

ROOT = Path(__file__).resolve().parents[1]
CERTIFICATES = ROOT/"results/certificates/anonymous-follow.json.gz"


def follows(proof):
    """Every internal successor asks for the bit just written by the learner."""
    if proof["orientation"]:
        raise ValueError("need an unrestricted proof")
    rows = proof["nodes"]
    for j, (question, *children) in enumerate(rows, 1):
        if question not in range(4) or len(children) != 4:
            raise ValueError("illegal question")
        for answer, child in enumerate(children):
            if not 0 <= child < j or (child and rows[child-1][0]//2 != answer % 2):
                raise ValueError("invalid previous-bit constraint")


def realization(n, k, events):
    """Work backwards with explicit labels and all possible final local words.

    Every event is (m,g,a,b). Retain one body per predecessor assignment.
    """
    for r in (0, 1):
        for labels in range(1 << n):
            if labels % (1 << k) in (0, (1 << k)-1):
                continue
            z = [(labels >> i) & 1 for i in range(n)]
            possible = range(1 << n)
            choices = []
            for m, g, a, b in reversed(events):
                parents = {}
                for i in range(k if g else n):
                    if z[i] ^ (g*r) == a:
                        continue
                    for x in possible:
                        if (x >> i) & 1 == b:
                            old = x ^ ((b ^ m) << i)
                            parents.setdefault(old, (i, x))
                if not parents:
                    break
                choices.append(parents)
                possible = parents
            else:
                x = min(possible)
                local = [(x >> i) & 1 for i in range(n)]
                word = []
                for parents, (_, g, _, _) in zip(reversed(choices), events, strict=True):
                    i, x = parents[x]
                    word.append([i, g])
                return z, r, local, word
    raise ValueError("no fixed population for the selected branch")


def challenge(rule, proof, q=0):
    """Find a real counterexample for an arbitrary supplied failure table.

    q is the paper strategy's start. The physical run starts at the beginning
    of the last H+1 answers. This may require a different shared state.
    """
    if (not rule or len(rule) % 4 or not 0 <= q < len(rule)//4
            or any(type(d) is not int or not 0 <= d < len(rule) for d in rule)):
        raise ValueError("invalid rule or paper start")
    if proof["orientation"]:
        raise ValueError("general certificate required")
    node = proof["root"]
    trace = []
    while node:
        question, *children = proof["nodes"][node-1]
        m, g = divmod(question, 2)
        digit = rule[4*q+question]
        a, b = digit % 2, digit//2 % 2
        trace.append((q, m, g, a, b))
        child = children[2*a+b]
        if not 0 <= child < node:
            raise ValueError("invalid decision graph")
        q, node = digit//4, child
    length = proof["ceiling"]+1
    if len(trace) < length:
        raise ValueError("insufficient history")
    start = trace[-length][0]
    events = [row[1:] for row in trace[-length:]]
    z, r, local, word = realization(proof["n"], proof["k"], events)
    final = replay(rule, r, z, start, local, word)
    if final[0] != q or any(i >= proof["k"] and g for i, g in word):
        raise ValueError("failed to replay the chosen branch")
    return dict(z=z, r=r, local=local, initial=start, word=word, final=final,
                skipped=len(trace)-length)


def study(plan, **_):
    raw = (ROOT/"experiments/anonymous-proof-checks.json").read_bytes()
    checks = read_json(raw)
    files = {"graphs": CERTIFICATES, "upper": ARCHIVE}
    for name, file in files.items():
        if sha256(file.read_bytes()).hexdigest() != checks[name]:
            raise ValueError("changed certificate inputs")
    candidates = {x["n"]: expand(x) for x in read_validation(ARCHIVE)["upper"]}
    records = []
    for spec, proof in zip(checks["cases"], read_validation(CERTIFICATES), strict=True):
        n, k, height, size = spec
        if (n, k, height, size) != (proof["n"], proof["k"], proof["ceiling"]+1, proof["root"]):
            raise ValueError("unexpected case")
        follows(proof)
        rule = strikes(k) if n+2*k == height else candidates[n]
        records.append(dict(case=spec, **join(proof), rule=rule, example=challenge(rule, proof)))
    return dict(manifest=sha256(raw).hexdigest(), records=records)


def instance(rule, n, k, q=0, proofs=None):
    """Construct an exact lower witness for k<=5 or n<=7, for any proposed table."""
    if not 2 <= k <= n or (k > 5 and n > 7):
        raise ValueError("outside the certified domain")
    if n == 2:
        # Four alternating goals. One of the two relations changes its required
        # label at most once. This chain exhausts all command/write branches.
        selected = dict(n=2, k=2, ceiling=3, root=7, orientation=False,
                        nodes=[[1, 0, 0, 0, 0], [3, 0, 0, 0, 0],
                               [0, 1, 2, 1, 2], [2, 1, 2, 1, 2],
                               [1, 3, 4, 3, 4], [3, 3, 4, 3, 4], [0, 5, 6, 5, 6]])
    else:
        if proofs is None:
            proofs = read_validation(CERTIFICATES)
        selected = max((p for p in proofs if p["n"] <= n and p["k"] <= k),
                       key=lambda p: p["ceiling"]+1-p["n"])
    example = challenge(rule, selected, q)
    state, bits = example["final"]
    last = bits[example["word"][-1][0]]
    for i in range(selected["n"], n):
        digit = rule[4*state+2*last]
        example["local"].append(last)
        example["z"].append(1-(digit & 1))
        example["word"].append([i, 0])
        state, last = digit//4, digit//2 % 2
        bits.append(last)
    example["final"] = [state, bits]
    if len(example["word"]) != min(n+2*k, (5*n-1)//2):
        raise ValueError("incomplete lower-bound coverage")
    return example


if __name__ == "__main__":
    from argparse import ArgumentParser
    from json import dumps

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("k", type=int)
    parser.add_argument("--rule", type=Path, help="JSON array of a+2*b+4*next entries")
    parser.add_argument("--start", type=int, default=0, help="initial paper state")
    args = parser.parse_args()
    table = read_json(args.rule.read_bytes()) if args.rule else strikes(args.k)
    example = instance(table, args.n, args.k, args.start)
    print(dumps(dict(rule=table, example=example), indent=2))
